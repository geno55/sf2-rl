"""Phase 3 & 4 FastStack PPO Trainer on Local RTX 4060 (BF16/TF32 + Fused Adam + GPU GAE + Rust FastPool).

Uses 4-frame-stacked `Sf2FastStackAC` for 100% pure BF16 Tensor Core GEMMs, batched 11-opponent
validation (<0.5s), Matchup-Stratified PFSP Curriculum, and Dense-to-Outcome Reward Annealing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from training.fast_rl_primitives import (  # noqa: E402
    compute_gae_gpu,
    configure_torch_fast,
    fast_masked_eval,
    fast_masked_sample,
    make_adam_fast,
    make_autocast,
)
from training.policy import (
    FRAME_STACK,
    STACKED_OBS_DIM,
    FrameStackerTorch,
    Sf2FastStackAC,
    bitmask_to_float_mask,
)
from training.sf2_env import (
    CHAR_NAMES,
    EXPECTED_OBS_SCHEMA_HASH,
    NUM_ACTIONS,
    NUM_CHARS,
    OBS_DIM,
    RustSf2VecEnv,
)


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate_validation(
    model: Sf2FastStackAC,
    device: torch.device,
    use_bf16: bool,
    *,
    episodes_per_opp: int = 16,
    seed: int = 999001,
    deterministic: bool = True,
) -> dict:
    """Fast batched unseen-seed validation across all 11 Arcade opponents (<1s on RTX 4060!)."""
    model.eval()
    opps = list(range(1, 12))
    # Run all 11 opponents in parallel inside ONE 11*episodes_per_opp pool!
    # Wait: assign uniform weights over 1..11 with large batch (256 envs) and collect >= episodes_per_opp each!
    n_eval = 256
    env = RustSf2VecEnv(n_eval, num_threads=8, seed=seed, domain_rand=False)
    w_unif = np.ones((NUM_CHARS,), dtype=np.float32)
    w_unif[0] = 0.0
    env.set_opp_weights(w_unif)
    obs_t, mask_t = env.reset(forced_opp=-1)

    stacker = FrameStackerTorch(n_eval, OBS_DIM, model.frame_stack, device)
    stacked = stacker.reset_all(obs_t.to(device, non_blocking=True))

    collected: dict[int, list[dict]] = {oid: [] for oid in opps}
    for _ in range(2500):
        mask_g = bitmask_to_float_mask(mask_t.to(device, non_blocking=True))
        with make_autocast(device, use_bf16):
            logits, _ = model(stacked)
        acts, _ = fast_masked_sample(logits, mask_g, deterministic=deterministic)
        obs_t, mask_t, _, done_t, stats = env.step(acts.cpu(), collect_stats=True)
        obs_g = obs_t.to(device, non_blocking=True)
        done_g = done_t.to(device, non_blocking=True).float()
        stacked = stacker.push(obs_g, done_g)
        for st in stats:
            oid = st["opponent_id"]
            if oid in collected and len(collected[oid]) < episodes_per_opp:
                collected[oid].append(st)
        if all(len(v) >= episodes_per_opp for v in collected.values()):
            break
    env.close()

    per_opp = {}
    total_w = total_g = boss_w = boss_g = 0
    for oid in opps:
        eps = collected[oid]
        w = sum(e["match_won"] for e in eps)
        g = max(len(eps), 1)
        wr = w / g
        per_opp[oid] = {"name": CHAR_NAMES[oid], "wins": w, "games": len(eps), "wr": round(wr, 4)}
        total_w += w
        total_g += len(eps)
        if oid in (8, 9, 10, 11):
            boss_w += w
            boss_g += len(eps)
    model.train()
    return {
        "overall_wr": total_w / max(total_g, 1),
        "boss4_wr": boss_w / max(boss_g, 1),
        "min_opp_wr": min(v["wr"] for v in per_opp.values()),
        "per_opp": per_opp,
    }


def train(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = configure_torch_fast(device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    num_envs = args.num_envs
    rollout_steps = args.rollout_steps
    batch_size = num_envs * rollout_steps
    num_updates = max(1, args.total_steps // batch_size)

    env = RustSf2VecEnv(
        num_envs,
        num_threads=args.num_threads,
        seed=args.seed,
        pin_memory=(device.type == "cuda"),
        hp_delta_weight=args.hp_delta_weight,
        round_win_reward=args.round_win_reward,
        match_win_reward=args.match_win_reward,
        block_bonus=args.block_bonus,
        anti_air_bonus=args.anti_air_bonus,
        decision_stride=args.stride,
        domain_rand=not args.no_domain_rand,
        ai_latency_jitter_max=args.ai_jitter,
    )

    model = Sf2FastStackAC(OBS_DIM, FRAME_STACK, NUM_ACTIONS, hidden=args.hidden).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"Resumed weights from {args.resume}")

    optimizer = make_adam_fast(model.parameters(), lr=args.lr, eps=1e-5, device=device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-allocated GPU rollout buffers
    b_obs = torch.zeros((rollout_steps, num_envs, STACKED_OBS_DIM), device=device, dtype=torch.float32)
    b_mask = torch.zeros((rollout_steps, num_envs, NUM_ACTIONS), device=device, dtype=torch.float32)
    b_act = torch.zeros((rollout_steps, num_envs), device=device, dtype=torch.long)
    b_logp = torch.zeros((rollout_steps, num_envs), device=device, dtype=torch.float32)
    b_val = torch.zeros((rollout_steps, num_envs), device=device, dtype=torch.float32)
    b_rew = torch.zeros((rollout_steps, num_envs), device=device, dtype=torch.float32)
    b_done = torch.zeros((rollout_steps, num_envs), device=device, dtype=torch.float32)

    obs_t, mask_t = env.reset(forced_opp=-1)
    stacker = FrameStackerTorch(num_envs, OBS_DIM, FRAME_STACK, device)
    stacked_obs = stacker.reset_all(obs_t.to(device, non_blocking=True))
    done_prev = torch.zeros((num_envs,), device=device, dtype=torch.float32)

    ema_wr = np.full((NUM_CHARS,), 0.5, dtype=np.float32)
    ema_wr[0] = 1.0
    best_score = -1.0
    total_sim_sec = 0.0
    total_gpu_inf_sec = 0.0
    total_gpu_upd_sec = 0.0
    total_eval_sec = 0.0
    t_wall0 = time.perf_counter()

    pure_sim_sps = 0.0
    if args.bench:
        t_ps0 = time.perf_counter()
        dummy_a = np.zeros((num_envs,), dtype=np.uint8)
        for _ in range(200):
            env.step(dummy_a, collect_stats=False)
        pure_sim_sps = (200 * num_envs) / max(time.perf_counter() - t_ps0, 1e-6)
        obs_t, mask_t = env.reset(forced_opp=-1)
        stacked_obs = stacker.reset_all(obs_t.to(device, non_blocking=True))
        t_wall0 = time.perf_counter()

    print(
        f"Starting SF2 FastStack PPO (stack={FRAME_STACK}, hidden={args.hidden}) | device={device} bf16={use_bf16} | "
        f"envs={num_envs} threads={args.num_threads} T={rollout_steps} updates={num_updates} "
        f"total_steps={num_updates * batch_size:,} | sha={env.engine_git_sha}"
    )

    mb_size = batch_size // args.num_minibatches

    for upd in range(1, num_updates + 1):
        frac = 1.0 - (upd - 1) / max(num_updates, 1)
        cur_lr = args.lr * (0.15 + 0.85 * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # --- ROLLOUT ---
        model.eval()
        with torch.no_grad():
            for t in range(rollout_steps):
                t0 = time.perf_counter()
                mask_g = bitmask_to_float_mask(mask_t.to(device, non_blocking=True))
                b_obs[t] = stacked_obs
                b_mask[t] = mask_g
                b_done[t] = done_prev

                with make_autocast(device, use_bf16):
                    logits, val = model(stacked_obs)
                act, logp = fast_masked_sample(logits, mask_g, deterministic=False)
                b_act[t] = act
                b_logp[t] = logp
                b_val[t] = val.float()
                act_cpu = act.to("cpu", dtype=torch.uint8)
                t1 = time.perf_counter()
                total_gpu_inf_sec += (t1 - t0)

                obs_t, mask_t, rew_t, done_t, stats = env.step(act_cpu, collect_stats=True)
                t2 = time.perf_counter()
                total_sim_sec += (t2 - t1)

                b_rew[t] = rew_t.to(device, non_blocking=True)
                done_prev = done_t.to(device, non_blocking=True).float()
                stacked_obs = stacker.push(obs_t.to(device, non_blocking=True), done_prev)

                for st in stats:
                    oid = st["opponent_id"]
                    if 1 <= oid < NUM_CHARS:
                        ema_wr[oid] = 0.94 * ema_wr[oid] + 0.06 * float(st["match_won"])

            with make_autocast(device, use_bf16):
                _, next_val = model(stacked_obs)
            adv, ret = compute_gae_gpu(b_rew, b_done, b_val, next_val.float(), done_prev, args.gamma, args.gae_lambda)

        # --- PURE BF16 TENSOR CORE PPO UPDATE (Zero Python T-loop!) ---
        t_u0 = time.perf_counter()
        model.train()
        flat_obs = b_obs.reshape(batch_size, STACKED_OBS_DIM)
        flat_mask = b_mask.reshape(batch_size, NUM_ACTIONS)
        flat_act = b_act.reshape(batch_size)
        flat_logp = b_logp.reshape(batch_size)
        flat_adv = adv.reshape(batch_size)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        flat_ret = ret.reshape(batch_size)

        pg_acc = vf_acc = ent_acc = kl_acc = 0.0
        mb_cnt = 0
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(batch_size, device=device)
            for s in range(0, batch_size, mb_size):
                idx = perm[s : s + mb_size]
                with make_autocast(device, use_bf16):
                    logits, new_val = model(flat_obs[idx])
                new_logp, ent = fast_masked_eval(logits, flat_act[idx], flat_mask[idx])
                log_ratio = new_logp - flat_logp[idx]
                ratio = log_ratio.exp()
                mb_adv = flat_adv[idx]
                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef),
                ).mean()
                vf_loss = F.smooth_l1_loss(new_val.float(), flat_ret[idx], beta=1.0)
                ent_loss = ent.mean()
                loss = pg_loss + args.vf_coef * vf_loss - args.ent_coef * ent_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

                with torch.no_grad():
                    kl = ((ratio - 1.0) - log_ratio).mean()
                pg_acc += float(pg_loss.item())
                vf_acc += float(vf_loss.item())
                ent_acc += float(ent_loss.item())
                kl_acc += float(kl.item())
                mb_cnt += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        total_gpu_upd_sec += (time.perf_counter() - t_u0)

        # Matchup-Stratified PFSP Curriculum
        if upd % 5 == 0 and args.pfsp:
            weights = np.zeros((NUM_CHARS,), dtype=np.float32)
            for oid in range(1, NUM_CHARS):
                weights[oid] = float((1.0 - ema_wr[oid]) ** 2 + 0.12)
            env.set_opp_weights(weights)

        mean_train_wr = float(ema_wr[1:].mean())
        if args.anneal_outcome and mean_train_wr > 0.85 and env.cfg.hp_delta_weight > 0.25:
            env.set_reward_cfg(hp_delta_weight=0.20, round_win_reward=1.5, match_win_reward=3.0)
            print(f"[upd {upd}] Annealed rewards toward pure outcome (ema_wr={mean_train_wr:.1%})")

        if upd % args.log_every == 0 or upd == num_updates:
            steps_done = upd * batch_size
            elapsed = time.perf_counter() - t_wall0
            sps = steps_done / max(elapsed, 1e-6)
            print(
                f"upd {upd:4d}/{num_updates} | steps={steps_done:9,d} | sps={sps:8,.0f} | "
                f"ema_wr={mean_train_wr:5.1%} | ent={ent_acc/mb_cnt:.3f} | kl={kl_acc/mb_cnt:.4f} | "
                f"vf={vf_acc/mb_cnt:.3f} | lr={cur_lr:.2e}"
            )

        if (not args.bench) and (upd % args.eval_every == 0 or upd == num_updates):
            t_e0 = time.perf_counter()
            val_res = evaluate_validation(
                model, device, use_bf16,
                episodes_per_opp=args.eval_eps_per_opp,
                seed=999001,
                deterministic=True,
            )
            total_eval_sec += (time.perf_counter() - t_e0)
            score = 0.5 * val_res["overall_wr"] + 0.3 * val_res["boss4_wr"] + 0.2 * val_res["min_opp_wr"]
            opp_str = " ".join(f"{v['name'][:3]}:{v['wr']*100:.0f}%" for v in val_res["per_opp"].values())
            print(
                f"  [VAL upd={upd}] overall={val_res['overall_wr']:.1%} boss4={val_res['boss4_wr']:.1%} "
                f"min_opp={val_res['min_opp_wr']:.1%} ({time.perf_counter()-t_e0:.2f}s) | {opp_str}"
            )
            payload = {
                "model": model.state_dict(),
                "hidden": args.hidden,
                "frame_stack": FRAME_STACK,
                "obs_dim": OBS_DIM,
                "num_actions": NUM_ACTIONS,
                "obs_schema_hash": EXPECTED_OBS_SCHEMA_HASH,
                "engine_git_sha": env.engine_git_sha,
                "update": upd,
                "steps": upd * batch_size,
                "val": val_res,
            }
            atomic_save(payload, out_dir / "last.pt")
            if score >= best_score:
                best_score = score
                atomic_save(payload, out_dir / "best.pt")

    total_wall = time.perf_counter() - t_wall0
    steps_total = num_updates * batch_size
    ppo_sps = steps_total / max(total_wall, 1e-6)
    summary = {
        "steps_total": steps_total,
        "wall_sec": round(total_wall, 2),
        "pure_sim_sps": round(pure_sim_sps, 1),
        "ppo_sps": round(ppo_sps, 1),
        "sim_wait_sec": round(total_sim_sec, 3),
        "gpu_inf_sec": round(total_gpu_inf_sec, 3),
        "gpu_upd_sec": round(total_gpu_upd_sec, 3),
        "eval_sec": round(total_eval_sec, 3),
        "best_score": round(best_score, 4),
        "engine_git_sha": env.engine_git_sha,
        "obs_schema_hash": hex(EXPECTED_OBS_SCHEMA_HASH),
    }
    env.close()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Training summary:", json.dumps(summary, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--total-steps", type=int, default=20_000_000)
    p.add_argument("--hidden", type=int, default=384)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--ppo-epochs", type=int, default=3)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--hp-delta-weight", type=float, default=1.0)
    p.add_argument("--round-win-reward", type=float, default=1.0)
    p.add_argument("--match-win-reward", type=float, default=2.0)
    p.add_argument("--block-bonus", type=float, default=0.0)
    p.add_argument("--anti-air-bonus", type=float, default=0.0)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--ai-jitter", type=int, default=2)
    p.add_argument("--no-domain-rand", action="store_true")
    p.add_argument("--pfsp", action="store_true", default=True)
    p.add_argument("--anneal-outcome", action="store_true", default=True)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=60)
    p.add_argument("--eval-eps-per-opp", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "runs" / "ppo_v1"))
    args = p.parse_args()
    if args.smoke:
        args.num_envs = 128
        args.rollout_steps = 32
        args.total_steps = 8192
        args.log_every = 1
        args.eval_every = 2
        args.eval_eps_per_opp = 4
        args.out_dir = str(PROJECT_ROOT / "runs" / "smoke0")
    elif args.bench:
        args.num_envs = 512
        args.rollout_steps = 64
        args.total_steps = 1_638_400  # 50 updates steady-state benchmark
        args.log_every = 10
        args.eval_every = 9999
        args.out_dir = str(PROJECT_ROOT / "runs" / "bench_rtx4060")
    return args


if __name__ == "__main__":
    train(parse_args())
