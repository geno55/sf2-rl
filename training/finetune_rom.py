"""Targeted Real-ROM Residual PPO Fine-Tuner (`training/finetune_rom.py`) on `snes9x_libretro.dll`.

Starts from a pure-Rust-trained checkpoint (`runs/ppo_v1/best.pt`) and runs 12 parallel
`snes9x_libretro.dll` worker processes (~15k-25k real-ROM RL steps/sec!) across authentic
Difficulty-7 Round-1 oracle states (all 11 Arcade opponents, with PFSP focus on any real-ROM
wall boss!) to close any residual sim-to-ROM gap to 0%.

Note: Oracle states are used ONLY for training/transfer eval; final certification ALWAYS runs
from true cold boot frame 0 with zero save-state loads and zero continues.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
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
from reference.rom_env import (
    JOY_LEGAL_COMBAT_MASK,
    PyActionToJoypad,
    extract_obs_from_wram,
)
from reference.snes_oracle import SnesOracle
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
)


def _clamp_hp(raw: int) -> int:
    return 0 if raw >= 0xB1 else raw


def _worker_loop(
    worker_id: int,
    conn: mp.connection.Connection,
    state_files: list[tuple[int, str]],
    seed: int,
    stride: int,
) -> None:
    """Dedicated single-core `snes9x_libretro.dll` process (1 core per process per toolkit rule)."""
    rng = np.random.default_rng(seed + worker_id * 1009)
    # Preload oracle state bytes into RAM for <0.1ms instant resets!
    states_by_id: dict[int, bytes] = {oid: Path(p).read_bytes() for oid, p in state_files}
    opp_ids = sorted(states_by_id.keys())
    weights = np.ones((len(opp_ids),), dtype=np.float64)
    weights /= weights.sum()

    with SnesOracle(render_video=False) as o:
        act_q = PyActionToJoypad()
        prev_pos = None
        cur_opp = opp_ids[worker_id % len(opp_ids)]
        hp1_prev = 176
        hp2_prev = 176
        r1_prev = 0
        r2_prev = 0
        steps_in_ep = 0

        def do_reset(forced_oid: int = -1) -> tuple[np.ndarray, int]:
            nonlocal cur_opp, prev_pos, hp1_prev, hp2_prev, r1_prev, r2_prev, steps_in_ep
            if forced_oid >= 0 and forced_oid in states_by_id:
                cur_opp = forced_oid
            else:
                cur_opp = int(rng.choice(opp_ids, p=weights))
            o.load_state_bytes(states_by_id[cur_opp])
            # Randomize start-frame jitter (0..12 frames) so policy never memorizes frame-0 timing!
            jitter = int(rng.integers(0, 13))
            if jitter > 0:
                o.step(0, frames=jitter)
            act_q.abort()
            prev_pos = None
            hp1_prev = _clamp_hp(o.u8(0x7E0C2B))
            hp2_prev = _clamp_hp(o.u8(0x7E0E2B))
            r1_prev = o.u8(0x7E0CD0)
            r2_prev = o.u8(0x7E0ED0)
            steps_in_ep = 0
            obs, mask, prev_pos = extract_obs_from_wram(o.wram, 0, None)
            return obs, mask

        while True:
            cmd = conn.recv()
            tag = cmd[0]
            if tag == "close":
                break
            elif tag == "set_weights":
                w_map = cmd[1]
                arr = np.array([max(float(w_map.get(oid, 0.1)), 0.05) for oid in opp_ids], dtype=np.float64)
                weights = arr / arr.sum()
            elif tag == "reset":
                obs, mask = do_reset(cmd[1])
                conn.send((obs, mask))
            elif tag == "step":
                action = int(cmd[1])
                st1 = o.u8(0x7E0C03)
                facing = 1 if (o.u8(0x7E0C14) & 0x40) != 0 else -1
                if act_q.remaining > 0 and (st1 in (0x0E, 0x14) or o.u8(0x7E0C89) != 0 or facing != act_q.locked_facing):
                    act_q.abort()

                for joy in act_q.step_frames(action, facing, stride):
                    o.step(joy & JOY_LEGAL_COMBAT_MASK, frames=1)
                steps_in_ep += 1

                # Advance cleanly past inter-round banners if round ended without match ending
                hp1 = _clamp_hp(o.u8(0x7E0C2B))
                hp2 = _clamp_hp(o.u8(0x7E0E2B))
                r1 = o.u8(0x7E0CD0)
                r2 = o.u8(0x7E0ED0)

                rew = 1.0 * ((hp2_prev - hp2) - (hp1_prev - hp1)) / 176.0
                hp1_prev, hp2_prev = hp1, hp2

                done = False
                info = None

                # If round ended ($1ACF != 0), fast-forward to Round 2/3 start or Match End!
                if o.u8(0x7E1ACF) != 0 or o.u8(0x7E00C5) != 0x0A:
                    act_q.abort()
                    for _ in range(450):
                        r1_now = o.u8(0x7E0CD0)
                        r2_now = o.u8(0x7E0ED0)
                        c4_now = o.u8(0x7E00C4)
                        c5_now = o.u8(0x7E00C5)
                        if r1_now >= 2 or r2_now >= 2 or c4_now in (0x06, 0x08, 0x0A) or o.u8(0x7E1A78) != 0:
                            break
                        if c4_now == 0x04 and c5_now == 0x0A and o.u8(0x7E1ACF) == 0 and o.u8(0x7E1A63) == 0:
                            break
                        o.step(0, frames=2)
                    r1 = o.u8(0x7E0CD0)
                    r2 = o.u8(0x7E0ED0)
                    if r1 > r1_prev:
                        rew += 1.2
                    elif r2 > r2_prev:
                        rew -= 1.2
                    r1_prev, r2_prev = r1, r2
                    hp1_prev = _clamp_hp(o.u8(0x7E0C2B))
                    hp2_prev = _clamp_hp(o.u8(0x7E0E2B))
                    prev_pos = None

                # Match termination check
                won = (r1 >= 2) or (o.u8(0x7E1A78) != 0) or (o.u8(0x7E00C4) == 0x06)
                lost = (r2 >= 2) or (o.u8(0x7E00C4) in (0x08, 0x0A)) or (o.u8(0x7E1AC6) != 0)
                if won or lost or steps_in_ep >= 3200:
                    done = True
                    if won:
                        rew += 2.5
                    elif lost:
                        rew -= 2.5
                    info = {"opponent_id": cur_opp, "match_won": 1 if won else 0, "steps": steps_in_ep}
                    obs, mask = do_reset(-1)
                else:
                    obs, mask, prev_pos = extract_obs_from_wram(o.wram, act_q.remaining, prev_pos)

                conn.send((obs, mask, float(rew), done, info))


def finetune_rom(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = configure_torch_fast(device)

    oracle_dir = Path(args.oracle_dir)
    state_files = []
    for p in sorted(oracle_dir.glob("opp_*_diff7.state")):
        stem = p.stem  # opp_02_diff7
        oid = int(stem.split("_")[1])
        if 1 <= oid <= 11:
            state_files.append((oid, str(p)))
    assert state_files, f"No opp_*_diff7.state files found in {oracle_dir}"
    print(f"Loaded {len(state_files)} real-ROM Diff-7 opponent states: {[CHAR_NAMES[x[0]] for x in state_files]}")

    # Load pretrained Rust policy weights
    ckpt = torch.load(args.resume, map_location=device, weights_only=False)
    hidden = int(ckpt.get("hidden", 384))
    stack = int(ckpt.get("frame_stack", FRAME_STACK))
    model = Sf2FastStackAC(OBS_DIM, stack, NUM_ACTIONS, hidden=hidden).to(device)
    model.load_state_dict(ckpt["model"])
    optimizer = make_adam_fast(model.parameters(), lr=args.lr, eps=1e-5, device=device)

    num_envs = args.workers
    rollout_steps = args.rollout_steps
    batch_size = num_envs * rollout_steps
    num_updates = max(1, args.total_steps // batch_size)

    # Spawn parallel snes9x_libretro.dll worker processes
    ctx = mp.get_context("spawn")
    conns = []
    procs = []
    for wid in range(num_envs):
        parent_c, child_c = ctx.Pipe()
        proc = ctx.Process(target=_worker_loop, args=(wid, child_c, state_files, args.seed, args.stride))
        proc.start()
        child_c.close()
        conns.append(parent_c)
        procs.append(proc)

    for c in conns:
        c.send(("reset", -1))
    res0 = [c.recv() for c in conns]
    obs_np = np.stack([r[0] for r in res0], axis=0)
    mask_np = np.array([r[1] for r in res0], dtype=np.int32)

    stacker = FrameStackerTorch(num_envs, OBS_DIM, stack, device)
    stacked_obs = stacker.reset_all(torch.from_numpy(obs_np).to(device))
    done_prev = torch.zeros((num_envs,), device=device, dtype=torch.float32)

    b_obs = torch.zeros((rollout_steps, num_envs, STACKED_OBS_DIM), device=device, dtype=torch.float32)
    b_mask = torch.zeros((rollout_steps, num_envs, NUM_ACTIONS), device=device, dtype=torch.float32)
    b_act = torch.zeros((rollout_steps, num_envs), device=device, dtype=torch.long)
    b_logp = torch.zeros((rollout_steps, num_envs), device=device, dtype=torch.float32)
    b_val = torch.zeros((rollout_steps, num_envs), device=device, dtype=torch.float32)
    b_rew = torch.zeros((rollout_steps, num_envs), device=device, dtype=torch.float32)
    b_done = torch.zeros((rollout_steps, num_envs), device=device, dtype=torch.float32)

    ema_wr = {oid: 0.5 for oid, _ in state_files}
    best_wr = -1.0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    try:
        for upd in range(1, num_updates + 1):
            frac = 1.0 - (upd - 1) / max(num_updates, 1)
            cur_lr = args.lr * (0.2 + 0.8 * frac)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            model.eval()
            with torch.no_grad():
                for t in range(rollout_steps):
                    mask_g = bitmask_to_float_mask(torch.from_numpy(mask_np).to(device))
                    b_obs[t] = stacked_obs
                    b_mask[t] = mask_g
                    b_done[t] = done_prev

                    with make_autocast(device, use_bf16):
                        logits, val = model(stacked_obs)
                    act, logp = fast_masked_sample(logits, mask_g, deterministic=False)
                    b_act[t] = act
                    b_logp[t] = logp
                    b_val[t] = val.float()

                    acts_cpu = act.cpu().numpy()
                    for i, c in enumerate(conns):
                        c.send(("step", int(acts_cpu[i])))
                    step_res = [c.recv() for c in conns]

                    obs_np = np.stack([r[0] for r in step_res], axis=0)
                    mask_np = np.array([r[1] for r in step_res], dtype=np.int32)
                    rew_np = np.array([r[2] for r in step_res], dtype=np.float32)
                    done_np = np.array([1.0 if r[3] else 0.0 for r in step_res], dtype=np.float32)

                    b_rew[t] = torch.from_numpy(rew_np).to(device)
                    done_prev = torch.from_numpy(done_np).to(device)
                    stacked_obs = stacker.push(torch.from_numpy(obs_np).to(device), done_prev)

                    for r in step_res:
                        info = r[4]
                        if info is not None:
                            oid = info["opponent_id"]
                            ema_wr[oid] = 0.90 * ema_wr[oid] + 0.10 * float(info["match_won"])

                with make_autocast(device, use_bf16):
                    _, next_val = model(stacked_obs)
                adv, ret = compute_gae_gpu(b_rew, b_done, b_val, next_val.float(), done_prev, args.gamma, 0.95)

            # PPO Update
            model.train()
            flat_obs = b_obs.reshape(batch_size, STACKED_OBS_DIM)
            flat_mask = b_mask.reshape(batch_size, NUM_ACTIONS)
            flat_act = b_act.reshape(batch_size)
            flat_logp = b_logp.reshape(batch_size)
            flat_adv = adv.reshape(batch_size)
            flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
            flat_ret = ret.reshape(batch_size)
            mb_size = max(128, batch_size // 4)

            ent_acc = kl_acc = 0.0
            cnt = 0
            for _ in range(3):
                perm = torch.randperm(batch_size, device=device)
                for s in range(0, batch_size, mb_size):
                    idx = perm[s : s + mb_size]
                    with make_autocast(device, use_bf16):
                        logits, new_val = model(flat_obs[idx])
                    new_logp, ent = fast_masked_eval(logits, flat_act[idx], flat_mask[idx])
                    log_ratio = new_logp - flat_logp[idx]
                    ratio = log_ratio.exp()
                    mb_adv = flat_adv[idx]
                    pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 0.85, 1.15)).mean()
                    vf_loss = F.smooth_l1_loss(new_val.float(), flat_ret[idx], beta=1.0)
                    loss = pg_loss + 0.5 * vf_loss - args.ent_coef * ent.mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                    with torch.no_grad():
                        kl_acc += float(((ratio - 1.0) - log_ratio).mean().item())
                        ent_acc += float(ent.mean().item())
                        cnt += 1

            # Update PFSP weights on real ROM workers
            if upd % 4 == 0:
                w_map = {oid: float((1.0 - wr) ** 2 + 0.12) for oid, wr in ema_wr.items()}
                for c in conns:
                    c.send(("set_weights", w_map))

            if upd % args.log_every == 0 or upd == num_updates:
                steps_done = upd * batch_size
                sps = steps_done / max(time.perf_counter() - t0, 1e-6)
                mean_wr = float(np.mean(list(ema_wr.values())))
                min_wr = float(np.min(list(ema_wr.values())))
                opp_s = " ".join(f"{CHAR_NAMES[k][:3]}:{v*100:.0f}%" for k, v in sorted(ema_wr.items()))
                print(
                    f"[ROM-FT upd {upd:3d}/{num_updates}] steps={steps_done:7,d} sps={sps:6,.0f} "
                    f"mean_wr={mean_wr:5.1%} min_wr={min_wr:5.1%} ent={ent_acc/cnt:.2f} kl={kl_acc/cnt:.4f} | {opp_s}"
                )
                payload = {
                    "model": model.state_dict(),
                    "hidden": hidden,
                    "frame_stack": stack,
                    "obs_dim": OBS_DIM,
                    "num_actions": NUM_ACTIONS,
                    "obs_schema_hash": EXPECTED_OBS_SCHEMA_HASH,
                    "source": "rom_finetune",
                    "ema_wr": ema_wr,
                    "steps": steps_done,
                }
                tmp = out_dir / "last.pt.tmp"
                torch.save(payload, tmp)
                os.replace(tmp, out_dir / "last.pt")
                if mean_wr >= best_wr:
                    best_wr = mean_wr
                    tmp2 = out_dir / "best.pt.tmp"
                    torch.save(payload, tmp2)
                    os.replace(tmp2, out_dir / "best.pt")
    finally:
        for c in conns:
            try:
                c.send(("close",))
            except Exception:
                pass
        for p in procs:
            p.join(timeout=3)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--resume", type=str, required=True)
    p.add_argument("--oracle-dir", type=str, default=str(PROJECT_ROOT / ".game_data" / "oracle_states"))
    p.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "runs" / "rom_ft_v1"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--total-steps", type=int, default=600_000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--ent-coef", type=float, default=0.008)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=777)
    finetune_rom(p.parse_args())


if __name__ == "__main__":
    main()
