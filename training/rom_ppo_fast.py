"""Ultra-Fast Zero-IPC Pure-NumPy-Actor Multi-Worker Real-ROM PPO (`training/rom_ppo_fast.py`).

Each of 14-16 parallel `snes9x_libretro.dll` worker processes runs pure-NumPy BLAS actor forward
passes (~0.02ms/step vs 0.6ms PyTorch eager!) with zero Critic overhead during rollouts, sending
one full `T`-step rollout batch to the RTX 4060 GPU for BF16 Tensor Core Critic evaluation + PPO.

Supports:
  - Minimal Kickstart BC (`--bc-steps`) from `RyuCompassPolicy` on real ROM
  - Mandatory Critic-only warmup (`--critic-warmup`) after BC so initial critic shock never erases BC
  - Untethered Pure-Outcome PPO (`kl = 0`) + Matchup-Stratified PFSP + random start-frame jitter (0..18f)
"""

from __future__ import annotations

import argparse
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
    make_adam_fast,
    make_autocast,
)
from reference.rom_env import (
    JOY_LEGAL_COMBAT_MASK,
    PyActionToJoypad,
    extract_obs_from_wram,
)
from reference.ryu_compass import RyuCompassPolicy
from reference.snes_oracle import SnesOracle
from training.policy import (
    FRAME_STACK,
    STACKED_OBS_DIM,
    Sf2FastStackAC,
    bitmask_to_float_mask,
    numpy_actor_logits,
)
from training.sf2_env import (
    CHAR_NAMES,
    EXPECTED_OBS_SCHEMA_HASH,
    NUM_ACTIONS,
    OBS_DIM,
)


def _clamp_hp(raw: int) -> int:
    return 0 if raw >= 0xB1 else raw


def _collect_bc_worker(args_t: tuple[int, list[tuple[int, str]], int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wid, state_files, steps_target, seed, stride = args_t
    rng = np.random.default_rng(seed + wid * 97)
    states_by_id = {oid: Path(p).read_bytes() for oid, p in state_files}
    opp_ids = sorted(states_by_id.keys())
    compass = RyuCompassPolicy(seed=seed + wid)

    obs_buf = np.zeros((steps_target, STACKED_OBS_DIM), dtype=np.float32)
    mask_buf = np.zeros((steps_target,), dtype=np.int32)
    act_buf = np.zeros((steps_target,), dtype=np.int64)

    with SnesOracle(render_video=False) as o:
        act_q = PyActionToJoypad()
        prev_pos = None
        stack_buf = np.zeros((FRAME_STACK, OBS_DIM), dtype=np.float32)

        def reset_ep(idx: int) -> None:
            nonlocal prev_pos, stack_buf
            oid = opp_ids[idx % len(opp_ids)]
            o.load_state_bytes(states_by_id[oid])
            j = int(rng.integers(0, 15))
            if j > 0:
                o.step(0, frames=j)
            act_q.abort()
            compass.reset_hidden()
            prev_pos = None
            obs0, _, prev_pos = extract_obs_from_wram(o.wram, 0, None)
            stack_buf[:] = obs0[None, :]

        ep_i = wid
        reset_ep(ep_i)
        for t in range(steps_target):
            st1 = o.u8(0x7E0C03)
            facing = 1 if (o.u8(0x7E0C14) & 0x40) != 0 else -1
            if act_q.remaining > 0 and (st1 in (0x0E, 0x14) or o.u8(0x7E0C89) != 0 or facing != act_q.locked_facing):
                act_q.abort()
            obs, mask, prev_pos = extract_obs_from_wram(o.wram, act_q.remaining, prev_pos)
            stack_buf[:-1] = stack_buf[1:]
            stack_buf[-1] = obs
            act = int(compass(obs, mask))
            obs_buf[t] = stack_buf.reshape(-1)
            mask_buf[t] = mask
            act_buf[t] = act

            for joy in act_q.step_frames(act, facing, stride):
                o.step(joy & JOY_LEGAL_COMBAT_MASK, frames=1)

            if o.u8(0x7E1ACF) != 0 or o.u8(0x7E00C5) != 0x0A:
                act_q.abort()
                for _ in range(420):
                    if o.u8(0x7E0CD0) >= 2 or o.u8(0x7E0ED0) >= 2 or o.u8(0x7E00C4) in (0x06, 0x08, 0x0A):
                        break
                    if o.u8(0x7E00C4) == 0x04 and o.u8(0x7E00C5) == 0x0A and o.u8(0x7E1ACF) == 0 and o.u8(0x7E1A63) == 0:
                        break
                    o.step(0, frames=2)
                prev_pos = None
                if o.u8(0x7E0CD0) >= 2 or o.u8(0x7E0ED0) >= 2 or o.u8(0x7E00C4) in (0x06, 0x08, 0x0A):
                    ep_i += 1
                    reset_ep(ep_i)
                else:
                    obs0, _, prev_pos = extract_obs_from_wram(o.wram, 0, None)
                    stack_buf[:] = obs0[None, :]
    return obs_buf, mask_buf, act_buf


def run_bc_kickstart(
    model: Sf2FastStackAC,
    device: torch.device,
    use_bf16: bool,
    state_files: list[tuple[int, str]],
    *,
    total_samples: int = 84_000,
    workers: int = 12,
    epochs: int = 6,
    stride: int = 2,
    seed: int = 42,
) -> None:
    t0 = time.perf_counter()
    per_w = max(1000, total_samples // workers)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        chunks = pool.map(_collect_bc_worker, [(w, state_files, per_w, seed, stride) for w in range(workers)])
    obs_all = torch.from_numpy(np.concatenate([c[0] for c in chunks], axis=0)).to(device)
    mask_all = bitmask_to_float_mask(torch.from_numpy(np.concatenate([c[1] for c in chunks], axis=0)).to(device))
    act_all = torch.from_numpy(np.concatenate([c[2] for c in chunks], axis=0)).to(device)
    N = obs_all.shape[0]
    print(f"[BC Kickstart] Collected {N:,} real-ROM compass steps in {time.perf_counter()-t0:.1f}s", flush=True)

    opt = make_adam_fast(model.parameters(), lr=8e-4, device=device)
    model.train()
    mb = 1024
    for ep in range(1, epochs + 1):
        perm = torch.randperm(N, device=device)
        loss_sum = acc_sum = 0.0
        steps = 0
        for s in range(0, N, mb):
            idx = perm[s : s + mb]
            with make_autocast(device, use_bf16):
                logits, _ = model(obs_all[idx])
            logits_f = logits.float().masked_fill(mask_all[idx] < 0.5, -1e9)
            loss = F.cross_entropy(logits_f, act_all[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                loss_sum += float(loss.item())
                acc_sum += float((logits_f.argmax(dim=-1) == act_all[idx]).float().mean().item())
                steps += 1
        print(f"  [BC ep {ep}/{epochs}] loss={loss_sum/steps:.4f} acc={acc_sum/steps:.1%}", flush=True)


def _rollout_worker(
    wid: int,
    conn: mp.connection.Connection,
    state_files: list[tuple[int, str]],
    stride: int,
    seed: int,
) -> None:
    """Zero-IPC pure-NumPy-Actor worker (NO PyTorch import/overhead inside hot rollout loop!)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    rng = np.random.default_rng(seed + wid * 1337)
    states_by_id: dict[int, list[bytes]] = {}
    for oid, p in state_files:
        states_by_id.setdefault(oid, []).append(Path(p).read_bytes())
    opp_ids = sorted(states_by_id.keys())
    weights = np.ones((len(opp_ids),), dtype=np.float64) / len(opp_ids)
    shifts = np.arange(NUM_ACTIONS, dtype=np.int32)

    with SnesOracle(render_video=False) as o:
        act_q = PyActionToJoypad()
        prev_pos = None
        stack_buf = np.zeros((FRAME_STACK, OBS_DIM), dtype=np.float32)
        cur_opp = opp_ids[wid % len(opp_ids)]
        hp1_prev = hp2_prev = 176
        r1_prev = r2_prev = 0
        steps_in_ep = 0
        done_prev = 0.0

        def do_reset() -> tuple[np.ndarray, int]:
            nonlocal cur_opp, prev_pos, hp1_prev, hp2_prev, r1_prev, r2_prev, steps_in_ep
            cur_opp = int(rng.choice(opp_ids, p=weights))
            pool = states_by_id[cur_opp]
            o.load_state_bytes(pool[int(rng.integers(0, len(pool)))])
            jitter = int(rng.integers(0, 32))  # 0..31f start jitter!
            if jitter > 0:
                o.step(0, frames=jitter)
            act_q.abort()
            prev_pos = None
            hp1_prev = _clamp_hp(o.u8(0x7E0C2B))
            hp2_prev = _clamp_hp(o.u8(0x7E0E2B))
            r1_prev = o.u8(0x7E0CD0)
            r2_prev = o.u8(0x7E0ED0)
            steps_in_ep = 0
            obs0, mask0, prev_pos = extract_obs_from_wram(o.wram, 0, None)
            stack_buf[:] = obs0[None, :]
            return obs0, mask0

        obs_cur, mask_cur = do_reset()

        while True:
            cmd = conn.recv()
            tag = cmd[0]
            if tag == "close":
                break
            elif tag == "det_eval":
                np_sd, eval_oid, pairs_list = cmd[1], int(cmd[2]), cmd[3]
                wins_e = 0
                frames_e = 0
                hp_diff_e = 0.0
                eval_pool = states_by_id[eval_oid]
                for s_idx, ej in pairs_list:
                    o.load_state_bytes(eval_pool[int(s_idx) % len(eval_pool)])
                    f0 = o.frame
                    if ej > 0:
                        o.step(0, frames=int(ej))
                    aq = PyActionToJoypad()
                    pp = None
                    sb = np.zeros((FRAME_STACK, OBS_DIM), dtype=np.float32)
                    o0, m0, pp = extract_obs_from_wram(o.wram, 0, None)
                    sb[:] = o0[None, :]
                    for _ in range(7500):
                        if o.u8(0x7E0CD0) >= 2 or o.u8(0x7E0ED0) >= 2 or o.u8(0x7E00C4) in (0x06, 0x08, 0x0A) or o.u8(0x7E1A78) != 0:
                            break
                        c4e, c5e = o.u8(0x7E00C4), o.u8(0x7E00C5)
                        if c4e == 0x04 and c5e == 0x0A and o.u8(0x7E1ACF) == 0 and o.u8(0x7E1A63) == 0:
                            st1e = o.u8(0x7E0C03)
                            fe = 1 if (o.u8(0x7E0C14) & 0x40) != 0 else -1
                            if aq.remaining > 0 and (st1e in (0x0E, 0x14) or o.u8(0x7E0C89) != 0 or fe != aq.locked_facing):
                                aq.abort()
                            oe, me, pp = extract_obs_from_wram(o.wram, aq.remaining, pp)
                            sb[:-1] = sb[1:]
                            sb[-1] = oe
                            lgs = numpy_actor_logits(sb.reshape(STACKED_OBS_DIM), np_sd)
                            lgs = np.where(((me >> shifts) & 1) != 0, lgs, -1e9)
                            ae = int(np.argmax(lgs))
                            for jy in aq.step_frames(ae, fe, stride):
                                o.step(jy & JOY_LEGAL_COMBAT_MASK, frames=1)
                        else:
                            aq.abort()
                            pp = None
                            o.step(0, frames=2)
                    if o.u8(0x7E0CD0) >= 2 or o.u8(0x7E1A78) != 0 or o.u8(0x7E00C4) == 0x06:
                        wins_e += 1
                    frames_e += (o.frame - f0)
                    hp_diff_e += float(_clamp_hp(o.u8(0x7E0C2B)) - _clamp_hp(o.u8(0x7E0E2B)))
                # Restore training episode cleanly
                obs_cur, mask_cur = do_reset()
                done_prev = 0.0
                conn.send((wins_e, len(pairs_list), frames_e, hp_diff_e))
            elif tag == "rollout":
                np_sd, T, w_map, hp_w = cmd[1], int(cmd[2]), cmd[3], float(cmd[4])
                if w_map is not None:
                    arr = np.array([max(float(w_map.get(oid, 0.1)), 0.05) for oid in opp_ids], dtype=np.float64)
                    weights = arr / arr.sum()

                b_obs = np.zeros((T, STACKED_OBS_DIM), dtype=np.float32)
                b_mask = np.zeros((T,), dtype=np.int32)
                b_act = np.zeros((T,), dtype=np.int64)
                b_logp = np.zeros((T,), dtype=np.float32)
                b_rew = np.zeros((T,), dtype=np.float32)
                b_done = np.zeros((T,), dtype=np.float32)
                ep_infos: list[dict] = []

                for t in range(T):
                    stacked_flat = stack_buf.reshape(STACKED_OBS_DIM)
                    b_obs[t] = stacked_flat
                    b_mask[t] = mask_cur
                    b_done[t] = done_prev

                    # Pure-NumPy BLAS actor forward + masked softmax sampling (~0.02ms!)
                    logits = numpy_actor_logits(stacked_flat, np_sd)
                    legal = ((mask_cur >> shifts) & 1) != 0
                    logits = np.where(legal, logits, -1e9)
                    l_shift = logits - logits.max()
                    exps = np.exp(np.clip(l_shift, -30.0, 0.0))
                    probs = exps / exps.sum()
                    act = int(rng.choice(NUM_ACTIONS, p=probs))
                    b_act[t] = act
                    b_logp[t] = float(np.log(max(probs[act], 1e-12)))

                    # Step real SNES ROM
                    st1 = o.u8(0x7E0C03)
                    facing = 1 if (o.u8(0x7E0C14) & 0x40) != 0 else -1
                    if act_q.remaining > 0 and (st1 in (0x0E, 0x14) or o.u8(0x7E0C89) != 0 or facing != act_q.locked_facing):
                        act_q.abort()
                    for joy in act_q.step_frames(act, facing, stride):
                        o.step(joy & JOY_LEGAL_COMBAT_MASK, frames=1)
                    steps_in_ep += 1

                    hp1 = _clamp_hp(o.u8(0x7E0C2B))
                    hp2 = _clamp_hp(o.u8(0x7E0E2B))
                    rew = hp_w * ((hp2_prev - hp2) - (hp1_prev - hp1)) / 176.0
                    hp1_prev, hp2_prev = hp1, hp2

                    done = False
                    if o.u8(0x7E1ACF) != 0 or o.u8(0x7E00C5) != 0x0A:
                        act_q.abort()
                        for _ in range(420):
                            r1n, r2n = o.u8(0x7E0CD0), o.u8(0x7E0ED0)
                            c4n, c5n = o.u8(0x7E00C4), o.u8(0x7E00C5)
                            if r1n >= 2 or r2n >= 2 or c4n in (0x06, 0x08, 0x0A) or o.u8(0x7E1A78) != 0:
                                break
                            if c4n == 0x04 and c5n == 0x0A and o.u8(0x7E1ACF) == 0 and o.u8(0x7E1A63) == 0:
                                break
                            o.step(0, frames=2)
                        r1, r2 = o.u8(0x7E0CD0), o.u8(0x7E0ED0)
                        if r1 > r1_prev:
                            rew += 1.5
                        elif r2 > r2_prev:
                            rew -= 1.5
                        r1_prev, r2_prev = r1, r2
                        hp1_prev = _clamp_hp(o.u8(0x7E0C2B))
                        hp2_prev = _clamp_hp(o.u8(0x7E0E2B))
                        prev_pos = None

                    r1, r2 = o.u8(0x7E0CD0), o.u8(0x7E0ED0)
                    won = (r1 >= 2) or (o.u8(0x7E1A78) != 0) or (o.u8(0x7E00C4) == 0x06)
                    lost = (r2 >= 2) or (o.u8(0x7E00C4) in (0x08, 0x0A)) or (o.u8(0x7E1AC6) != 0)
                    if won or lost or steps_in_ep >= 4800:
                        done = True
                        if won:
                            rew += 3.0 + 0.6 * max(0.0, 1.0 - steps_in_ep / 4800.0)
                        elif lost:
                            rew -= 3.0
                        else:
                            rew -= 1.5  # Discourage stalling / timeout loops
                        ep_infos.append({"opponent_id": cur_opp, "match_won": 1 if won else 0, "steps": steps_in_ep})
                        obs_cur, mask_cur = do_reset()
                    else:
                        obs_cur, mask_cur, prev_pos = extract_obs_from_wram(o.wram, act_q.remaining, prev_pos)
                        stack_buf[:-1] = stack_buf[1:]
                        stack_buf[-1] = obs_cur

                    b_rew[t] = rew
                    done_prev = 1.0 if done else 0.0

                last_obs = stack_buf.reshape(STACKED_OBS_DIM).copy()
                conn.send((b_obs, b_mask, b_act, b_logp, b_rew, b_done, last_obs, done_prev, ep_infos))


def train_rom_fast(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = configure_torch_fast(device)

    oracle_dir = Path(args.oracle_dir)
    state_files: list[tuple[int, str]] = []
    search_dirs = [oracle_dir]
    if args.extra_states_dir:
        search_dirs.append(Path(args.extra_states_dir))
    for sdir in search_dirs:
        if not sdir.exists():
            continue
        for p in sorted(sdir.glob("opp_*.state")):
            parts = p.stem.split("_")
            if len(parts) < 2 or not parts[1].isdigit():
                continue
            oid = int(parts[1])
            if 1 <= oid <= 11:
                if args.only_opp >= 0 and oid != args.only_opp:
                    continue
                state_files.append((oid, str(p)))
    assert state_files, f"No opp_*.state files in {search_dirs} (only_opp={args.only_opp})"
    uniq_opps = sorted({x[0] for x in state_files})
    print(
        f"Real-ROM Fast-NumPy PPO across {len(uniq_opps)} Diff-7 opponents "
        f"({len(state_files)} distinct PRNG states): {[CHAR_NAMES[x] for x in uniq_opps]}",
        flush=True,
    )

    model = Sf2FastStackAC(OBS_DIM, FRAME_STACK, NUM_ACTIONS, hidden=args.hidden).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded initial weights from {args.resume}", flush=True)

    if args.bc_steps > 0:
        run_bc_kickstart(
            model, device, use_bf16, state_files,
            total_samples=args.bc_steps, workers=min(12, args.workers), epochs=args.bc_epochs,
            stride=args.stride, seed=args.seed,
        )

    optimizer = make_adam_fast(model.parameters(), lr=args.lr, eps=1e-5, device=device)
    critic_params = [p for n, p in model.named_parameters() if n.startswith("critic_")]
    critic_opt = make_adam_fast(critic_params, lr=5e-4, eps=1e-5, device=device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    W = args.workers
    T = args.rollout_steps
    batch_size = W * T
    num_updates = max(1, args.total_steps // batch_size)

    ctx = mp.get_context("spawn")
    conns = []
    procs = []
    for wid in range(W):
        pc, cc = ctx.Pipe()
        p = ctx.Process(target=_rollout_worker, args=(wid, cc, state_files, args.stride, args.seed))
        p.start()
        cc.close()
        conns.append(pc)
        procs.append(p)

    ema_wr = {oid: 0.5 for oid, _ in state_files}
    best_score = -1.0
    t0 = time.perf_counter()

    try:
        for upd in range(1, num_updates + 1):
            frac = 1.0 - (upd - 1) / max(num_updates, 1)
            cur_lr = args.lr * (0.15 + 0.85 * frac)
            cur_ent = args.ent_coef * (0.15 + 0.85 * frac)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            np_sd = model.export_numpy_actor()
            w_map = {oid: float((1.0 - wr) ** 2 + 0.12) for oid, wr in ema_wr.items()} if upd > 5 else None
            mean_wr_now = float(np.mean(list(ema_wr.values())))
            hp_w = 0.25 if mean_wr_now > 0.88 else 1.0

            for c in conns:
                c.send(("rollout", np_sd, T, w_map, hp_w))
            packets = [c.recv() for c in conns]

            b_obs = torch.from_numpy(np.stack([p[0] for p in packets], axis=1)).to(device)
            b_mask = bitmask_to_float_mask(torch.from_numpy(np.stack([p[1] for p in packets], axis=1)).to(device))
            b_act = torch.from_numpy(np.stack([p[2] for p in packets], axis=1)).to(device)
            b_logp = torch.from_numpy(np.stack([p[3] for p in packets], axis=1)).to(device)
            b_rew = torch.from_numpy(np.stack([p[4] for p in packets], axis=1)).to(device)
            b_done = torch.from_numpy(np.stack([p[5] for p in packets], axis=1)).to(device)
            last_obs = torch.from_numpy(np.stack([p[6] for p in packets], axis=0)).to(device)
            next_done = torch.tensor([p[7] for p in packets], device=device, dtype=torch.float32)

            for p in packets:
                for info in p[8]:
                    oid = info["opponent_id"]
                    ema_wr[oid] = 0.90 * ema_wr[oid] + 0.10 * float(info["match_won"])

            # Compute ALL Critic values in ONE batched BF16 GPU forward pass!
            model.eval()
            with torch.no_grad(), make_autocast(device, use_bf16):
                _, b_val_flat = model(b_obs.reshape(batch_size, STACKED_OBS_DIM))
                b_val = b_val_flat.float().reshape(T, W)
                _, next_val = model(last_obs)
                next_val = next_val.float()

            adv, ret = compute_gae_gpu(b_rew, b_done, b_val, next_val, next_done, args.gamma, 0.95)

            model.train()
            flat_obs = b_obs.reshape(batch_size, STACKED_OBS_DIM)
            flat_mask = b_mask.reshape(batch_size, NUM_ACTIONS)
            flat_act = b_act.reshape(batch_size)
            flat_logp = b_logp.reshape(batch_size)
            flat_adv = adv.reshape(batch_size)
            flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
            flat_ret = ret.reshape(batch_size)
            mb = max(256, batch_size // 4)

            is_critic_warmup = upd <= args.critic_warmup
            ent_acc = kl_acc = vf_acc = 0.0
            cnt = 0
            for _ in range(args.ppo_epochs):
                perm = torch.randperm(batch_size, device=device)
                for s in range(0, batch_size, mb):
                    idx = perm[s : s + mb]
                    with make_autocast(device, use_bf16):
                        logits, new_val = model(flat_obs[idx])
                    vf_loss = F.smooth_l1_loss(new_val.float(), flat_ret[idx], beta=1.0)
                    if is_critic_warmup:
                        critic_opt.zero_grad(set_to_none=True)
                        vf_loss.backward()
                        nn.utils.clip_grad_norm_(critic_params, 0.5)
                        critic_opt.step()
                        vf_acc += float(vf_loss.item())
                        cnt += 1
                    else:
                        new_logp, ent = fast_masked_eval(logits, flat_act[idx], flat_mask[idx])
                        log_ratio = new_logp - flat_logp[idx]
                        ratio = log_ratio.exp()
                        mb_adv = flat_adv[idx]
                        pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 0.82, 1.18)).mean()
                        loss = pg_loss + 0.5 * vf_loss - cur_ent * ent.mean()
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        optimizer.step()
                        with torch.no_grad():
                            kl_acc += float(((ratio - 1.0) - log_ratio).mean().item())
                            ent_acc += float(ent.mean().item())
                            vf_acc += float(vf_loss.item())
                            cnt += 1

            if upd % args.log_every == 0 or upd == num_updates:
                steps_done = upd * batch_size
                sps = steps_done / max(time.perf_counter() - t0, 1e-6)
                mean_wr = float(np.mean(list(ema_wr.values())))
                min_wr = float(np.min(list(ema_wr.values())))
                opp_s = " ".join(f"{CHAR_NAMES[k][:3]}:{v*100:.0f}%" for k, v in sorted(ema_wr.items()))
                tag = "CRIT-WU" if is_critic_warmup else "ROM-PPO"
                score = 0.6 * mean_wr + 0.4 * min_wr
                det_wr_str = ""
                det_score = score
                det_wr_val = -1.0
                if args.det_eval and len(uniq_opps) == 1 and upd > args.critic_warmup:
                    eval_oid = uniq_opps[0]
                    eval_sd = model.export_numpy_actor()
                    n_states = sum(1 for x in state_files if x[0] == eval_oid)
                    # Distribute up to 112 distinct (state_idx, jitter) pairs across W workers
                    n_eval = min(112, max(42, n_states * 4))
                    all_pairs = [(k % n_states, (k * 7) % 29) for k in range(n_eval)]
                    for wi, c in enumerate(conns):
                        chunk = [pair for idx_p, pair in enumerate(all_pairs) if idx_p % W == wi]
                        c.send(("det_eval", eval_sd, eval_oid, chunk))
                    eres = [c.recv() for c in conns]
                    tw = sum(x[0] for x in eres)
                    tn = sum(x[1] for x in eres)
                    tf = sum(x[2] for x in eres) / max(tn, 1)
                    thp = sum(x[3] for x in eres) / max(tn, 1)
                    det_wr_val = tw / max(tn, 1)
                    # Tie-break by HP diff and faster KO so policy stays crisp & decisive
                    det_score = det_wr_val + 0.0001 * thp - 0.000001 * tf
                    det_wr_str = f" | DET={det_wr_val:5.1%} ({tw}/{tn}, avg_f={tf:.0f}, hp={thp:+.0f})"
                print(
                    f"[{tag} upd {upd:3d}/{num_updates}] steps={steps_done:8,d} sps={sps:6,.0f} "
                    f"mean={mean_wr:5.1%} min={min_wr:5.1%} ent={ent_acc/max(cnt,1):.2f} kl={kl_acc/max(cnt,1):.4f} vf={vf_acc/max(cnt,1):.3f} | {opp_s}{det_wr_str}",
                    flush=True,
                )
                payload = {
                    "model": model.state_dict(),
                    "hidden": args.hidden,
                    "frame_stack": FRAME_STACK,
                    "obs_dim": OBS_DIM,
                    "num_actions": NUM_ACTIONS,
                    "obs_schema_hash": EXPECTED_OBS_SCHEMA_HASH,
                    "source": "rom_ppo_fast",
                    "ema_wr": ema_wr,
                    "det_wr": det_wr_val,
                    "steps": steps_done,
                }
                tmp = out_dir / "last.pt.tmp"
                torch.save(payload, tmp)
                os.replace(tmp, out_dir / "last.pt")
                if det_score >= best_score and upd > args.critic_warmup:
                    best_score = det_score
                    tmp2 = out_dir / "best.pt.tmp"
                    torch.save(payload, tmp2)
                    os.replace(tmp2, out_dir / "best.pt")
                if args.det_eval and len(uniq_opps) == 1 and args.stop_wr > 0.0 and det_wr_val >= args.stop_wr and min_wr >= args.min_ema:
                    print(f"[EARLY-STOP] Reached DET={det_wr_val:.1%} >= {args.stop_wr:.1%} and EMA={min_wr:.1%} >= {args.min_ema:.1%} at upd={upd}!", flush=True)
                    break
                if (not args.det_eval) and args.stop_wr > 0.0 and upd >= max(40, args.critic_warmup + 25) and min_wr >= args.stop_wr:
                    print(f"[EARLY-STOP] Reached min_wr={min_wr:.1%} >= {args.stop_wr:.1%} at upd={upd}!", flush=True)
                    break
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
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--oracle-dir", type=str, default=str(PROJECT_ROOT / ".game_data" / "oracle_states"))
    p.add_argument("--extra-states-dir", type=str, default="")
    p.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "runs" / "rom_wave2a"))
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=3_000_000)
    p.add_argument("--bc-steps", type=int, default=96_000)
    p.add_argument("--bc-epochs", type=int, default=6)
    p.add_argument("--critic-warmup", type=int, default=12)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--ent-coef", type=float, default=0.008)
    p.add_argument("--ppo-epochs", type=int, default=3)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--only-opp", type=int, default=-1)
    p.add_argument("--stop-wr", type=float, default=0.0)
    p.add_argument("--min-ema", type=float, default=0.0)
    p.add_argument("--det-eval", action="store_true")
    train_rom_fast(p.parse_args())


if __name__ == "__main__":
    main()
