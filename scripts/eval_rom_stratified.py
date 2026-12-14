"""Stratified 11-opponent real-ROM Difficulty-7 evaluation across unseen round-start jitters."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from reference.rom_env import JOY_LEGAL_COMBAT_MASK, PyActionToJoypad, extract_obs_from_wram
from reference.snes_oracle import SnesOracle
from training.policy import load_policy_runner
from training.sf2_env import CHAR_NAMES


def _eval_one_opp(args_tuple: tuple[str, int, list[int], bool]) -> dict[str, Any]:
    ckpt_path, opp_id, jitters, deterministic = args_tuple
    runner = load_policy_runner(ckpt_path, device="cpu", deterministic=deterministic)
    st_path = PROJECT_ROOT / ".game_data" / "oracle_states" / f"opp_{opp_id:02d}_diff7.state"
    wins = 0
    rounds_won = 0
    rounds_lost = 0
    hp_diffs: list[int] = []
    match_frames: list[int] = []
    with SnesOracle(render_video=False) as o:
        for jit in jitters:
            o.load_state(st_path)
            f0 = o.frame
            if jit > 0:
                o.step(0, frames=jit)
            q = PyActionToJoypad()
            prev_pos = None
            runner.reset_hidden()
            for _ in range(7500):
                if o.u8(0x7E0CD0) >= 2 or o.u8(0x7E0ED0) >= 2 or o.u8(0x7E00C4) in (0x08, 0x0A):
                    break
                c4, c5 = o.u8(0x7E00C4), o.u8(0x7E00C5)
                if c4 == 0x04 and c5 == 0x0A and o.u8(0x7E1ACF) == 0 and o.u8(0x7E1A63) == 0:
                    st1 = o.u8(0x7E0C03)
                    facing = 1 if (o.u8(0x7E0C14) & 0x40) != 0 else -1
                    if q.remaining > 0 and (st1 in (0x0E, 0x14) or o.u8(0x7E0C89) != 0 or facing != q.locked_facing):
                        q.abort()
                    obs, mask, prev_pos = extract_obs_from_wram(o.wram, q.remaining, prev_pos)
                    act = int(runner(obs, mask))
                    for j in q.step_frames(act, facing, 2):
                        o.step(j & JOY_LEGAL_COMBAT_MASK, frames=1)
                else:
                    q.abort()
                    prev_pos = None
                    o.step(0, frames=2)
            p1r, p2r = o.u8(0x7E0CD0), o.u8(0x7E0ED0)
            hp1 = o.u8(0x7E0C2B)
            hp2 = o.u8(0x7E0E2B)
            hp1 = 0 if hp1 >= 0xB1 else hp1
            hp2 = 0 if hp2 >= 0xB1 else hp2
            if p1r >= 2:
                wins += 1
            rounds_won += p1r
            rounds_lost += p2r
            hp_diffs.append(hp1 - hp2)
            match_frames.append(o.frame - f0)
    n = len(jitters)
    return {
        "opp_id": opp_id,
        "name": CHAR_NAMES[opp_id],
        "wins": wins,
        "matches": n,
        "win_rate": round(wins / max(n, 1), 4),
        "rounds_won": rounds_won,
        "rounds_lost": rounds_lost,
        "avg_hp_diff": round(sum(hp_diffs) / max(n, 1), 1),
        "avg_frames": round(sum(match_frames) / max(n, 1), 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--workers", type=int, default=11)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--out", type=str, default=str(PROJECT_ROOT / "verified" / "rom_stratified_eval.json"))
    args = p.parse_args()

    # Span both in-range and unseen held-out jitters [0..38]
    jitters = [int(i * 2) for i in range(args.episodes)]
    jobs = [(args.ckpt, opp, jitters, not args.stochastic) for opp in range(1, 12)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_eval_one_opp, jobs))
    elapsed = round(time.perf_counter() - t0, 2)

    prod_1cc = 1.0
    for r in rows:
        prod_1cc *= r["win_rate"]
        print(
            f"  opp={r['opp_id']:02d} {r['name']:<8} | WR={r['win_rate']:6.1%} ({r['wins']:2d}/{r['matches']}) "
            f"| rounds={r['rounds_won']:2d}-{r['rounds_lost']:2d} | avg_hp_diff={r['avg_hp_diff']:+6.1f}"
        )
    mean_wr = sum(r["win_rate"] for r in rows) / len(rows)
    min_wr = min(r["win_rate"] for r in rows)
    summary = {
        "ckpt": args.ckpt,
        "episodes_per_opp": args.episodes,
        "deterministic": not args.stochastic,
        "mean_wr": round(mean_wr, 4),
        "min_wr": round(min_wr, 4),
        "predicted_1cc_wr": round(prod_1cc, 4),
        "elapsed_sec": elapsed,
        "opponents": rows,
    }
    print(
        f"\n[ROM Stratified] mean_wr={mean_wr:.1%}, min_wr={min_wr:.1%}, "
        f"predicted_1cc={prod_1cc:.1%} in {elapsed}s"
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
