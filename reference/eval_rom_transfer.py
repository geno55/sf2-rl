r"""Real-ROM Sim-to-ROM Transfer & Cold-Boot 1CC Proof Verifier (`reference/eval_rom_transfer.py`).

Drives `C:\RetroArch-Win64\downloads\snes\Street Fighter II (USA).sfc` via `snes9x_libretro.dll`
using the EXACT same `Sf2RecurrentAC` PyTorch checkpoint, `ObsAdapter`, and `ActionToJoypad`.

Modes:
  - `--mode arcade`: Full cold-boot Difficulty-7 (8 stars) Ryu 1CC run(s) with zero continues,
                     zero save-state loads, zero RAM edits, plus bot-free joypad replay hash proof!
  - `--mode states`: Fast per-opponent transfer audit against `.game_data/oracle_states/opp_*_diff7.state`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from reference.rom_env import (
    JOY_LEGAL_COMBAT_MASK,
    PyActionToJoypad,
    extract_obs_from_wram,
    run_arcade_1cc_policy,
)
from reference.snes_oracle import DEFAULT_CORE_PATH, DEFAULT_ROM_PATH, SnesOracle
from training.policy import load_policy_runner
from training.sf2_env import CHAR_NAMES


def verify_bot_free_replay(replay_path: Path, expected_hash: str, expected_frames: int) -> dict[str, Any]:
    """Replay raw recorded joypad stream from true cold boot WITHOUT loading any policy/ML code."""
    data = json.loads(replay_path.read_text(encoding="utf-8"))
    runs = data["runs"]
    with SnesOracle(render_video=False) as o:
        for p1, p2, count in runs:
            o.step(int(p1), frames=int(count), p2=int(p2))
        actual_hash = o.ram_hash()
        res = {
            "ok": (actual_hash == expected_hash and o.frame == expected_frames),
            "expected_hash": expected_hash,
            "actual_hash": actual_hash,
            "expected_frames": expected_frames,
            "actual_frames": o.frame,
            "difficulty": o.u8(0x7F7F50),
            "continues_used": o.u8(0x7E1A73),
            "matches_won": o.u8(0x7E1A84),
            "ending_c4": o.u8(0x7E00C4),
            "ending_char": o.u8(0x7E1A86),
            "credits_f9": o.u8(0x7E00F9),
            "bison_flag_1a78": o.u8(0x7E1A78),
        }
    return res


def _run_one_arcade_seed(args_tuple: tuple[str, int, int, bool, float]) -> dict[str, Any]:
    ckpt_path, delay, jitter, det, temp = args_tuple
    runner = load_policy_runner(ckpt_path, device="cpu", deterministic=det, temperature=temp)
    with SnesOracle(render_video=False) as o:
        res = run_arcade_1cc_policy(
            o,
            runner,
            extra_select_delay=delay,
            round_start_jitter=jitter,
            max_frames=90000,
            stride=2,
        )
    res["delay"] = delay
    res["jitter"] = jitter
    return res


def eval_states(ckpt_path: str, deterministic: bool = True, temperature: float = 1.0) -> dict[str, Any]:
    runner = load_policy_runner(ckpt_path, device="cpu", deterministic=deterministic, temperature=temperature)
    oracle_dir = PROJECT_ROOT / ".game_data" / "oracle_states"
    states = sorted(oracle_dir.glob("opp_*_diff7.state"))
    results = []
    with SnesOracle(render_video=False) as o:
        for st_path in states:
            o.load_state(st_path)
            opp_id = o.u8(0x7E0ED1)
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
            won = o.u8(0x7E0CD0) >= 2
            results.append({
                "opp_id": opp_id,
                "name": CHAR_NAMES[opp_id],
                "won": won,
                "p1_rounds": o.u8(0x7E0CD0),
                "p2_rounds": o.u8(0x7E0ED0),
                "p1_hp": o.u8(0x7E0C2B),
                "p2_hp": o.u8(0x7E0E2B),
            })
            print(f"  [ROM State] vs {CHAR_NAMES[opp_id]:<8}: {'WIN ' if won else 'LOSS'} ({o.u8(0x7E0CD0)}-{o.u8(0x7E0ED0)})")
    wr = sum(1 for r in results if r["won"]) / max(len(results), 1)
    print(f"ROM oracle-state transfer WR: {wr:.1%} ({sum(r['won'] for r in results)}/{len(results)})")
    return {"win_rate": wr, "matches": results}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--mode", choices=["states", "arcade", "certify"], default="arcade")
    p.add_argument("--delay", type=int, default=0)
    p.add_argument("--jitter", type=int, default=0)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--temp", type=float, default=0.5)
    p.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "verified"))
    args = p.parse_args()

    det = not args.stochastic
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "states":
        res = eval_states(args.ckpt, deterministic=det, temperature=args.temp)
        (out_dir / "rom_states_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    if args.mode == "arcade" and args.seeds == 1:
        runner = load_policy_runner(args.ckpt, device="cpu", deterministic=det, temperature=args.temp)
        t0 = time.perf_counter()
        with SnesOracle(render_video=True) as o:
            res = run_arcade_1cc_policy(
                o,
                runner,
                extra_select_delay=args.delay,
                round_start_jitter=args.jitter,
                max_frames=95000,
                stride=2,
                wait_credits=True,
                ending_screenshot_path=out_dir / "ryu_ending.png",
            )
            res["elapsed_sec"] = round(time.perf_counter() - t0, 2)
            # Save credits/final screenshot + raw replay + .bk2
            Image.fromarray(o.render_rgb()).save(out_dir / "final_frame.png")
            replay_json = o.recorder.save_json(
                out_dir / "run.replay.json",
                rom_sha256=o.runner.rom_sha256,
                metadata={
                    "game": "Street Fighter II (USA).sfc",
                    "character": "RYU",
                    "difficulty": 7,
                    "ckpt": args.ckpt,
                    "delay": args.delay,
                    "jitter": args.jitter,
                    "result": res,
                },
            )
            o.recorder.export_bk2(out_dir / "run.bk2", DEFAULT_ROM_PATH, DEFAULT_CORE_PATH, author="sf2-autoresearch")
        print("Arcade 1CC Run:", json.dumps(res, indent=2))
        if res["victory"]:
            v = verify_bot_free_replay(replay_json, res["ram_hash"], res["frames"])
            print("Bot-free Cold-Boot Replay Proof:", json.dumps(v, indent=2))
            res["bot_free_verify"] = v
        (out_dir / "arcade_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    # Multi-seed held-out perturbation suite (`--mode certify` or `--seeds N`)
    # 100 distinct (delay, jitter) pairs spanning all 4 opponent orders and unseen jitter up to 28f
    jobs = [(args.ckpt, 10 + ((i * 11) % 230), (i * 5) % 29, det, args.temp) for i in range(args.seeds)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        runs = list(ex.map(_run_one_arcade_seed, jobs))
    wins = sum(1 for r in runs if r["victory"])
    avg_matches = float(np.mean([r["matches_won"] for r in runs]))
    summary = {
        "ckpt": args.ckpt,
        "seeds": args.seeds,
        "1cc_wins": wins,
        "1cc_win_rate": round(wins / max(len(runs), 1), 4),
        "avg_matches_won": round(avg_matches, 2),
        "max_matches_won": max(r["matches_won"] for r in runs),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "runs": runs,
    }
    print(
        f"[Certify] {wins}/{args.seeds} 1CC clears ({summary['1cc_win_rate']:.1%}), "
        f"avg_matches={avg_matches:.2f}/11, max={summary['max_matches_won']}/11 in {summary['elapsed_sec']}s"
    )
    (out_dir / "certify_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
