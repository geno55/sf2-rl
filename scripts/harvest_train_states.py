"""Harvest diverse training-only cold-boot Difficulty-7 Round-1 states (disjoint delays 300..450).

Never touches the locked 100-seed certification delays (10..239). Gives multi-state PRNG diversity
so specialists generalize across all 65,536 SNES PRNG phases instead of 1 state.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from reference.rom_env import run_arcade_1cc_policy
from reference.snes_oracle import SnesOracle
from training.policy import load_policy_runner

TRAIN_DELAYS = [500 + i * 17 for i in range(20)]
STATE_OFFSET = 10
CKPT = str(PROJECT_ROOT / "runs" / "sf2_routed_sota" / "best.pt")
OUT_DIR = PROJECT_ROOT / ".game_data" / "train_states"


def _harvest_one(idx_delay: tuple[int, int]) -> tuple[int, int, int]:
    idx, delay = idx_delay
    sub = OUT_DIR / f"run_{idx:02d}"
    sub.mkdir(parents=True, exist_ok=True)
    runner = load_policy_runner(CKPT, device="cpu", deterministic=True)
    with SnesOracle(render_video=False) as o:
        res = run_arcade_1cc_policy(
            o,
            runner,
            extra_select_delay=delay,
            round_start_jitter=(idx * 3) % 17,
            max_frames=90000,
            stride=2,
            save_states_dir=sub,
        )
    # Move harvested files to flat naming: opp_{oid:02d}_s{idx:02d}.state
    saved = 0
    for p in sub.glob("opp_*_diff7.state"):
        oid = int(p.stem.split("_")[1])
        dst = OUT_DIR / f"opp_{oid:02d}_s{idx + STATE_OFFSET:02d}.state"
        dst.write_bytes(p.read_bytes())
        p.unlink()
        saved += 1
    try:
        sub.rmdir()
    except OSError:
        pass
    return idx, res["matches_won"], saved


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=14) as ex:
        res = list(ex.map(_harvest_one, list(enumerate(TRAIN_DELAYS))))
    print(f"Harvested training states in {time.perf_counter()-t0:.1f}s:")
    for idx, won, saved in res:
        print(f"  run={idx:02d} delay={TRAIN_DELAYS[idx]} matches_won={won}/11 states_saved={saved}")
    for oid in range(1, 12):
        cnt = len(list(OUT_DIR.glob(f"opp_{oid:02d}_s*.state")))
        print(f"  opp={oid:02d}: {cnt} distinct cold-boot PRNG states")


if __name__ == "__main__":
    main()
