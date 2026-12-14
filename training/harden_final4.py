"""Final 30-state PRNG hardening for the last 4 matchups with >=2 losses: Guile, Dhalsim, M. Bison, Ken."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from training.sf2_env import CHAR_NAMES
from training.train_all_specialists import bundle_routed_checkpoint

PY = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
TRAINER = str(PROJECT_ROOT / "training" / "rom_ppo_fast.py")
EXTRA_STATES = str(PROJECT_ROOT / ".game_data" / "train_states")

# ONLY touch the 4 opponents with >=2 losses in the 89/100 run:
# Balrog(0), Zangief(0), Sagat(0), Vega(0), Blanka(0), Chun-Li(0), E.Honda(1) stay locked!
FINAL4_PLAN = [
    (3, PROJECT_ROOT / "runs" / "spec_03_guile" / "best.pt",   750_000, 7.0e-5, 0.0014),
    (7, PROJECT_ROOT / "runs" / "spec_07_dhalsim" / "best.pt", 750_000, 7.0e-5, 0.0014),
    (8, PROJECT_ROOT / "runs" / "spec_08_mbison" / "best.pt",  900_000, 7.0e-5, 0.0014),
    (4, PROJECT_ROOT / "runs" / "spec_04_ken" / "best.pt",     650_000, 7.0e-5, 0.0014),
]


def main() -> None:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    for oid, resume_p, max_steps, lr, ent in FINAL4_PLAN:
        cname = CHAR_NAMES[oid].lower().replace(".", "").replace("-", "")
        base_dir = PROJECT_ROOT / "runs" / f"spec_{oid:02d}_{cname}"
        f4_dir = base_dir / "final4"
        print(
            f"\n========== Final-4 30-State Hardening opp={oid:02d} ({CHAR_NAMES[oid]}) ==========",
            flush=True,
        )
        cmd = [
            PY, TRAINER,
            "--resume", str(resume_p),
            "--only-opp", str(oid),
            "--extra-states-dir", EXTRA_STATES,
            "--out-dir", str(f4_dir),
            "--workers", "14",
            "--rollout-steps", "256",
            "--total-steps", str(max_steps),
            "--bc-steps", "0",
            "--critic-warmup", "0",
            "--hidden", "192",
            "--lr", str(lr),
            "--ent-coef", str(ent),
            "--log-every", "20",
            "--det-eval",
            "--stop-wr", "0.991",
            "--min-ema", "0.94",
            "--seed", str(9000 + oid * 53),
        ]
        subprocess.run(cmd, check=True, env=env)
        p_best = f4_dir / "best.pt"
        if p_best.exists():
            ck = torch.load(p_best, map_location="cpu", weights_only=False)
            det_wr = float(ck.get("det_wr", -1.0))
            print(
                f"  [Promote] opp={oid:02d} ({CHAR_NAMES[oid]}) 112-seed DET WR = {det_wr:.1%} -> {base_dir / 'best.pt'}",
                flush=True,
            )
            shutil.copy2(p_best, base_dir / "best.pt")
        bundle_routed_checkpoint(PROJECT_ROOT / "runs" / "sf2_routed_sota" / "best.pt")

    print(f"\nFinal-4 hardening complete in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
