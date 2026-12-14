"""Targeted deterministic-gated polish for Vega (11), M. Bison (08), and Balrog (10) specialists."""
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

# (opp_id, resume_ckpt, max_steps, lr, ent_coef)
POLISH_PLAN = [
    (11, PROJECT_ROOT / "runs" / "spec_11_vega" / "best.pt",   900_000, 9.0e-5, 0.0020),
    (8,  PROJECT_ROOT / "runs" / "spec_08_mbison" / "best.pt", 900_000, 9.0e-5, 0.0020),
    (10, PROJECT_ROOT / "runs" / "spec_10_balrog" / "best.pt", 450_000, 7.0e-5, 0.0015),
]


def main() -> None:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    for oid, resume_p, max_steps, lr, ent in POLISH_PLAN:
        cname = CHAR_NAMES[oid].lower().replace(".", "").replace("-", "")
        base_dir = PROJECT_ROOT / "runs" / f"spec_{oid:02d}_{cname}"
        polish_dir = base_dir / "polish"
        print(f"\n========== Polishing opp={oid:02d} ({CHAR_NAMES[oid]}) with 28-seed DET gate ==========", flush=True)
        cmd = [
            PY, TRAINER,
            "--resume", str(resume_p),
            "--only-opp", str(oid),
            "--out-dir", str(polish_dir),
            "--workers", "14",
            "--rollout-steps", "256",
            "--total-steps", str(max_steps),
            "--bc-steps", "0",
            "--critic-warmup", "0",
            "--hidden", "192",
            "--lr", str(lr),
            "--ent-coef", str(ent),
            "--log-every", "15",
            "--det-eval",
            "--stop-wr", "1.0",
            "--seed", str(5000 + oid * 31),
        ]
        subprocess.run(cmd, check=True, env=env)
        p_best = polish_dir / "best.pt"
        if p_best.exists():
            ck = torch.load(p_best, map_location="cpu", weights_only=False)
            det_wr = float(ck.get("det_wr", -1.0))
            print(f"  [Promote] opp={oid:02d} ({CHAR_NAMES[oid]}) polish DET WR = {det_wr:.1%} -> promoting to {base_dir / 'best.pt'}", flush=True)
            shutil.copy2(p_best, base_dir / "best.pt")
        bundle_routed_checkpoint(PROJECT_ROOT / "runs" / "sf2_routed_sota" / "best.pt")

    print(f"\nBoss polish complete in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
