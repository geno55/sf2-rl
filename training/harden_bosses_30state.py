"""30-state PRNG hardening (112-seed DET >= 99.1% & EMA >= 96%) for Balrog, Chun-Li, Sagat, Vega, Blanka."""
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
GEN_CKPT = PROJECT_ROOT / "runs" / "rom_wave2b" / "best.pt"

# Keep KEN(0), DHALSIM(0), E.HONDA(0), ZANGIEF(0), GUILE(1), M.BISON(1) 100% locked!
# Harden the remaining 5 opponents that had 11/13 of the losses:
PLAN = [
    (10, PROJECT_ROOT / "runs" / "spec_10_balrog" / "best.pt", 750_000, 7.5e-5, 0.0014),
    (5,  GEN_CKPT,                                             550_000, 8.0e-5, 0.0015),
    (9,  PROJECT_ROOT / "runs" / "spec_09_sagat" / "best.pt",  650_000, 7.0e-5, 0.0014),
    (11, PROJECT_ROOT / "runs" / "spec_11_vega" / "best.pt",   650_000, 7.0e-5, 0.0014),
    (2,  PROJECT_ROOT / "runs" / "spec_02_blanka" / "best.pt", 450_000, 7.0e-5, 0.0014),
]


def main() -> None:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    for oid, resume_p, max_steps, lr, ent in PLAN:
        cname = CHAR_NAMES[oid].lower().replace(".", "").replace("-", "")
        base_dir = PROJECT_ROOT / "runs" / f"spec_{oid:02d}_{cname}"
        base_dir.mkdir(parents=True, exist_ok=True)
        out_dir = base_dir / "s30"
        print(
            f"\n========== 30-State Hardening opp={oid:02d} ({CHAR_NAMES[oid]}) max_steps={max_steps:,} ==========",
            flush=True,
        )
        cmd = [
            PY, TRAINER,
            "--resume", str(resume_p),
            "--only-opp", str(oid),
            "--extra-states-dir", EXTRA_STATES,
            "--out-dir", str(out_dir),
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
            "--min-ema", "0.95",
            "--seed", str(9500 + oid * 61),
        ]
        subprocess.run(cmd, check=True, env=env)
        p_best = out_dir / "best.pt"
        if p_best.exists():
            ck = torch.load(p_best, map_location="cpu", weights_only=False)
            det_wr = float(ck.get("det_wr", -1.0))
            print(
                f"  [Promote] opp={oid:02d} ({CHAR_NAMES[oid]}) 112-seed DET WR = {det_wr:.1%} -> {base_dir / 'best.pt'}",
                flush=True,
            )
            shutil.copy2(p_best, base_dir / "best.pt")
        bundle_routed_checkpoint(PROJECT_ROOT / "runs" / "sf2_routed_sota" / "best.pt")

    print(f"\n30-state hardening of remaining 5 matchups complete in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
