"""Multi-state PRNG hardening for specialists that dropped matches in 100-seed cold-boot eval.

Uses `.game_data/oracle_states` + `.game_data/train_states` (10-11 completely disjoint cold-boot
PRNG states per opponent; delays 300..453, strictly disjoint from locked test delays 10..239)
and a 40-44 seed multi-state deterministic gate (`--det-eval --stop-wr 1.0`).
"""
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

# Ordered by loss count in 100-seed cold-boot eval:
# BALROG(5), E.HONDA(5), KEN(3), ZANGIEF(2), M.BISON(2), SAGAT(1), DHALSIM(1), GUILE(1)
HARDEN_PLAN = [
    (10, PROJECT_ROOT / "runs" / "spec_10_balrog" / "best.pt",  600_000, 8.0e-5, 0.0018),
    (1,  PROJECT_ROOT / "runs" / "spec_01_ehonda" / "best.pt",  600_000, 8.0e-5, 0.0018),
    (4,  PROJECT_ROOT / "runs" / "spec_04_ken" / "best.pt",     550_000, 8.0e-5, 0.0018),
    (6,  GEN_CKPT,                                              500_000, 9.0e-5, 0.0020),
    (8,  PROJECT_ROOT / "runs" / "spec_08_mbison" / "best.pt",  750_000, 8.0e-5, 0.0018),
    (9,  PROJECT_ROOT / "runs" / "spec_09_sagat" / "best.pt",   350_000, 7.0e-5, 0.0015),
    (7,  PROJECT_ROOT / "runs" / "spec_07_dhalsim" / "best.pt", 350_000, 7.0e-5, 0.0015),
    (3,  PROJECT_ROOT / "runs" / "spec_03_guile" / "best.pt",   350_000, 7.0e-5, 0.0015),
]


def main() -> None:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    for oid, resume_p, max_steps, lr, ent in HARDEN_PLAN:
        cname = CHAR_NAMES[oid].lower().replace(".", "").replace("-", "")
        base_dir = PROJECT_ROOT / "runs" / f"spec_{oid:02d}_{cname}"
        base_dir.mkdir(parents=True, exist_ok=True)
        ms_dir = base_dir / "multistate"
        print(
            f"\n========== Multi-State Hardening opp={oid:02d} ({CHAR_NAMES[oid]}) max_steps={max_steps:,} ==========",
            flush=True,
        )
        cmd = [
            PY, TRAINER,
            "--resume", str(resume_p),
            "--only-opp", str(oid),
            "--extra-states-dir", EXTRA_STATES,
            "--out-dir", str(ms_dir),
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
            "--seed", str(7000 + oid * 43),
        ]
        subprocess.run(cmd, check=True, env=env)
        p_best = ms_dir / "best.pt"
        if p_best.exists():
            ck = torch.load(p_best, map_location="cpu", weights_only=False)
            det_wr = float(ck.get("det_wr", -1.0))
            print(
                f"  [Promote] opp={oid:02d} ({CHAR_NAMES[oid]}) multi-state DET WR = {det_wr:.1%} -> {base_dir / 'best.pt'}",
                flush=True,
            )
            shutil.copy2(p_best, base_dir / "best.pt")
        bundle_routed_checkpoint(PROJECT_ROOT / "runs" / "sf2_routed_sota" / "best.pt")

    print(f"\nMulti-state hardening complete in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
