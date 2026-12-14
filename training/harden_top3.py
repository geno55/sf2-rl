"""30-state 112/112 hardening for Dhalsim (07), Zangief (06), and M. Bison (08)."""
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

PLAN = [
    # Dhalsim: fresh restart from generalist+best with slightly richer exploration to break 110/112 -> 112/112!
    (7, PROJECT_ROOT / "runs" / "spec_07_dhalsim" / "multistate" / "best.pt", 750_000, 1.0e-4, 0.0022, 0.999),
    # Zangief: first-ever 30-state hardening (was only trained on 11 states!)
    (6, PROJECT_ROOT / "runs" / "spec_06_zangief" / "best.pt",                500_000, 7.5e-5, 0.0014, 0.999),
    # M. Bison: push 111/112 -> 112/112!
    (8, PROJECT_ROOT / "runs" / "spec_08_mbison" / "best.pt",                 550_000, 7.0e-5, 0.0014, 0.999),
]


def main() -> None:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    for oid, resume_p, max_steps, lr, ent, stop_wr in PLAN:
        cname = CHAR_NAMES[oid].lower().replace(".", "").replace("-", "")
        base_dir = PROJECT_ROOT / "runs" / f"spec_{oid:02d}_{cname}"
        out_dir = base_dir / "s30_v2"
        print(
            f"\n========== 30-State 112/112 Hardening opp={oid:02d} ({CHAR_NAMES[oid]}) ==========",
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
            "--stop-wr", str(stop_wr),
            "--min-ema", "0.96",
            "--seed", str(9800 + oid * 71),
        ]
        subprocess.run(cmd, check=True, env=env)
        p_best = out_dir / "best.pt"
        if p_best.exists():
            ck = torch.load(p_best, map_location="cpu", weights_only=False)
            det_wr = float(ck.get("det_wr", -1.0))
            old_p = base_dir / "best.pt"
            old_det = -1.0
            if old_p.exists():
                old_det = float(torch.load(old_p, map_location="cpu", weights_only=False).get("det_wr", -1.0))
            print(
                f"  [Check] opp={oid:02d} ({CHAR_NAMES[oid]}) new DET={det_wr:.1%} vs old DET={old_det:.1%}",
                flush=True,
            )
            if det_wr >= old_det:
                shutil.copy2(p_best, old_p)
                print(f"  [Promote] Promoted {p_best} -> {old_p}", flush=True)
        bundle_routed_checkpoint(PROJECT_ROOT / "runs" / "sf2_routed_sota" / "best.pt")

    print(f"\nDhalsim/Zangief/Bison 30-state hardening complete in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
