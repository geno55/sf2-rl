"""Train pure-neural matchup specialists on real SNES ROM (Diff 7) and bundle `sf2_routed_sota/best.pt`.

Each specialist initializes from the generalist (`rom_wave2b/best.pt` or existing specialist) and
trains with untethered pure-outcome PPO (`kl=0`) under 0..20f start-frame jitter until `ema_wr >= 98.5%`
or step cap, then bundles all specialist weights cleanly into one `MatchupRoutedPolicy` checkpoint.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from training.sf2_env import CHAR_NAMES, EXPECTED_OBS_SCHEMA_HASH, NUM_ACTIONS, OBS_DIM

PY = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
TRAINER = str(PROJECT_ROOT / "training" / "rom_ppo_fast.py")
GEN_CKPT = PROJECT_ROOT / "runs" / "rom_wave2b" / "best.pt"

# (opp_id, resume_ckpt, max_steps, lr, ent_coef)
SPEC_PLAN = [
    (8,  GEN_CKPT, 750_000, 1.2e-4, 0.003),  # M. Bison (Final Boss)
    (9,  GEN_CKPT, 600_000, 1.2e-4, 0.003),  # Sagat (Boss #3)
    (11, PROJECT_ROOT / "runs" / "spec_11_vega" / "last.pt", 700_000, 1.0e-4, 0.003),  # Vega (Boss #2)
    (3,  GEN_CKPT, 600_000, 1.2e-4, 0.003),  # Guile
    (7,  GEN_CKPT, 500_000, 1.2e-4, 0.003),  # Dhalsim
    (10, GEN_CKPT, 450_000, 1.0e-4, 0.002),  # Balrog (Boss #1)
    (2,  GEN_CKPT, 400_000, 1.0e-4, 0.002),  # Blanka
    (4,  GEN_CKPT, 400_000, 1.0e-4, 0.002),  # Ken
    (1,  GEN_CKPT, 300_000, 9.0e-5, 0.0015), # E. Honda
    (6,  GEN_CKPT, 300_000, 9.0e-5, 0.0015), # Zangief
    (5,  GEN_CKPT, 300_000, 9.0e-5, 0.0015), # Chun-Li
]


def bundle_routed_checkpoint(out_path: Path) -> None:
    gen_ck = torch.load(GEN_CKPT, map_location="cpu", weights_only=False)
    specialists = {}
    spec_wr = {}
    for oid, _, _, _, _ in SPEC_PLAN:
        sp_dir = PROJECT_ROOT / "runs" / f"spec_{oid:02d}_{CHAR_NAMES[oid].lower().replace('.', '').replace('-', '')}"
        best_p = sp_dir / "best.pt"
        if best_p.exists():
            ck = torch.load(best_p, map_location="cpu", weights_only=False)
            specialists[oid] = ck["model"]
            spec_wr[CHAR_NAMES[oid]] = round(float(ck.get("ema_wr", {}).get(oid, 0.0)), 4)

    payload = {
        "generalist": gen_ck["model"],
        "specialists": specialists,
        "hidden": int(gen_ck.get("hidden", 192)),
        "frame_stack": int(gen_ck.get("frame_stack", 4)),
        "obs_dim": OBS_DIM,
        "num_actions": NUM_ACTIONS,
        "obs_schema_hash": EXPECTED_OBS_SCHEMA_HASH,
        "source": "matchup_routed_sota",
        "specialist_ema_wr": spec_wr,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    print(f"\nBundled MatchupRoutedPolicy ({len(specialists)} specialists + generalist) -> {out_path}", flush=True)
    print("Specialist EMA WRs:", json.dumps(spec_wr, indent=2), flush=True)


def main() -> None:
    t_all = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    for oid, resume_p, max_steps, lr, ent in SPEC_PLAN:
        cname = CHAR_NAMES[oid].lower().replace(".", "").replace("-", "")
        out_dir = PROJECT_ROOT / "runs" / f"spec_{oid:02d}_{cname}"
        print(f"\n========== Training Specialist opp={oid:02d} ({CHAR_NAMES[oid]}) max_steps={max_steps:,} ==========", flush=True)
        cmd = [
            PY, TRAINER,
            "--resume", str(resume_p),
            "--only-opp", str(oid),
            "--out-dir", str(out_dir),
            "--workers", "14",
            "--rollout-steps", "256",
            "--total-steps", str(max_steps),
            "--bc-steps", "0",
            "--critic-warmup", "0",
            "--hidden", "192",
            "--lr", str(lr),
            "--ent-coef", str(ent),
            "--log-every", "15",
            "--stop-wr", "0.985",
            "--seed", str(3000 + oid * 17),
        ]
        subprocess.run(cmd, check=True, env=env)
        # Re-bundle after every single specialist so best.pt is always fresh & salvageable!
        bundle_routed_checkpoint(PROJECT_ROOT / "runs" / "sf2_routed_sota" / "best.pt")

    print(f"\nAll specialists complete in {(time.perf_counter()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
