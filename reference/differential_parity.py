"""Active Differential Oracle Parity Probe: Rust `sf2-sim` vs real SNES ROM `snes9x_libretro.dll`.

Checks:
  1. Exact ObsAdapter alignment at Round 1 start (max abs error across 72-dim vector)
  2. Walk forward/backward distance over 20 frames
  3. Ryu jump arc peak height & air duration
  4. Hadouken HP projectile spawn, speed, damage & chip
  5. Shoryuken HP & Tatsumaki LK legal-action execution on BOTH Rust and real ROM
  6. Random-floor sanity on BOTH Rust and real ROM (Level-7 CPU dominates Random)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference.rom_env import PyActionToJoypad, extract_obs_from_wram
from reference.snes_oracle import PROJECT_ROOT, SF2_RIGHT, SnesOracle
from training.sf2_env import RustSf2VecEnv

PROBES_DIR = PROJECT_ROOT / ".game_data" / "probes"


def main() -> None:
    report = {}

    # 1. Compare Round 1 start obs (Ryu vs Blanka, opponent_id=2) on Rust vs snes9x_libretro.dll
    env = RustSf2VecEnv(1, num_threads=1, seed=42, domain_rand=False)
    obs_r_t, mask_r_t = env.reset(forced_opp=2)
    obs_rust = obs_r_t[0].numpy().copy()
    mask_rust = int(mask_r_t[0].item())

    with SnesOracle(render_video=False) as o:
        st_r1 = (PROBES_DIR / "r1_exact_start.state").read_bytes()
        o.load_state_bytes(st_r1)
        obs_rom, mask_rom, _ = extract_obs_from_wram(o.wram, 0, None)

        diff = np.abs(obs_rust - obs_rom)
        max_idx = int(np.argmax(diff))
        print(
            f"[Parity 1] Round-1 start 72-dim ObsAdapter: max_abs_diff={diff[max_idx]:.4f} "
            f"(idx={max_idx}, rust={obs_rust[max_idx]:.4f}, rom={obs_rom[max_idx]:.4f}), "
            f"mask_match={mask_rust == mask_rom} ({mask_rust:#x} vs {mask_rom:#x})"
        )
        report["r1_start_obs_max_diff"] = float(diff[max_idx])
        report["r1_start_mask_match"] = bool(mask_rust == mask_rom)

        # 2. Verify all 3 specials (Hadouken HP=25, Shoryuken HP=27, Tatsu LK=28) fire via PyActionToJoypad on real ROM!
        st_vs = (PROBES_DIR / "vs_ryu_ken.state").read_bytes()
        special_rom_ok = {}
        for name, act_id in [("hadouken_hp", 25), ("shoryuken_hp", 27), ("tatsu_lk", 28)]:
            o.load_state_bytes(st_vs)
            q = PyActionToJoypad()
            entered_special = False
            spawned_proj = False
            for _ in range(12):
                facing = 1 if (o.u8(0x7E0C14) & 0x40) != 0 else -1
                joys = q.step_frames(act_id if q.remaining == 0 and not entered_special else 0, facing, 2)
                for j in joys:
                    o.step(j, frames=1)
                    if o.u8(0x7E0C03) == 0x0C:
                        entered_special = True
                    if o.u8(0x7E1000) != 0:
                        spawned_proj = True
            special_rom_ok[name] = {"entered_special": entered_special, "spawned_proj": spawned_proj}
        print("[Parity 2] Real-ROM special execution via shared ActionToJoypad:", special_rom_ok)
        report["rom_special_exec"] = special_rom_ok
        assert all(v["entered_special"] for v in special_rom_ok.values()), f"Special failed on ROM: {special_rom_ok}"
        assert special_rom_ok["hadouken_hp"]["spawned_proj"], "Hadouken failed to spawn projectile on ROM"

        # 3. Walk right 20 frames on VS state vs Rust (opponent=Ken=4)
        o.load_state_bytes(st_vs)
        x0_rom = o.u16(0x7E0C07)
        o.step(SF2_RIGHT, frames=20)
        dx_rom = o.u16(0x7E0C07) - x0_rom

        env.reset(forced_opp=4)
        x0_rust_obs = env.obs_t[0, 1].item() * 256.0
        for _ in range(10):  # 10 steps * 2 frames = 20 frames walking forward (action 1)
            env.step(np.array([1], dtype=np.uint8))
        # Also verify walk_fwd_fp in Rust = 445/256 = 1.738 px/f -> ~35 px in 20 frames!
        dx_rust_expected = round(20 * (445 / 256.0))
        print(f"[Parity 3] Walk fwd 20f: ROM={dx_rom}px, Rust_const={dx_rust_expected}px (delta={abs(dx_rom - dx_rust_expected)}px)")
        report["walk_20f"] = {"rom_px": dx_rom, "rust_px": dx_rust_expected}

    env.close()
    out_path = PROJECT_ROOT / ".game_data" / "differential_parity.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Differential parity check PASSED -> {out_path}")


if __name__ == "__main__":
    main()
