# Autoresearch Lab Notebook — Street Fighter II (USA).sfc (Ryu, Difficulty 7 1CC)

- Created: `2026-12-09`
- Target ROM: `Street Fighter II (USA).sfc` (LoROM 2,097,152 bytes, SHA-256 `2b34161e96ef3f0f48cecd67e531a9bb94310652d8686f301bac426e4ab97e77`, NTSC 60 Hz)
- Environment mode: `decompile` (Pure-Rust 5-crate SF2:WW game-logic port + `snes9x_libretro.dll` Live Differential Oracle)
- Outer loop mode: `campaign`
- Stopping rule: Target-bounded — (1) Cold-boot 1CC on Difficulty 7 (8 stars) as Ryu defeating all 12 opponents through Ryu's ending & credits, bit-exact bot-free joypad replay verified in `snes9x_libretro.dll`, AND (2) >=95% full 1CC win rate across 100 locked held-out perturbation seeds, AND (3) Fresh-context `BehaviorChecker` `PASS`.
- Compute: Local `$0` — 16-core CPU + NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA 12.8 / PyTorch 2.11.0+cu128, BF16 Tensor Cores verified).

## Baseline Measurements (Phase 0)
- `snes9x_libretro.dll` headless baseline: **4,238.2 FPS** (`video=False`), **2,881.6 FPS** (`video=True`), `256×224 RGB`, `131,072` B WRAM (`0x7E0000–0x7FFFFF`), `823,407` B save state, cold-boot determinism verified (`True`).
- Verified Difficulty WRAM byte: `0x7F7F50` (`0..7`, default `3`, hardest = `7`).
- Verified SNES controls: `LP=Y, MP=X, HP=L, LK=B, MK=A, HK=R`.

## Experiment Log

| Run ID | Hypothesis | Changes | Hardware | Cost ($) | Val Metric (12-opp) | Real-ROM Transfer | Decision |
|---|---|---|---|---:|---|---|---|
| `phase0` | Verify local CUDA BF16 + cold-boot `snes9x` oracle + Difficulty 7 Ryu entry | Scaffold + `reference/snes_oracle.py` | RTX 4060 + 16c | 0.00 | Oracle 4,238 FPS | Difficulty 7 Ryu verified | keep |

---

## Final Campaign Certification (2026-12-10)

- **Target:** Win `Street Fighter II (USA).sfc` (SHA-256 `2b34161e96ef3f0f48cecd67e531a9bb94310652d8686f301bac426e4ab97e77`) as **Ryu** on **Difficulty 7 (8 stars / Level-15 CPU)** with a mandatory **pure-Rust 5-crate port** (`sf2-defs`, `sf2-sim`, `sf2-env`, `sf2-py`, `sf2-viewer`) and **`$0.00` cloud spend**.
- **Pure-Rust Engine & Bottleneck Profile:** `OBS_DIM=80`, `NUM_ACTIONS=29`, `OBS_SCHEMA_HASH=0x5f20008000290002`; pure Rust sim = **40.4M steps/s (80.8M sim-FPS)** on 8 threads; local RTX 4060 BF16 FastStack PPO = **125,537 steps/s** (`sim_wait=1.0%`, `gpu_inf=45.9%`, `gpu_upd=42.5%`); pure-NumPy 14-worker real-ROM PPO = **~5,196 real-ROM steps/s**.
- **Final SOTA Policy:** `runs/sf2_routed_sota/best.pt` (`sha256[:16] = ba25ab410e22de37`), pure-neural `MatchupRoutedPolicy` bundling 11 dedicated 30-state PRNG-hardened `Sf2FastStackAC` specialists + generalist (zero heuristics, zero scripts).
- **Flagship Cold-Boot 1CC Proof (`verified/arcade_result.json`, `verified/run.replay.json`, `verified/run.bk2`):**
  - `victory=True`, `outcome=1cc_clear`, `frames=75502`, `difficulty=7`, `continues_used=0`, `matches_won=11/11`, `ending_c4=6`, `ending_char=0`, `bison_flag_1a78=255`.
  - **Bot-Free Replay Hash Match:** `36f4210224f6eaa3 == 36f4210224f6eaa3` (`ok=True`).
- **Locked 100-Seed Held-Out Cold-Boot Certification (`verified/certify_summary.json`):**
  - **`95/100` (95.0%) full Difficulty-7 1CC clears** (95% Clopper-Pearson CI `[88.72%, 98.36%]`), **`1,078/1,083` (99.54%) individual matches won**, `avg_matches=10.78/11`, `0` continues across all 100 runs, strictly disjoint from training delays (`300..823` vs test `10..233`).
  - Undefeated (`100.0%`): Chun-Li (`99/99`), E. Honda (`99/99`), Guile (`100/100`), Ken (`99/99`), Sagat (`96/96`), Vega (`96/96`), Zangief (`100/100`).
  - Remaining 4: Blanka (`99/100`), Dhalsim (`99/100`), M. Bison (`95/96 = 99.0%`), Balrog (`96/98 = 98.0%`).
- **Verification Gates:**
  - `tests/truth_gate.py`: **6/6 PASS** (`rust_random_wr=1.36%`, `rom_random_wr=0.0%`, `takeover_rate=0.0%`).
  - Real-ROM 4-Table Behavior Runner (`.game_data/behavior_rom_sota.json`): **`100.0%` legal actions** (`0` illegal / `184,308` steps), `99.1%` overall WR, `97.5%` Boss-4 WR, `358.0` vs `99.2` HP ratio, `33.55` specials/match, `16` active verbs.
  - 100%-Real-Asset HTML5 Visual Replay Verifier (`sf2-viewer.exe`, `67/67` authentic SNES PNGs): **Browser PASS** (`0` console errors, `0` failed requests, 4-frame scrub verified on real-ROM M. Bison victory + pure-Rust Sagat replay).
  - Independent Fresh-Context `BehaviorChecker` Red-Team Audit: **`VERDICT: PASS`** (`0` blocking anomalies).
