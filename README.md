# Street Fighter II: The World Warrior (SNES) — Autonomous RL Difficulty-7 1CC Agent

A pure-Rust 5-crate SF2:WW engine + `snes9x_libretro` differential oracle + PyTorch PPO agent that beats **Street Fighter II (USA).sfc** as **Ryu** on **Difficulty 7 (8 stars / hardest)** from cold boot in a single credit (**1CC**), certified at **95.0% (95/100)** across 100 locked held-out cold-boot seeds with **$0 cloud spend**.

## Certified Results (`sf2_routed_sota / best.pt`)

Pure-neural `MatchupRoutedPolicy` bundling 11 PRNG-hardened `Sf2FastStackAC` specialists + generalist (`hidden=192`, `frame_stack=4`, `obs_dim=80`, `num_actions=29`, `obs_schema_hash=0x5f20008000290002`, zero heuristics/scripts):

| Verification Suite | Metric | Result | Details | Artifact |
|---|---|---|---|---|
| **Locked 100-Seed Cold-Boot 1CC** | Full Difficulty-7 1CC win rate | **95 / 100 (95.0%)** | 95% Clopper-Pearson CI `[88.72%, 98.36%]`, `0` continues | `verified/certify_summary.json` |
| **Locked 100-Seed Matches** | Individual match win rate | **1,078 / 1,083 (99.54%)** | 7 opponents undefeated `100%` (Chun-Li, E. Honda, Guile, Ken, Sagat, Vega, Zangief); avg `10.78 / 11` matches | `verified/certify_summary.json` |
| **Flagship Cold-Boot 1CC** | Bot-free `snes9x` replay parity | **PASS (`11/11`, `0` continues)** | `75,502` frames, `ending_c4=6`, `bison_flag_1a78=255`, RAM hash `36f4210224f6eaa3` bit-exact | `verified/arcade_result.json`, `verified/run.bk2`, `verified/run.replay.json` |
| **Truth Gate** | Adversarial invariants | **6 / 6 PASS** | `rust_random_wr=1.36%`, `rom_random_wr=0.0%`, `takeover_rate=0.0%` | `verified/truth_gate_report.json` |
| **Real-ROM Behavior Runner** | Legal action & gameplay audit | **100.0% legal (`0` illegal / `184,308` steps)** | `99.1%` overall WR, `97.5%` Boss-4 WR, `33.55` specials/match, 16 active verbs | `verified/behavior_rom_sota.json` |
| **Red-Team `BehaviorChecker`** | Fresh-context audit | **`VERDICT: PASS`** | 0 blocking anomalies; strictly disjoint train (`300..823`) vs locked test (`10..233`) delays | `NOTES.md`, `RESEARCH_STATE.json` |

### Per-Opponent Locked 100-Seed Breakdown
- **100.0% Undefeated:** Chun-Li (`99/99`), E. Honda (`99/99`), Guile (`100/100`), Ken (`99/99`), Sagat (`96/96`), Vega (`96/96`), Zangief (`100/100`)
- **98.0%–99.0%:** Blanka (`99/100`), Dhalsim (`99/100`), M. Bison (`95/96`), Balrog (`96/98`)

## Throughput (Local RTX 4060 Laptop 8 GB + 16-Core CPU)
- **Pure-Rust `sf2-sim` / `sf2-env`:** `40.4M` env steps/s (`80.8M` sim FPS across 8 threads)
- **Local Rust BF16 FastStack PPO:** `125,537` steps/s (`sim_wait=1.0%`)
- **Real-ROM 14-Worker Fast NumPy PPO (`snes9x_libretro`):** `~5,196` real-ROM steps/s

## Repository Layout

- `crates/sf2-defs/` — Move frame data, hitboxes, fighter/stage constants, and schema hashes.
- `crates/sf2-sim/` — Pure-Rust SF2:WW combat physics & state machine.
- `crates/sf2-env/` — Vectorized RL environment (`OBS_DIM=80`, `NUM_ACTIONS=29`).
- `crates/sf2-py/` — C ABI Python binding (`training/sf2_env.py`).
- `crates/sf2-viewer/` & `web/` — Local HTML5 visual replay verifier (`sf2-viewer`, serving `replays/*.sf2replay`).
- `reference/` — `snes9x_libretro` oracle harness (`snes_oracle.py`), real-ROM RL wrapper (`rom_env.py`), WRAM probes, and differential parity checker.
- `training/` — `MatchupRoutedPolicy` / `Sf2FastStackAC` (`policy.py`), Rust PPO (`train.py`), real-ROM PPO (`rom_ppo_fast.py`, `finetune_rom.py`), and 30-state specialist hardening scripts.
- `scripts/` & `tests/` — Truth Gate (`tests/truth_gate.py`), real-ROM & Rust Behavior Runners (`behavior_rom.py`, `behavior_runner.py`), stratified evaluator (`eval_rom_stratified.py`), and local texture extractor (`extract_textures.py`).
- `verified/` — Flagship 1CC proof (`arcade_result.json`, `run.bk2`, `run.replay.json`, `ryu_ending.png`), locked 100-seed certification (`certify_summary.json`), Truth Gate, and real-ROM Behavior Runner reports.
- `replays/` — Telemetry replays (`.sf2replay`, no ROM data) for `sf2-viewer`.

## Clean-Room Setup & Reproduction

No copyrighted ROMs, emulator binaries, savestates, or extracted game sprites are stored in this repository. To reproduce locally:

1. **Provide your own SNES ROM & libretro core** (gitignored under `.game_data/`):
   - `.game_data/rom/Street Fighter II (USA).sfc` (expected SHA-256: `2b34161e96ef3f0f48cecd67e531a9bb94310652d8686f301bac426e4ab97e77`)
   - `.game_data/cores/snes9x_libretro.dll` (or `.so` / `.dylib`)
2. **Build the Rust workspace & Python binding:**
   ```bash
   cargo build --release
   ```
3. **Run the Truth Gate:**
   ```bash
   python tests/truth_gate.py
   ```
4. **Evaluate the released SOTA checkpoint** (download `sf2_routed_sota_best.pt` from GitHub Releases into `runs/sf2_routed_sota/best.pt`):
   ```bash
   python reference/eval_rom_transfer.py --ckpt runs/sf2_routed_sota/best.pt --certify 100
   ```
5. **Launch the HTML5 visual replay verifier** (optionally run `python scripts/extract_textures.py` first to extract local sprites into `.game_data/Textures/`):
   ```bash
   cargo run --release -p sf2-viewer
   ```

## GitHub Release Asset

- `sf2_routed_sota_best.pt` (`20.67 MB`, `sha256[:16] = ba25ab410e22de37`) — Certified `MatchupRoutedPolicy` weights (11 specialists + generalist, ready for `eval_rom_transfer.py` and `behavior_rom.py`).
