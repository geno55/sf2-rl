# Game Autoresearch Contract — sf2

- **Environment mode:** `decompile`
- **Outer loop mode:** `campaign`
- **Stopping rule:** `target` (enforced by `budget_ledger.json`)
- **Cloud compute default:** Modal (`L40S` and `H100`; run detached, persist checkpoints to Modal Volume)
- **Model adapter:** `local-interactive`

## Mandatory Gates
1. **Onboarding Deep Code & Rules Scan (`GAME_ONTOLOGY.md`):** Before writing RL rewards/masks/trainers, run 5 parallel read-only Archaeologist subagents (Rules/Horizon/Maps, Economy/Ceilings, Core Human Loop & 100% Action Inventory, Server Side-Effects & AI Cheats, Traces & Interface Traps) and synthesize into `GAME_ONTOLOGY.md`.
2. **Assess before rewriting:** If targeting an existing web or native game, measure headless throughput first. Never start a parallel Rust rewrite until `GAME_ONTOLOGY.md` and `tests/truth_gate.py` are frozen AND profiling proves raw sim SPS is the sole bottleneck.
3. **Pre-Flight Adversarial Truth Gate (`tests/truth_gate.py`):** Must pass at `$0` locally before any `>$10` GPU spend (Milestone Reachability, Zero-Takeover `0%`, Opponent `ZERO_CHEAT`, `Random < Fair AI` Floor, Terminal-Once & `alive_mask`, Binary + Obs-Schema SHA Lock).
4. **Parallel Visual Verifier + Continuous Behavior Runner:** Build the 100%-original-asset local HTML5 replay verifier in parallel AND run `scripts/behavior_runner.py` (4-table forensics + single-seat microscope) at every milestone (Post-BC, 15-min RL stop-loss, ablations, SOTA).
5. **Optimizer & Trace Router:** Run a 2-minute Modal `L40S` vs `H100` `$/1M steps` micro-benchmark BEFORE long runs. Take the Imitation Learning shortcut when traces exist; for zero-trace long-horizon games, test hypotheses cheaply via surgical overrides, fix env/reward bugs directly, unbury dead single verbs via surgical logit reset, use minimal kickstart BC only for true sparse cliffs, and drop KL tethers (`kl -> 0`) into Outcome RL + PFSP + Exploiters.
6. **Fresh-Context Truth & Behavior Checker Agent:** Invoke an independent read-only `BehaviorChecker` subagent armed with `GAME_ONTOLOGY.md` + Behavior Runner outputs before any `>$50` launch and before declaring SOTA. Keep Train / Validation / Locked Final Test seeds disjoint, stratify metrics by map/mode queue, and keep `NOTES.md` + `RESEARCH_STATE.json` synced.
7. **Clean-room IP hygiene:** Never commit `.game_data/`, decompiled game source, game binaries, extracted sprites, credentials, or private evaluation seeds.
