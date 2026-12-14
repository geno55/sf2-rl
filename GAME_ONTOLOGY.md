# GAME_ONTOLOGY — Street Fighter II: The World Warrior (SNES, USA)

> Ground truth synthesized from 5 parallel read-only Game Archaeologist scans of `.game_data/disasm/bank_00..12.asm` (`DBR=$07` default), ROM `Street Fighter II (USA).sfc` (LoROM 2,097,152 B, SHA-256 `2b34161e96ef3f0f48cecd67e531a9bb94310652d8686f301bac426e4ab97e77`), and live `snes9x_libretro.dll` 1P/2P oracle probes.

---

## 1. Rules, Horizon, Arcade Ladder & Game FSM

### 1.1 Per-Round Horizon (`T_end`) & Match Resolution
- **Round Timer:** `0x7E1AC8` (BCD `0x99 -> 0x00`), sub-tick counter `0x7E1AC7`, Time-Over flag `0x7E1AD1` (`0xFF` on underflow, `bank_00.asm:7242-7276`, `$00:BE63-$00:BEB6`).
  - Normal match (`$1A79 == 0`): starts at `$1AC7 = 40f (0x28), $1AC8 = 0x99`; reloads `$1AC7 = 30f (0x1E)` per BCD decrement. Hitstop (`+0x56`) does **not** pause the timer.
  - **Exact Active Round Horizon:** `40 + 100 × 30 =` **`3,040 frames` (`50.67 s` @ 60 Hz NTSC)**.
  - **Bonus Stage Horizon (`$1A79 != 0`):** `40 + 40 × 40 =` **`1,640 frames` (`27.33 s`)**.
- **HP & KO Resolution (`bank_00.asm:7140-7221`, `$00:BD61-$00:BE30`):**
  - P1 HP `0x7E0C2B`, P2 HP `0x7E0E2B`, max = **`176` (`0xB0`)**. Damage underflow clamps to **`0xFF`** (`>= 0xB1` = KO sentinel; **always clamp `raw >= 0xB1 -> 0`** in observations!).
  - Single KO -> `$1ACF = 1` (P1) or `2` (P2), increments rounds won `0x7E0CD0` / `0x7E0ED0`.
  - Double-KO (`$1ACF = 0xFF, $1AD0 = 0xFF`) or Time-Over equal HP (`$1ACF = 0xFF, $1AD0 = 0x01`) increments neither round counter.
  - Time-Over unequal HP (`$1AD1 != 0`): higher remaining HP wins round.
- **Best-of-3 & 4-Round Cap (`bank_00.asm:6896-7012`):** First to `2` rounds (`$0CD0 == 2` or `$0ED0 == 2`) wins match. If 3 completed rounds (`$1AB5 == 3`) without a 2-round winner, forces `$0CD0 = 1, $0ED0 = 1` (Round 4 Sudden Death). If Round 4 draws in 1P Arcade, human loses (`INC $1AC6` -> Continue).

### 1.2 Full 1P Arcade Ladder (11 Fighters + 2 Bonus Stages)
- **Character IDs (`0x7E0CD1` P1 / `0x7E0ED1` P2, `$07:8450`):**
  `0=Ryu`, `1=E.Honda`, `2=Blanka`, `3=Guile`, `4=Ken`, `5=Chun-Li`, `6=Zangief`, `7=Dhalsim`, **`8=M.Bison (Boss 4)`**, **`9=Sagat (Boss 3)`**, **`10=Balrog (Boss 1)`**, **`11=Vega (Boss 2)`**.
- **1P Arcade Ladder (`$07:E751`, copied to `0x7E1A95..0x7E1AA4` at `$00:CC3B`):**
  - **11 fighter bouts** (no Ryu mirror in 1P Arcade): 7 other World Warriors in one of 4 exact ROM permutations followed **always** by **`Balrog(10) -> Vega(11) -> Sagat(9) -> M.Bison(8)`**, sentinel `0x1E`.
  - **2 Bonus Stages (`$1A79 = 1`, `$00:CB22`):** after 4th win (`$1A84==4`, Stage `0x0D` Car/Brick bonus) and after 8th win (`$1A84==8`, Stage `0x0C` Car Smash after Balrog). Bonus stages cannot cause loss/continue.
- **Master Game FSM (`0x7E00C4`, sub-FSM `0x7E00C5`):**
  - `$C4 = 0x00` Char Select · `0x04` Match (`$C5 = 0x0A` **Active Combat Loop**) · **`0x06` Ending & Credits** · `0x08` Continue · `0x0A` Game Over.
- **Exact Difficulty-7 1CC Ryu Victory Triggers (`bank_00.asm:4729-5050, 7193-7200`):**
  - Earliest KO-frame Bison defeat: **`0x7E1A78 != 0`** (with `0x7F7F50 == 7`, `0x7E1A73 == 0` continues, `0x7E0BF8 == 0` char switch).
  - Ending & Staff Roll active: **`0x7E00C4 == 0x06`**, **`0x7E1A86 == 0x00`** (Ryu), **`0x7E00F9 == 1`** (full Staff Roll/Credits spawned by `$00:9CFC` at `$FA >= 2`).

---

## 2. Combat Mechanics, Verified WRAM Structs & 12-Fighter Data

### 2.1 Core WRAM Offsets (P1 = `0x7E0C00`, P2 = `0x7E0E00`, stride `0x200`; Proj = `0x7E1000` / `0x7E1050`, stride `0x50`)
- `+0x03` `state`: `0x00` stand/walk, `0x02` crouch, `0x04` jump/air, `0x06` turn, `0x08` guard, `0x0A` normal/throw, `0x0C` special, `0x0E` hitstun/blockstun/KD/dizzy, `0x10/0x12` win/lose, `0x14` thrown.
- `+0x06/+0x07` `x_sub / x (u16)` (spawn P1=`208`, P2=`304`); `+0x09/+0x0A` `y_sub / y (u16)` (ground=`192`, up decreases).
- `+0x14` `facing` (`0x40` = right, `0x00` = left); `+0x17` `anim_timer`; `+0x26` `state_timer`; `+0x2B` `hp` (`0..176`, `0xFF`=KO); `+0x2C/+0x2E` `vx/vy` (8.8 fixed); `+0x30/+0x32` `ax/ay`.
- `+0x3A..0x3D` hurtbox indices (all zero = full invulnerability); `+0x3E` active hitbox idx; `+0x3F` pushbox idx.
- `+0x43` `guard_posture` (`0` none, `1` stand, `2` crouch); `+0x44` `crouching`; `+0x49` `move_id`; `+0x50` `wall_contact` (`0/1/2`).
- **`+0x52/+0x53/+0x54` True Stun/Dizzy:** `+0x52` decay timer (`-1/f`, resets `+0x53=0` at `0`), `+0x53` stun meter (dizzy at **`>= 30`**), `+0x54` dizzy frames (`60..210`f), `+0x89` `is_dizzy`.
- `+0x56` `hitstop` (`14f` on strike hit/block, `12f` on throw); `+0x58` `blocked_flag`; `+0x5D` `dmg_scale` (`4` human / `0x0F` Diff-7 CPU); `+0x60` `throw_state`; `+0x94` `wakeup_throw_inv` (`1..29f`); `+0xB1/+0xB2/+0xB3` `atk_variant / airborne / attacking`; `+0xCD0/+0xED0` `rounds_won`; `+0xCD1/+0xED1` `char_id`; `+0x11C` `proj_ptr` (`+0x11D != 0` blocks 2nd fireball); `+0x154` `cancel_window` (`6f`).
- **Camera & Stage Bounds (`bank_00.asm:8799, 8989-9025`):** Camera `$19E7` in `[32, 224]` (width `256` -> world `[32, 480]`); fighter clamped to `[cam_x + wall_margin, cam_x + 256 - wall_margin]` (Ryu `wall_margin=23` -> `X in [55, 457]`, max center separation `210 px`, pushbox min `20 px`). Cornered defender transfers non-projectile pushback onto attacker (`$00:CD95`).

### 2.2 Damage, Guts, Blocking, Hitstun & Stun Formulas
- **Damage & Guts (`$00:DB9C-$00:DCB9`, `$07:D5A2/$D592/$D7C7`):** `D = max(2, B - ((max(0, B + rng_var) * def_scale) >> 5))`. Guts reduces `D` when defender HP `< 38` (`30..37: -12.5%`, `24..29: -25%`, `18..23: -37.5%`, `12..17: -50%`, `6..11: -62.5%`, `0..5: -75%`, min `2`).
- **Blocking & Chip (`$07:905B`):** **No air-blocking.** Proximity guard activates within `129 px` of attacking opponent or active projectile. Crouch-guard blocks lows/mids/specials (beaten by jump overheads); stand-guard blocks highs/overheads/specials (beaten by `cr.LK`/`cr.MK`/`cr.HK` lows). Specials/projectiles deal **chip = `max(2, D >> 2)`** (25%, min 2).
- **Hitstop / Hitstun / Blockstun (`$07:9105`):** Hitstop = `14f`. Hitstun = Blockstun: **Light `11f / 16px`**, **Medium `16f / 26px`**, **Heavy/Special `20f / 40px`**.
- **Stun / Dizzy (`$01:945F`):** Blocked hits add `0`. Unblocked hits add Light `+6/40f`, Med `+11/55f`, Heavy `+14/80f`, Sweep `+15/50f`, Special `+15/120f` (`±3` RNG). Triggers dizzy KD at `>= 30`.

### 2.3 Ryu Complete Move & Special Data (ROM `$08:8000` / `$07:B6CE` / `$01:BFE3`)
- **Key Normals:** `st.LP/cr.LP` (4f/11f, 15 dmg, `+4`), `far st.MP/cr.MP` (5f/14f, 23 dmg, `+7`, cancel), `cr.HP` (5f/39f, 30 dmg, vertical anti-air), `cr.LK` (4f/11f, 15 dmg, low), `cr.MK` (5f/18f, 23 dmg, low, `+3`, cancel), `cr.HK` (5f/34f, 30 dmg, low sweep KD), `dj.MK` (7f, `rx=32` crossup), `dj.HK` (7f, `rx=32`, 30 dmg), `F/B+HP` Throw (`0f`, **46 dmg** unblockable KD).
- **Hadouken (`QCF+P`):** `12f` startup, `40f` recovery (`52f` total), 1-on-screen limit (`+0x11D`), speeds **LP `1.738`, MP `2.320`, HP `2.898 px/f`**, **32–33 dmg / 8 chip**, Heavy push/stun (`20f / 40px`).
- **Shoryuken (`DP+P`):** `5f` startup, **full invulnerability `22f` (LP) / `30f` (MP) / `34f` (HP)**, `ay=-0.328, ax=-0.289`: LP `(vx=2.32, vy=4.35, h=32px, 46f)`, MP `(3.48, 6.09, h=60px, 54f)`, HP `(4.64, 7.83, h=98px, 61f)`. Hit 1 (`f5-8`): `43 dmg / 10 chip`, Hit 2 (`f9+`): `22 dmg / 5 chip` (airborne = instant KD; grounded = heavy reel or corner 2-hit 66 dmg instant dizzy!).
- **Tatsumaki (`QCB+K`):** `11f` rise (`h=17px`) + `3/4/5` spin loops (LK/MK/HK) at `1.45/1.74/2.03 px/f`, multi-hit `24-25 dmg / 6 chip` per hit. **Clears Sagat's Low Tiger Shot cleanly (`Y=160`), does NOT clear Hadouken (`Y=144`).**

### 2.4 All 12 Fighters Mobility & Geometry Table (ROM Bank `$07`)
| ID | Fighter | Wall `$FA` | Throw `$6A` | Walk Fwd/Bwd | Fwd Jump `(vx, vy, g -> dur, h)` | CPU Mash |
|---:|---|---:|---:|---|---|---:|
| 0 | Ryu | 23 | 16 | `1.74 / 1.16` | `2.32, 6.30, 0.242 (52f, 79px)` | 2 |
| 1 | E.Honda | 32 | 26 | `1.38 / 0.94` | `1.96, 5.76, 0.258 (44f, 62px)` | 2 |
| 2 | Blanka | 31 | 23 | `1.30 / 1.09` | `2.05, 9.79, 0.488 (40f, 93px)` | 1 |
| 3 | Guile | 23 | 19 | `1.96 / 1.45` | `2.32, 6.09, 0.242 (50f, 74px)` | 2 |
| 4 | Ken | 23 | 16 | `1.86 / 1.16` | `2.32, 6.30, 0.242 (52f, 79px)` | 2 |
| 5 | Chun-Li | 21 | 14 | `2.32 / 1.74` | `2.46, 9.84, 0.379 (51f, 123px)` | 1 |
| 6 | Zangief | 27 | 26 | `1.45 / 0.87` | `1.59, 6.52, 0.297 (43f, 68px)` | 3 |
| 7 | Dhalsim | 23 | 19 | `1.16 / 0.80` | `1.38, 5.33, 0.160 (66f, 86px)` | 1 |
| 8 | **M.Bison** (Boss 4) | 23 | **0** | `2.32 / 1.74` | `2.90, 8.16, 0.324 (50f, 99px)` | 3 |
| 9 | **Sagat** (Boss 3) | 26 | **0** | `1.45 / 1.16` | `1.59, 6.52, 0.297 (43f, 68px)` | 2 |
| 10 | **Balrog** (Boss 1) | 23 | 20 | `2.03 / 1.74` | `2.03, 6.30, 0.270 (46f, 71px)` | 1 |
| 11 | **Vega** (Boss 2) | 23 | 13 | `2.61 / 2.03` | `3.19, 10.66, 0.598 (35f, 90px)` | 1 |

---

## 3. Core Human Loop & 100% Legal Action Inventory

- **SNES Controls (`$7F7F52..57`):** `LP=Y`, `MP=X`, `HP=L`, `LK=B`, `MK=A`, `HK=R`.
- **(a) Strategic RL Combat Actions (29 facing-relative legal 60 Hz actions, `K=2` frame stride, SOCD-free):**
  - Movement & Guard (9): `NEUTRAL`, `WALK_FWD`, `WALK_BACK/STAND_BLOCK`, `CROUCH`, `CROUCH_BACK/LOW_BLOCK`, `CROUCH_FWD`, `JUMP_UP`, `JUMP_FWD`, `JUMP_BACK`. (Blocks held gap-free across all `K` frames.)
  - Standing/Air Normals (6): `LP, MP, HP, LK, MK, HK` (rising-edge frame 0, release frame 1).
  - Crouching Normals (6): `cr.LP, cr.MP, cr.HP, cr.LK, cr.MK, cr.HK`.
  - Throws (2): `F+HP`, `B+HP`.
  - Legal 6-Frame Special Sequences (6, guaranteed RNG-proof since `$07:9843` min window = `8f`; aborted immediately on hitstun/dizzy/facing-flip):
    - `HADOUKEN_LP/MP/HP`: `D:2 -> D+F:2 -> F+P:2` (masked when own projectile slot `+0x11D != 0`).
    - `SHORYUKEN_LP/HP`: `F:2 -> D:2 -> D+F+P:2`.
    - `TATSU_LK`: `D:2 -> D+B:2 -> B+LK:2` (optional `TATSU_HK`).
  - *Motion Priority Warning:* ROM checks `Tatsu > Shoryuken > Hadouken` (`bank_01.asm:7488`).
- **(b) Deterministic Menu Housekeeping:** Cold boot -> Title -> `OPTION MODE` -> `DIFFICULTY 7` (`0x7F7F50 == 7`) -> `GAME START` -> `RYU` -> skip VS/tally with `LP` -> idle/attack harmlessly on Bonus Stages (`$1A79 != 0`) -> idle through Ryu's Ending & Credits. **NEVER press `START` on Continue (`$1A73` MUST stay `0`).**
- **(c) Explicitly Disabled:** `START` during combat (triggers Pause `$1ADE`), `START` on Continue (`$1A73=1`), `SELECT` everywhere, illegal SOCD (`L+R`, `U+D`).
- **Intuitive Human Core Loop:** Spaced LP/HP Hadouken control -> anti-air forced jumps with `cr.HP`/Shoryuken -> `cr.MK xx Hadouken` / `cr.HK` sweep / unblockable `F+HP` throw oki -> crouch-block defaults vs lows/specials, stand-block vs jumps -> boss adaptations (no blind fireballs into Bison Psycho Crusher or Vega/Zangief jumps; punish Balrog Dash, Vega Slide, Sagat Tiger Knee/Uppercut, Bison Scissor Kick).

---

## 4. Level-7 CPU AI & Side-Effects Audit (ROM Banks `$03`, `$04`, `$07`)

- **Difficulty 7 Pins AI Level `15 (0x0F)` Permanently (`$07:E951[7]=0xFF`, `$07:E959[7*16..]=0xFF`):** All 11 Arcade fights run at max AI Level 15 (`$1A6A = 0x0F`, `DP+$5D = 0x0F`).
- **Verified Level-15 AI Mechanics (MUST replicate faithfully in `sf2-sim` to avoid sim-to-ROM gap!):**
  1. **100.0% Frame-1 Threat Preemption (`$07:EE90 = FFFFFFFF`, `$01:AB05`):** On startup frame 1 of any P1 attack (`$B3/$F1`) or projectile in range (`$5FC0`), CPU immediately preempts into its per-character Reaction Script.
  2. **1-Frame Close-Range Proximity Interrupt (`$07:EE50 = 96.9%`, `DP+$0129 = 1f`):** Inside `width + 37 px`, CPU switches to Close-Range throw/special/mixup script.
  3. **Complete Zero-Charge & Zero-Motion Special Bypasses (`$01:B3DD`):** All 12 CPUs bypass `$01:B647` — instant walking Flash Kick, Sonic Boom, Blanka Ball, Headbutt, 1f walking SPD, Dash Straight/Upper, Psycho Crusher, homing Head Stomp (`vx=(opp_x-cpu_x)<<3`), Flying Barcelona, Tiger Uppercut/Shots.
  4. **Decoded Anti-Fireball (`Th00`) & Anti-Air (`Th06`) Weights:**
     - *Anti-Fireball Jump-Over:* Vega 16/16, Zangief 14/16, Chun-Li 14/16, Blanka 12/16, Balrog 11/16, Honda 9/16, Guile 8/16, Bison 8/16 (+3/16 Head Stomp), Ken 7/16 (+3/16 SRK), Sagat 6/16 (+4/16 Tiger Shot), Ryu 4/16 (+4/16 Hadouken). Dhalsim 4/16 Slide + 6/16 Drill.
     - *Anti-Air on P1 Jump:* Balrog 16/16 st.HP, Vega 16/16 air-to-air, Sagat 9/16 Frame-1 Tiger Uppercut, Bison 7/16 Psycho Crusher + 4/16 j.HK, Guile 6/16 Flash Kick + 6/16 landing throw, Ryu/Ken/Honda/Zangief 6-10/16 Frame-1 landing throw.
  5. **Dizzy/Throw Mash:** 75.0% per-frame check (`$07:EF50`) + per-char bonus `[2,2,1,2,2,1,3,1,3,2,1,1]`.
- **7 Mandatory Zero-Side-Effect Invariants:** `P1 human ($0CCE==1, $0BF7==0)`, `Pause == 0 ($1ADE==0)`, `2P Drop-In == 0 ($1A75==0, $1A5E==1)`, `Continues == 0 ($1A73==0)`, `Char Switch == 0 ($0BF8==0)`, `1P Arcade mode ($0BF9==0, $0C5D==4, $0E5D==0x0F)`, `Difficulty == 7 ($7F7F50==7)`.

---

## 5. Trace Verdict, Shared RL Interface & Behavior Runner Contract

- **Trace Verdict:** **`zero_trace_short`** — short tactical rounds (`<=3,040f`) with dense combat feedback. Route directly to **Opponent-Conditioned Recurrent PPO + Matchup-Stratified PFSP Curriculum** inside our pure-Rust 5-crate simulator, with continuous **Real-ROM `snes9x_libretro.dll` Transfer Audits**.
- **Shared `ObsAdapter` (72-dim normalized `f32`, locked by `obs_schema_hash`):** Identical feature layout extracted from both Rust `SimState` and SNES `wram`: facing-relative geometry (`dx, abs_dx, h1, h2, dy, vx1, vy1, vx2, vy2`), wall/camera margins & corner flags, HP (clamped `>=0xB1->0`), stun/dizzy/blocking/invuln, both fighters' 7-way FSM state + substate + attacking + airborne + hitbox_active + anim_timer + move_strength + move_id_norm + macro_busy, 2 projectile slots (`live_threat, rel_dx, h, rel_vx` + slot_occupied flags), BCD-decoded timer, rounds won, match point flags, and **12-dim explicit `opponent_id` one-hot (`0..11`)**.
- **Shared `ActionToJoypad` (29 facing-relative actions):** Identical translator drives both `sf2-sim` and `snes9x_libretro.dll`, guaranteeing zero interface mismatch and bit-exact RetroArch/BizHawk replayability.
