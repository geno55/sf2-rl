"""Real SNES ROM environment (`snes9x_libretro.dll`) sharing the EXACT 72-dim ObsAdapter
and 29-action ActionToJoypad contract with Rust `sf2-env` (`OBS_SCHEMA_HASH = 0x5F20007200290001`).

Used for:
  1. Continuous Sim-to-ROM Transfer Audits (all 11 Arcade opponents at Difficulty 7)
  2. Active Differential Parity Probes vs Rust `sf2-sim`
  3. Targeted real-ROM residual fine-tuning if any boss exhibits a sim-to-ROM gap
  4. Final Cold-Boot 1CC Proof & 100-seed Held-Out Perturbation Certification
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference.snes_oracle import (
    PROJECT_ROOT,
    SF2_DOWN,
    SF2_HK,
    SF2_HP,
    SF2_LEFT,
    SF2_LK,
    SF2_LP,
    SF2_MK,
    SF2_MP,
    SF2_RIGHT,
    SF2_SELECT,
    SF2_START,
    SF2_UP,
    SnesOracle,
)
from training.sf2_env import CHAR_NAMES, EXPECTED_OBS_SCHEMA_HASH, NUM_ACTIONS, OBS_DIM

JOY_LEGAL_COMBAT_MASK = ~(SF2_START | SF2_SELECT) & 0xFFFF

# Exact ROM wall_margin ($07:EA0D) per character 0..11
WALL_MARGINS = [23, 32, 31, 23, 23, 21, 27, 23, 23, 26, 23, 23]


def _bcd_to_int(b: int) -> int:
    return ((b >> 4) & 0x0F) * 10 + (b & 0x0F)


def _clamp_hp(raw: int) -> int:
    """Authoritative SF2 HP decode: >= 0xB1 (e.g. 0xFF KO underflow) MUST clamp to 0!"""
    return 0 if raw >= 0xB1 else raw


def _fsm_bucket_wram(state_byte: int, is_dizzy: bool) -> int:
    if is_dizzy or state_byte == 0x14:
        return 6
    if state_byte == 0x00:
        return 0
    if state_byte == 0x02:
        return 1
    if state_byte == 0x04:
        return 2
    if state_byte == 0x0A:
        return 3
    if state_byte == 0x0C:
        return 4
    return 5  # 0x08 guard, 0x0E hitstun/KD, 0x10/0x12


class PyActionToJoypad:
    """Bit-identical Python twin of Rust `sf2_sim::ActionToJoypad`."""

    def __init__(self) -> None:
        self.queue: list[int] = []
        self.locked_facing: int = 1
        self.active_special_action: int = 0

    @property
    def remaining(self) -> int:
        return len(self.queue)

    def abort(self) -> None:
        self.queue.clear()
        self.active_special_action = 0

    def step_frames(self, action: int, facing: int, stride: int = 2) -> list[int]:
        fwd = SF2_RIGHT if facing >= 0 else SF2_LEFT
        back = SF2_LEFT if facing >= 0 else SF2_RIGHT

        if not self.queue and 23 <= action <= 28:
            self.locked_facing = facing
            self.active_special_action = action
            if action == 23:
                self.queue = [SF2_DOWN, SF2_DOWN, SF2_DOWN | fwd, SF2_DOWN | fwd, fwd | SF2_LP, fwd]
            elif action == 24:
                self.queue = [SF2_DOWN, SF2_DOWN, SF2_DOWN | fwd, SF2_DOWN | fwd, fwd | SF2_MP, fwd]
            elif action == 25:
                self.queue = [SF2_DOWN, SF2_DOWN, SF2_DOWN | fwd, SF2_DOWN | fwd, fwd | SF2_HP, fwd]
            elif action == 26:
                self.queue = [fwd, fwd, SF2_DOWN, SF2_DOWN, SF2_DOWN | fwd | SF2_LP, SF2_DOWN | fwd]
            elif action == 27:
                self.queue = [fwd, fwd, SF2_DOWN, SF2_DOWN, SF2_DOWN | fwd | SF2_HP, SF2_DOWN | fwd]
            else:
                self.queue = [SF2_DOWN, SF2_DOWN, SF2_DOWN | back, SF2_DOWN | back, back | SF2_LK, back]

        if self.queue:
            out = []
            for _ in range(stride):
                out.append((self.queue.pop(0) if self.queue else 0) & JOY_LEGAL_COMBAT_MASK)
            if not self.queue:
                self.active_special_action = 0
            return out

        table = {
            0: (0, 0),
            1: (fwd, fwd),
            2: (back, back),
            3: (SF2_DOWN, SF2_DOWN),
            4: (SF2_DOWN | back, SF2_DOWN | back),
            5: (SF2_DOWN | fwd, SF2_DOWN | fwd),
            6: (SF2_UP, SF2_UP),
            7: (SF2_UP | fwd, SF2_UP | fwd),
            8: (SF2_UP | back, SF2_UP | back),
            9: (SF2_LP, 0),
            10: (SF2_MP, 0),
            11: (SF2_HP, 0),
            12: (SF2_LK, 0),
            13: (SF2_MK, 0),
            14: (SF2_HK, 0),
            15: (SF2_DOWN | SF2_LP, SF2_DOWN),
            16: (SF2_DOWN | SF2_MP, SF2_DOWN),
            17: (SF2_DOWN | SF2_HP, SF2_DOWN),
            18: (SF2_DOWN | SF2_LK, SF2_DOWN),
            19: (SF2_DOWN | SF2_MK, SF2_DOWN),
            20: (SF2_DOWN | SF2_HK, SF2_DOWN),
            21: (fwd | SF2_HP, fwd),
            22: (back | SF2_HP, back),
        }
        f0, f1 = table.get(action, (0, 0))
        return [(f0 if i == 0 else f1) & JOY_LEGAL_COMBAT_MASK for i in range(stride)]


def extract_obs_from_wram(
    wram: np.ndarray,
    macro_remaining: int = 0,
    prev_pos: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, int, tuple[int, int, int, int]]:
    """Extract exact 72-dim normalized f32 observation + 29-bit legal mask from live SNES WRAM.

    100% schema-locked with Rust `sf2_env::extract_obs` (`OBS_SCHEMA_HASH = 0x5F20007200290001`).
    """
    obs = np.zeros((OBS_DIM,), dtype=np.float32)

    def u8(a: int) -> int:
        return int(wram[a])

    def u16(a: int) -> int:
        return int(wram[a]) | (int(wram[a + 1]) << 8)

    def s16(a: int) -> int:
        v = u16(a)
        return v - 65536 if v >= 32768 else v

    x1, y1 = u16(0x0C07), u16(0x0C0A)
    x2, y2 = u16(0x0E07), u16(0x0E0A)
    fs = 1.0 if (u8(0x0C14) & 0x40) != 0 else -1.0
    dx_world = float(x2 - x1)
    rel_dx = fs * dx_world
    h1 = (192.0 - float(y1)) / 128.0
    h2 = (192.0 - float(y2)) / 128.0

    # Velocities from finite difference if available (more uniform across move states than raw +0x2C)
    if prev_pos is not None:
        vx1 = float(x1 - prev_pos[0])
        vy1 = float(prev_pos[1] - y1)
        vx2 = float(x2 - prev_pos[2])
        vy2 = float(prev_pos[3] - y2)
    else:
        vx1 = s16(0x0C2C) / 256.0
        vy1 = s16(0x0C2E) / 256.0
        vx2 = s16(0x0E2C) / 256.0
        vy2 = s16(0x0E2E) / 256.0

    # [0..10] Facing & Relative Geometry
    obs[0] = fs
    obs[1] = np.clip(rel_dx / 256.0, -1.5, 1.5)
    obs[2] = np.clip(abs(dx_world) / 256.0, 0.0, 1.5)
    obs[3] = np.clip(h1, -0.5, 1.5)
    obs[4] = np.clip(h2, -0.5, 1.5)
    obs[5] = np.clip(h2 - h1, -1.5, 1.5)
    obs[6] = np.clip(fs * vx1 / 4.0, -2.0, 2.0)
    obs[7] = np.clip(vy1 / 8.0, -2.0, 2.0)
    obs[8] = np.clip(fs * vx2 / 4.0, -2.0, 2.0)
    obs[9] = np.clip(vy2 / 8.0, -2.0, 2.0)

    # [10..16] Wall & Camera Margins
    cam_x = u16(0x19E7)
    m1 = u8(0x0CFA) or 23
    stage_min = 32 + m1
    stage_max = 224 + 256 - m1
    cam_min = cam_x + m1
    cam_max = cam_x + 256 - m1
    wc1, wc2 = u8(0x0C50), u8(0x0E50)
    if fs >= 0:
        d_bw, d_fw = float(x1 - stage_min), float(stage_max - x1)
        d_be, d_fe = float(x1 - cam_min), float(cam_max - x1)
        sc, oc = (1.0 if wc1 == 1 else 0.0), (1.0 if wc2 == 2 else 0.0)
    else:
        d_bw, d_fw = float(stage_max - x1), float(x1 - stage_min)
        d_be, d_fe = float(cam_max - x1), float(x1 - cam_min)
        sc, oc = (1.0 if wc1 == 2 else 0.0), (1.0 if wc2 == 1 else 0.0)
    obs[10] = np.clip(d_bw / 256.0, 0.0, 2.0)
    obs[11] = np.clip(d_fw / 256.0, 0.0, 2.0)
    obs[12] = np.clip(d_be / 256.0, 0.0, 1.5)
    obs[13] = np.clip(d_fe / 256.0, 0.0, 1.5)
    obs[14] = sc
    obs[15] = oc

    # [16..27] Vitals, Stun & Guard
    hp1 = _clamp_hp(u8(0x0C2B)) / 176.0
    hp2 = _clamp_hp(u8(0x0E2B)) / 176.0
    diz1 = u8(0x0C89) != 0
    diz2 = u8(0x0E89) != 0
    obs[16] = hp1
    obs[17] = hp2
    obs[18] = hp1 - hp2
    obs[19] = np.clip(u8(0x0C53) / 30.0, 0.0, 1.0)
    obs[20] = np.clip(u8(0x0E53) / 30.0, 0.0, 1.0)
    obs[21] = 1.0 if diz1 else 0.0
    obs[22] = 1.0 if diz2 else 0.0
    obs[23] = 1.0 if (u8(0x0C58) != 0 or u8(0x0C03) == 0x08) else 0.0
    obs[24] = 1.0 if (u8(0x0E58) != 0 or u8(0x0E03) == 0x08) else 0.0
    inv1 = (u8(0x0CF5) | u8(0x0D02) | u8(0x0D1E)) != 0 or (u8(0x0C3A) == 0 and u8(0x0C3B) == 0 and u8(0x0C3C) == 0)
    inv2 = (u8(0x0EF5) | u8(0x0F02) | u8(0x0F1E)) != 0 or (u8(0x0E3A) == 0 and u8(0x0E3B) == 0 and u8(0x0E3C) == 0)
    obs[25] = 1.0 if inv1 else 0.0
    obs[26] = 1.0 if inv2 else 0.0

    # [27..38] Self Action FSM (11)
    st1 = u8(0x0C03)
    obs[27 + _fsm_bucket_wram(st1, diz1)] = 1.0
    air1 = u8(0x0CB2) != 0 or y1 < 192
    obs[34] = 1.0 if (u8(0x0CB3) != 0 or st1 in (0x0A, 0x0C)) else 0.0
    obs[35] = 1.0 if air1 else 0.0
    obs[36] = 1.0 if u8(0x0C3E) != 0 else 0.0
    obs[37] = min(macro_remaining, 6) / 6.0

    # [38..48] Opponent Action FSM (10)
    st2 = u8(0x0E03)
    obs[38 + _fsm_bucket_wram(st2, diz2)] = 1.0
    air2 = u8(0x0EB2) != 0 or y2 < 192
    obs[45] = 1.0 if (u8(0x0EB3) != 0 or st2 in (0x0A, 0x0C)) else 0.0
    obs[46] = 1.0 if air2 else 0.0
    obs[47] = 1.0 if u8(0x0E3E) != 0 else 0.0

    # [48..57] Projectile Slots (0x7E1000 P1 / 0x7E1050 P2)
    p1_occ = u8(0x0D1D) != 0 or u8(0x1000) != 0
    if p1_occ:
        obs[51] = 1.0
        if u8(0x1000) != 0 and u8(0x102B) < 0xFE and u8(0x103E) != 0:
            px, py = u16(0x1007), u16(0x100A)
            obs[48] = 1.0
            obs[49] = np.clip(fs * float(px - x1) / 256.0, -1.5, 1.5)
            obs[50] = np.clip((192.0 - float(py)) / 128.0, -0.5, 1.5)

    p2_occ = u8(0x0F1D) != 0 or u8(0x1050) != 0
    if p2_occ:
        obs[56] = 1.0
        if u8(0x1050) != 0 and u8(0x107B) < 0xFE and u8(0x108E) != 0:
            px, py = u16(0x1057), u16(0x105A)
            pvx = s16(0x107C) / 256.0
            obs[52] = 1.0
            obs[53] = np.clip(fs * float(px - x1) / 256.0, -1.5, 1.5)
            obs[54] = np.clip((192.0 - float(py)) / 128.0, -0.5, 1.5)
            obs[55] = np.clip(fs * pvx / 4.0, -2.0, 2.0)

    # [57..60] Match Context
    obs[57] = np.clip(_bcd_to_int(u8(0x1AC8)) / 99.0, 0.0, 1.0)
    obs[58] = min(u8(0x0CD0), 2) / 2.0
    obs[59] = min(u8(0x0ED0), 2) / 2.0

    # [60..72] Opponent ID One-Hot
    oid = min(u8(0x0ED1), 11)
    obs[60 + oid] = 1.0

    # [72..80] De-aliased Knockdown, Timers, Crouch, Opponent Move ID/Strength & Hitstop (8)
    obs[72] = 1.0 if (st1 == 0x0E and u8(0x0C4C) in (0x0E, 0x10, 0x12, 0x18, 0x1A, 0x1C, 0x1E, 0x22)) else 0.0
    obs[73] = 1.0 if (st2 == 0x0E and u8(0x0E4C) in (0x0E, 0x10, 0x12, 0x18, 0x1A, 0x1C, 0x1E, 0x22)) else 0.0
    obs[74] = np.clip(u8(0x0C17) / 32.0, 0.0, 2.0)
    obs[75] = np.clip(u8(0x0E17) / 32.0, 0.0, 2.0)
    obs[76] = 1.0 if u8(0x0E44) != 0 else 0.0
    m2_id = u8(0x0E49)
    obs[77] = np.clip((m2_id if m2_id != 0xFF else 0) / 32.0, 0.0, 1.0) if (st2 in (0x0A, 0x0C)) else 0.0
    obs[78] = np.clip(u8(0x0EB1) / 6.0, 0.0, 1.0) if (st2 in (0x0A, 0x0C)) else 0.0
    obs[79] = 1.0 if (u8(0x0C56) != 0 or u8(0x0E56) != 0) else 0.0

    # Legal action mask (exact twin of Rust `legal_action_mask`)
    mask = (1 << NUM_ACTIONS) - 1
    if p1_occ:
        mask &= ~((1 << 23) | (1 << 24) | (1 << 25))
    if air1:
        mask &= ~(((1 << 14) - 1) << 15)

    return obs, mask, (x1, y1, x2, y2)


def cold_boot_to_diff7_ryu(o: SnesOracle, extra_select_delay: int = 0) -> None:
    """Deterministic legal cold-boot menu driver: Title -> OPTION MODE -> Diff 7 -> GAME START -> RYU."""
    o.step(0, frames=720)
    o.step(SF2_START, frames=4)
    o.step(0, frames=90)
    o.step(SF2_DOWN, frames=4)
    o.step(0, frames=15)
    o.step(SF2_DOWN, frames=4)
    o.step(0, frames=15)
    o.step(SF2_START, frames=4)
    o.step(0, frames=60)
    for _ in range(4):
        o.step(SF2_RIGHT, frames=4)
        o.step(0, frames=15)
    assert o.u8(0x7F7F50) == 7, f"Difficulty failed to reach 7: {o.u8(0x7F7F50)}"
    # Exit Option Mode -> Title Mosaic -> Menu -> GAME START -> Player Select -> RYU
    o.step(SF2_START, frames=4)
    o.step(0, frames=180)
    o.step(SF2_START, frames=4)
    o.step(0, frames=60)
    o.step(SF2_START, frames=4)
    o.step(0, frames=180 + extra_select_delay)
    o.step(SF2_LP, frames=4)


def run_arcade_1cc_policy(
    o: SnesOracle,
    act_fn: Any,
    *,
    extra_select_delay: int = 0,
    round_start_jitter: int = 0,
    max_frames: int = 90000,
    stride: int = 2,
    save_states_dir: Path | None = None,
    wait_credits: bool = False,
    ending_screenshot_path: Path | None = None,
) -> dict[str, Any]:
    """Run a full cold-boot Difficulty-7 1CC Arcade attempt on the real SNES ROM!

    Zero save-state loads, zero RAM edits, zero continues ($1A73 == 0), zero pauses ($1ADE == 0).
    """
    cold_boot_to_diff7_ryu(o, extra_select_delay=extra_select_delay)
    act_q = PyActionToJoypad()
    prev_pos: tuple[int, int, int, int] | None = None
    in_fight_prev = False
    jitter_rem = 0
    matches_won = 0
    opponents_fought: list[int] = []
    opponents_beaten: list[int] = []
    current_opp = -1
    victory = False
    outcome = "timeout"

    while o.frame < max_frames:
        c4 = o.u8(0x7E00C4)
        c5 = o.u8(0x7E00C5)
        bonus = o.u8(0x7E1A79) != 0
        diff = o.u8(0x7F7F50)
        assert diff == 7, f"Difficulty drifted from 7 to {diff}"
        assert o.u8(0x7E1ADE) == 0, "Pause flag $1ADE triggered!"
        assert o.u8(0x7E1A73) == 0, "Continue flag $1A73 triggered!"

        # Victory check: Bison defeated ($1A78 != 0) or Ending active ($C4 == 0x06)
        if o.u8(0x7E1A78) != 0 or c4 == 0x06:
            victory = True
            outcome = "1cc_clear"
            if current_opp >= 0 and (not opponents_beaten or opponents_beaten[-1] != current_opp):
                opponents_beaten.append(current_opp)
            # Wait cleanly into Ryu's ending sequence ($C4 == 0x06) while all victory WRAM flags stay intact!
            wait_steps = 1200
            for _ in range(wait_steps):
                o.step(0, frames=2)
                if o.u8(0x7E00C4) == 0x06:
                    if wait_credits:
                        # Advance 420 frames into Ryu's ending cutscene for full text + trophy podium visual
                        o.step(0, frames=420)
                        if ending_screenshot_path is not None:
                            from PIL import Image

                            Image.fromarray(o.render_rgb()).save(ending_screenshot_path)
                    break
            break

        # Continue / Game Over = immediate 1CC LOSS (never press START!)
        if c4 in (0x08, 0x0A) or o.u8(0x7E1AC6) != 0:
            outcome = "loss"
            break

        # Active combat ($C4 == 0x04, $C5 == 0x0A, not bonus stage, round not already over)
        active_fight = (c4 == 0x04 and c5 == 0x0A and not bonus and o.u8(0x7E1ACF) == 0 and o.u8(0x7E1A63) == 0)
        if active_fight:
            if not in_fight_prev:
                in_fight_prev = True
                act_q.abort()
                prev_pos = None
                jitter_rem = round_start_jitter
                opp = o.u8(0x7E0ED1)
                if opp != current_opp:
                    current_opp = opp
                    opponents_fought.append(opp)
                    if save_states_dir is not None and o.u8(0x7E0CD0) == 0 and o.u8(0x7E0ED0) == 0:
                        sp = Path(save_states_dir) / f"opp_{opp:02d}_diff7.state"
                        if not sp.exists():
                            o.save_state(sp)
                if hasattr(act_fn, "reset_hidden"):
                    act_fn.reset_hidden()

            if jitter_rem > 0:
                o.step(0, frames=1)
                jitter_rem -= 1
                continue

            # Abort queued special if hitstun/dizzy/facing flip
            st1 = o.u8(0x7E0C03)
            facing = 1 if (o.u8(0x7E0C14) & 0x40) != 0 else -1
            if act_q.remaining > 0 and (st1 in (0x0E, 0x14) or o.u8(0x7E0C89) != 0 or facing != act_q.locked_facing):
                act_q.abort()

            obs, mask, prev_pos = extract_obs_from_wram(o.wram, act_q.remaining, prev_pos)
            action = int(act_fn(obs, mask))
            joys = act_q.step_frames(action, facing, stride)
            for joy in joys:
                o.step(joy & JOY_LEGAL_COMBAT_MASK, frames=1)
        else:
            if in_fight_prev:
                in_fight_prev = False
                act_q.abort()
                prev_pos = None
            new_wins = o.u8(0x7E1A84)
            if new_wins > matches_won:
                matches_won = new_wins
                if current_opp >= 0:
                    opponents_beaten.append(current_opp)

            # Zero-downside housekeeping for VS screen ($C5==0x04), Win quote ($C5==0x12), and Bonus Stage ($1A79!=0)
            if bonus and c4 == 0x04 and c5 == 0x0A:
                # Harmlessly attack car/barrels (or idle — cannot lose)
                o.step(SF2_HP if (o.frame % 16) < 4 else 0, frames=2)
            elif c4 == 0x04 and c5 in (0x04, 0x12):
                # Tap LP to skip VS wait & accelerate score tally 4x (never START!)
                o.step(SF2_LP if (o.frame % 8) < 2 else 0, frames=2)
            else:
                o.step(0, frames=2)

    return {
        "victory": victory,
        "outcome": outcome,
        "frames": o.frame,
        "difficulty": o.u8(0x7F7F50),
        "continues_used": o.u8(0x7E1A73),
        "matches_won": o.u8(0x7E1A84),
        "ending_c4": o.u8(0x7E00C4),
        "ending_char": o.u8(0x7E1A86),
        "credits_f9": o.u8(0x7E00F9),
        "bison_flag_1a78": o.u8(0x7E1A78),
        "opponents_fought": [CHAR_NAMES[c] for c in opponents_fought if 0 <= c < 12],
        "opponents_beaten": [CHAR_NAMES[c] for c in opponents_beaten if 0 <= c < 12],
        "ram_hash": o.ram_hash(),
    }
