"""Phase 1A: Exact live WRAM struct mapper + 65c816 LoROM disassembler for Street Fighter II (USA).sfc.

Outputs (all inside gitignored `.game_data/`):
  - `.game_data/probes/r1_exact_start.state`  (exact first controllable frame of Round 1, Diff 7, Ryu)
  - `.game_data/wram_map.json`                (dynamically verified WRAM addresses + live combat traces)
  - `.game_data/disasm/bank_XX.asm`           (65c816 disassembly of executable LoROM banks)
  - `.game_data/disasm/rom_vectors.json`      (SNES vectors, bank entropy/code classification)
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference.snes_oracle import (
    DEFAULT_ROM_PATH,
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
    SF2_START,
    SF2_UP,
    SnesOracle,
)

DISASM_DIR = PROJECT_ROOT / ".game_data" / "disasm"
PROBES_DIR = PROJECT_ROOT / ".game_data" / "probes"
DISASM_DIR.mkdir(parents=True, exist_ok=True)
PROBES_DIR.mkdir(parents=True, exist_ok=True)


def boot_to_ryu_diff7_select(o: SnesOracle) -> None:
    """Cold boot -> Title -> OPTION MODE -> Difficulty 7 -> GAME START -> Select RYU."""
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
    assert o.u8(0x7F7F50) == 7
    # Exit OPTION MODE
    o.step(SF2_START, frames=4)
    o.step(0, frames=180)
    # Skip mosaic -> menu
    o.step(SF2_START, frames=4)
    o.step(0, frames=60)
    # GAME START -> PLAYER SELECT
    o.step(SF2_START, frames=4)
    o.step(0, frames=180)
    # Select RYU
    o.step(SF2_LP, frames=4)


def map_live_wram() -> dict[str, Any]:
    report: dict[str, Any] = {}
    with SnesOracle(render_video=False) as o:
        boot_to_ryu_diff7_select(o)
        sel_frame = o.frame
        # Step frame-by-frame up to +700 frames to find exact moment Round 1 starts & control unlocks!
        # In SF2 SNES, standard fighter structs live around 0x7E0500 (P1) and 0x7E0700 (P2) or 0x7E0500..0x7E0A00!
        # Let's detect the exact frame when two identical HP bytes == 176 (0xB0) appear in 0x7E0500..0x7E0FFF
        # AND stay 176 for 20+ frames, then find the exact first frame where holding RIGHT moves P1!
        candidates_hp_frame = None
        for step_i in range(700):
            o.step(0, frames=1)
            w = o.wram
            # Check for two 0x00B0 (176) u16s in 0x0500..0x0AFF spaced by 0x100 or 0x200
            for stride in (0x100, 0x200, 0x180, 0x80):
                hits = []
                for off in range(0x0500, 0x0900):
                    if w[off] == 0xB0 and w[off + 1] == 0x00 and w[off + stride] == 0xB0 and w[off + stride + 1] == 0x00:
                        hits.append(off)
                if len(hits) >= 1 and candidates_hp_frame is None:
                    candidates_hp_frame = (o.frame, stride, [hex(0x7E0000 + h) for h in hits[:10]])
                    break
            if candidates_hp_frame is not None:
                break

        print("First twin-176 HP detection:", candidates_hp_frame)
        # Advance until we find the exact frame where holding RIGHT for 5 frames changes WRAM differently from idle!
        fight_start_state = None
        fight_start_frame = None
        for probe_i in range(0, 300, 5):
            st = o.save_state_bytes()
            o.step(0, frames=5)
            w_idle = o.wram[0x0500:0x0900].copy()
            o.load_state_bytes(st)
            o.step(SF2_RIGHT, frames=5)
            w_right = o.wram[0x0500:0x0900].copy()
            o.load_state_bytes(st)
            diff_idx = np.where(w_idle != w_right)[0]
            if len(diff_idx) >= 3:
                # Narrow down to exact frame!
                for k in range(5):
                    st2 = o.save_state_bytes()
                    o.step(0, frames=2)
                    wi2 = o.wram[0x0500:0x0900].copy()
                    o.load_state_bytes(st2)
                    o.step(SF2_RIGHT, frames=2)
                    wr2 = o.wram[0x0500:0x0900].copy()
                    o.load_state_bytes(st2)
                    if np.count_nonzero(wi2 != wr2) >= 2:
                        fight_start_state = st2
                        fight_start_frame = o.frame
                        break
                    o.step(0, frames=1)
                break
            o.step(0, frames=5)

        print("Exact controllable Round 1 start frame:", fight_start_frame)
        assert fight_start_state is not None, "Could not locate controllable Round 1 start"
        o.save_state(PROBES_DIR / "r1_exact_start.state")
        report["round1_start_frame"] = fight_start_frame
        report["twin_176_hp_detection"] = candidates_hp_frame

        # Now run precision differential probes from r1_exact_start.state!
        o.load_state_bytes(fight_start_state)
        w0 = o.wram.copy()

        # 1. Dump all 0xB0 (176) u16 locations in 0x0500..0x0BFF
        hp_u16 = [hex(0x7E0000 + i) for i in range(0x0500, 0x0C00) if w0[i] == 176 and w0[i + 1] == 0]
        print("Exact u16==176 in 0x7E0500..0x7E0BFF:", hp_u16)
        report["hp_u16_176"] = hp_u16

        # 2. Walk RIGHT 10f vs Walk LEFT 10f -> exact P1 X u16
        o.load_state_bytes(fight_start_state)
        o.step(SF2_RIGHT, frames=10)
        wr = o.wram.copy()
        o.load_state_bytes(fight_start_state)
        o.step(SF2_LEFT, frames=10)
        wl = o.wram.copy()
        p1_x = []
        for i in range(0x0000, 0x2000):
            v0 = int(w0[i]) | (int(w0[i + 1]) << 8)
            v_r = int(wr[i]) | (int(wr[i + 1]) << 8)
            v_l = int(wl[i]) | (int(wl[i + 1]) << 8)
            if 5 < (v_r - v0) < 60 and 5 < (v0 - v_l) < 60:
                p1_x.append((hex(0x7E0000 + i), v0, v_r, v_l))
        print("P1 X (u16) candidates:", p1_x)
        report["p1_x_u16"] = p1_x

        # 3. Jump UP 10f vs Idle 10f -> exact P1 Y u16
        o.load_state_bytes(fight_start_state)
        o.step(0, frames=10)
        wi = o.wram.copy()
        o.load_state_bytes(fight_start_state)
        o.step(SF2_UP, frames=10)
        wu = o.wram.copy()
        p1_y = []
        for i in range(0x0500, 0x0B00):
            v0 = int(wi[i]) | (int(wi[i + 1]) << 8)
            vu = int(wu[i]) | (int(wu[i + 1]) << 8)
            if 10 < abs(vu - v0) < 120 and v0 < 512 and vu < 512:
                p1_y.append((hex(0x7E0000 + i), v0, vu))
        print("P1 Y (u16) candidates:", p1_y)
        report["p1_y_u16"] = p1_y

        # 4. Timer: check bytes/u16 that equal 0x99 or 99 at fight start and drop after 120 frames
        o.load_state_bytes(fight_start_state)
        o.step(0, frames=120)
        wt = o.wram.copy()
        timer_cands = []
        for i in range(0x0000, 0x2000):
            if w0[i] in (0x99, 99, 0x98, 98) and 1 <= (int(w0[i]) - int(wt[i])) <= 5:
                timer_cands.append((hex(0x7E0000 + i), hex(int(w0[i])), hex(int(wt[i]))))
        print("Timer candidates (120f):", timer_cands)
        report["timer_cands"] = timer_cands

        # 5. Dump P1 and P2 fighter structs (0x7E0500..0x7E06FF and 0x7E0700..0x7E08FF) at exact fight start
        # And compare idle vs LP, HP, LK, HK, crouch, Hadouken, getting hit!
        def diff_struct(base: int, length: int, a: np.ndarray, b: np.ndarray) -> list[tuple[str, int, int]]:
            return [
                (f"+0x{off:02X} ({hex(0x7E0000 + base + off)})", int(a[base + off]), int(b[base + off]))
                for off in range(length)
                if a[base + off] != b[base + off]
            ]

        o.load_state_bytes(fight_start_state)
        o.step(SF2_LP, frames=3)
        w_lp = o.wram.copy()
        o.load_state_bytes(fight_start_state)
        o.step(SF2_HP, frames=3)
        w_hp = o.wram.copy()
        o.load_state_bytes(fight_start_state)
        o.step(SF2_DOWN, frames=5)
        w_cr = o.wram.copy()
        o.load_state_bytes(fight_start_state)
        o.step(SF2_DOWN, frames=2)
        o.step(SF2_DOWN | SF2_RIGHT, frames=2)
        o.step(SF2_RIGHT | SF2_LP, frames=4)
        o.step(0, frames=14)
        w_hado = o.wram.copy()

        # Check where HP drops when idle Ryu gets hit by Blanka!
        o.load_state_bytes(fight_start_state)
        o.step(0, frames=360)
        w_hit = o.wram.copy()
        hp_drops = [
            (hex(0x7E0000 + i), int(w0[i]), int(w_hit[i]))
            for i in range(0x0500, 0x0C00)
            if w0[i] == 176 and w_hit[i] < 176
        ]
        print("HP bytes that dropped from 176 when hit:", hp_drops)
        report["hp_drops_confirmed"] = hp_drops

        # Check all non-zero bytes in 0x0500..0x06FF and 0x0700..0x08FF at start
        report["p1_0500_nonzero"] = {f"+0x{i:02X}": int(w0[0x0500 + i]) for i in range(0x200) if w0[0x0500 + i] != 0}
        report["p2_0700_nonzero"] = {f"+0x{i:02X}": int(w0[0x0700 + i]) for i in range(0x200) if w0[0x0700 + i] != 0}
        report["p1_diff_lp_vs_hp"] = diff_struct(0x0500, 0x200, w_lp, w_hp)[:40]
        report["p1_diff_idle_vs_crouch"] = diff_struct(0x0500, 0x200, w0, w_cr)[:40]
        report["wram_diff_hado_0900_0dff"] = diff_struct(0x0900, 0x500, w0, w_hado)[:50]
        print("P1 diff LP vs HP (first 15):", report["p1_diff_lp_vs_hp"][:15])
        print("Hadouken projectile region 0x7E0900..0x7E0DFF diffs (first 15):", report["wram_diff_hado_0900_0dff"][:15])

    (PROJECT_ROOT / ".game_data" / "wram_map.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# --- Minimal accurate 65c816 disassembler (LoROM bank splitter) ---
# Standard 65c816 opcode table: (mnemonic, mode)
# Modes: imp, imm8, immM, immX, dp, dpx, dpy, idp, idpx, idpy, ildp, ildpy, sr, sry,
#        abs, absx, absy, absl, abslx, ind, indx, indl, rel8, rel16, blk, jsl
OPCODES_65816: dict[int, tuple[str, str]] = {
    0x00: ("BRK", "imm8"), 0x01: ("ORA", "idpx"), 0x02: ("COP", "imm8"), 0x03: ("ORA", "sr"),
    0x04: ("TSB", "dp"), 0x05: ("ORA", "dp"), 0x06: ("ASL", "dp"), 0x07: ("ORA", "ildp"),
    0x08: ("PHP", "imp"), 0x09: ("ORA", "immM"), 0x0A: ("ASL", "imp"), 0x0B: ("PHD", "imp"),
    0x0C: ("TSB", "abs"), 0x0D: ("ORA", "abs"), 0x0E: ("ASL", "abs"), 0x0F: ("ORA", "absl"),
    0x10: ("BPL", "rel8"), 0x11: ("ORA", "idpy"), 0x12: ("ORA", "idp"), 0x13: ("ORA", "sry"),
    0x14: ("TRB", "dp"), 0x15: ("ORA", "dpx"), 0x16: ("ASL", "dpx"), 0x17: ("ORA", "ildpy"),
    0x18: ("CLC", "imp"), 0x19: ("ORA", "absy"), 0x1A: ("INC", "imp"), 0x1B: ("TCS", "imp"),
    0x1C: ("TRB", "abs"), 0x1D: ("ORA", "absx"), 0x1E: ("ASL", "absx"), 0x1F: ("ORA", "abslx"),
    0x20: ("JSR", "abs"), 0x21: ("AND", "idpx"), 0x22: ("JSL", "absl"), 0x23: ("AND", "sr"),
    0x24: ("BIT", "dp"), 0x25: ("AND", "dp"), 0x26: ("ROL", "dp"), 0x27: ("AND", "ildp"),
    0x28: ("PLP", "imp"), 0x29: ("AND", "immM"), 0x2A: ("ROL", "imp"), 0x2B: ("PLD", "imp"),
    0x2C: ("BIT", "abs"), 0x2D: ("AND", "abs"), 0x2E: ("ROL", "abs"), 0x2F: ("AND", "absl"),
    0x30: ("BMI", "rel8"), 0x31: ("AND", "idpy"), 0x32: ("AND", "idp"), 0x33: ("AND", "sry"),
    0x34: ("BIT", "dpx"), 0x35: ("AND", "dpx"), 0x36: ("ROL", "dpx"), 0x37: ("AND", "ildpy"),
    0x38: ("SEC", "imp"), 0x39: ("AND", "absy"), 0x3A: ("DEC", "imp"), 0x3B: ("TSC", "imp"),
    0x3C: ("BIT", "absx"), 0x3D: ("AND", "absx"), 0x3E: ("ROL", "absx"), 0x3F: ("AND", "abslx"),
    0x40: ("RTI", "imp"), 0x41: ("EOR", "idpx"), 0x42: ("WDM", "imm8"), 0x43: ("EOR", "sr"),
    0x44: ("MVP", "blk"), 0x45: ("EOR", "dp"), 0x46: ("LSR", "dp"), 0x47: ("EOR", "ildp"),
    0x48: ("PHA", "imp"), 0x49: ("EOR", "immM"), 0x4A: ("LSR", "imp"), 0x4B: ("PHK", "imp"),
    0x4C: ("JMP", "abs"), 0x4D: ("EOR", "abs"), 0x4E: ("LSR", "abs"), 0x4F: ("EOR", "absl"),
    0x50: ("BVC", "rel8"), 0x51: ("EOR", "idpy"), 0x52: ("EOR", "idp"), 0x53: ("EOR", "sry"),
    0x54: ("MVN", "blk"), 0x55: ("EOR", "dpx"), 0x56: ("LSR", "dpx"), 0x57: ("EOR", "ildpy"),
    0x58: ("CLI", "imp"), 0x59: ("EOR", "absy"), 0x5A: ("PHY", "imp"), 0x5B: ("TCD", "imp"),
    0x5C: ("JML", "absl"), 0x5D: ("EOR", "absx"), 0x5E: ("LSR", "absx"), 0x5F: ("EOR", "abslx"),
    0x60: ("RTS", "imp"), 0x61: ("ADC", "idpx"), 0x62: ("PER", "rel16"), 0x63: ("ADC", "sr"),
    0x64: ("STZ", "dp"), 0x65: ("ADC", "dp"), 0x66: ("ROR", "dp"), 0x67: ("ADC", "ildp"),
    0x68: ("PLA", "imp"), 0x69: ("ADC", "immM"), 0x6A: ("ROR", "imp"), 0x6B: ("RTL", "imp"),
    0x6C: ("JMP", "ind"), 0x6D: ("ADC", "abs"), 0x6E: ("ROR", "abs"), 0x6F: ("ADC", "absl"),
    0x70: ("BVS", "rel8"), 0x71: ("ADC", "idpy"), 0x72: ("ADC", "idp"), 0x73: ("ADC", "sry"),
    0x74: ("STZ", "dpx"), 0x75: ("ADC", "dpx"), 0x76: ("ROR", "dpx"), 0x77: ("ADC", "ildpy"),
    0x78: ("SEI", "imp"), 0x79: ("ADC", "absy"), 0x7A: ("PLY", "imp"), 0x7B: ("TDC", "imp"),
    0x7C: ("JMP", "indx"), 0x7D: ("ADC", "absx"), 0x7E: ("ROR", "absx"), 0x7F: ("ADC", "abslx"),
    0x80: ("BRA", "rel8"), 0x81: ("STA", "idpx"), 0x82: ("BRL", "rel16"), 0x83: ("STA", "sr"),
    0x84: ("STY", "dp"), 0x85: ("STA", "dp"), 0x86: ("STX", "dp"), 0x87: ("STA", "ildp"),
    0x88: ("DEY", "imp"), 0x89: ("BIT", "immM"), 0x8A: ("TXA", "imp"), 0x8B: ("PHB", "imp"),
    0x8C: ("STY", "abs"), 0x8D: ("STA", "abs"), 0x8E: ("STX", "abs"), 0x8F: ("STA", "absl"),
    0x90: ("BCC", "rel8"), 0x91: ("STA", "idpy"), 0x92: ("STA", "idp"), 0x93: ("STA", "sry"),
    0x94: ("STY", "dpx"), 0x95: ("STA", "dpx"), 0x96: ("STX", "dpy"), 0x97: ("STA", "ildpy"),
    0x98: ("TYA", "imp"), 0x99: ("STA", "absy"), 0x9A: ("TXS", "imp"), 0x9B: ("TXY", "imp"),
    0x9C: ("STZ", "abs"), 0x9D: ("STA", "absx"), 0x9E: ("STZ", "absx"), 0x9F: ("STA", "abslx"),
    0xA0: ("LDY", "immX"), 0xA1: ("LDA", "idpx"), 0xA2: ("LDX", "immX"), 0xA3: ("LDA", "sr"),
    0xA4: ("LDY", "dp"), 0xA5: ("LDA", "dp"), 0xA6: ("LDX", "dp"), 0xA7: ("LDA", "ildp"),
    0xA8: ("TAY", "imp"), 0xA9: ("LDA", "immM"), 0xAA: ("TAX", "imp"), 0xAB: ("PLB", "imp"),
    0xAC: ("LDY", "abs"), 0xAD: ("LDA", "abs"), 0xAE: ("LDX", "abs"), 0xAF: ("LDA", "absl"),
    0xB0: ("BCS", "rel8"), 0xB1: ("LDA", "idpy"), 0xB2: ("LDA", "idp"), 0xB3: ("LDA", "sry"),
    0xB4: ("LDY", "dpx"), 0xB5: ("LDA", "dpx"), 0xB6: ("LDX", "dpy"), 0xB7: ("LDA", "ildpy"),
    0xB8: ("CLV", "imp"), 0xB9: ("LDA", "absy"), 0xBA: ("TSX", "imp"), 0xBB: ("TYX", "imp"),
    0xBC: ("LDY", "absx"), 0xBD: ("LDA", "absx"), 0xBE: ("LDX", "absy"), 0xBF: ("LDA", "abslx"),
    0xC0: ("CPY", "immX"), 0xC1: ("CMP", "idpx"), 0xC2: ("REP", "imm8"), 0xC3: ("CMP", "sr"),
    0xC4: ("CPY", "dp"), 0xC5: ("CMP", "dp"), 0xC6: ("DEC", "dp"), 0xC7: ("CMP", "ildp"),
    0xC8: ("INY", "imp"), 0xC9: ("CMP", "immM"), 0xCA: ("DEX", "imp"), 0xCB: ("WAI", "imp"),
    0xCC: ("CPY", "abs"), 0xCD: ("CMP", "abs"), 0xCE: ("DEC", "abs"), 0xCF: ("CMP", "absl"),
    0xD0: ("BNE", "rel8"), 0xD1: ("CMP", "idpy"), 0xD2: ("CMP", "idp"), 0xD3: ("CMP", "sry"),
    0xD4: ("PEI", "dp"), 0xD5: ("CMP", "dpx"), 0xD6: ("DEC", "dpx"), 0xD7: ("CMP", "ildpy"),
    0xD8: ("CLD", "imp"), 0xD9: ("CMP", "absy"), 0xDA: ("PHX", "imp"), 0xDB: ("STP", "imp"),
    0xDC: ("JML", "indl"), 0xDD: ("CMP", "absx"), 0xDE: ("DEC", "absx"), 0xDF: ("CMP", "abslx"),
    0xE0: ("CPX", "immX"), 0xE1: ("SBC", "idpx"), 0xE2: ("SEP", "imm8"), 0xE3: ("SBC", "sr"),
    0xE4: ("CPX", "dp"), 0xE5: ("SBC", "dp"), 0xE6: ("INC", "dp"), 0xE7: ("SBC", "ildp"),
    0xE8: ("INX", "imp"), 0xE9: ("SBC", "immM"), 0xEA: ("NOP", "imp"), 0xEB: ("XBA", "imp"),
    0xEC: ("CPX", "abs"), 0xED: ("SBC", "abs"), 0xEE: ("INC", "abs"), 0xEF: ("SBC", "absl"),
    0xF0: ("BEQ", "rel8"), 0xF1: ("SBC", "idpy"), 0xF2: ("SBC", "idp"), 0xF3: ("SBC", "sry"),
    0xF4: ("PEA", "abs"), 0xF5: ("SBC", "dpx"), 0xF6: ("INC", "dpx"), 0xF7: ("SBC", "ildpy"),
    0xF8: ("SED", "imp"), 0xF9: ("SBC", "absy"), 0xFA: ("PLX", "imp"), 0xFB: ("XCE", "imp"),
    0xFC: ("JSR", "indx"), 0xFD: ("SBC", "absx"), 0xFE: ("INC", "absx"), 0xFF: ("SBC", "abslx"),
}


def disassemble_bank(rom: bytes, bank: int, max_bytes: int = 0x8000) -> list[str]:
    base = bank * 0x8000
    chunk = rom[base : base + max_bytes]
    lines: list[str] = []
    pc = 0
    m16 = False  # 8-bit A default (tracked dynamically on REP/SEP)
    x16 = False  # 8-bit X/Y default
    while pc < len(chunk):
        op = chunk[pc]
        mnem, mode = OPCODES_65816[op]
        addr = 0x8000 + pc
        if mode == "imp":
            size, operand = 1, ""
        elif mode in ("imm8", "dp", "dpx", "dpy", "idp", "idpx", "idpy", "ildp", "ildpy", "sr", "sry", "rel8"):
            size = 2
            b1 = chunk[pc + 1] if pc + 1 < len(chunk) else 0
            if mode == "imm8":
                operand = f"#${b1:02X}"
                if mnem == "REP":
                    if b1 & 0x20:
                        m16 = True
                    if b1 & 0x10:
                        x16 = True
                elif mnem == "SEP":
                    if b1 & 0x20:
                        m16 = False
                    if b1 & 0x10:
                        x16 = False
            elif mode == "rel8":
                rel = b1 - 256 if b1 >= 128 else b1
                operand = f"${(addr + 2 + rel) & 0xFFFF:04X}"
            elif mode == "dp":
                operand = f"${b1:02X}"
            elif mode == "dpx":
                operand = f"${b1:02X},X"
            elif mode == "dpy":
                operand = f"${b1:02X},Y"
            elif mode == "idp":
                operand = f"(${b1:02X})"
            elif mode == "idpx":
                operand = f"(${b1:02X},X)"
            elif mode == "idpy":
                operand = f"(${b1:02X}),Y"
            elif mode == "ildp":
                operand = f"[${b1:02X}]"
            elif mode == "ildpy":
                operand = f"[${b1:02X}],Y"
            elif mode == "sr":
                operand = f"${b1:02X},S"
            else:
                operand = f"(${b1:02X},S),Y"
        elif mode == "immM":
            size = 3 if m16 else 2
            if m16 and pc + 2 < len(chunk):
                w = chunk[pc + 1] | (chunk[pc + 2] << 8)
                operand = f"#${w:04X}"
            else:
                b1 = chunk[pc + 1] if pc + 1 < len(chunk) else 0
                operand = f"#${b1:02X}"
        elif mode == "immX":
            size = 3 if x16 else 2
            if x16 and pc + 2 < len(chunk):
                w = chunk[pc + 1] | (chunk[pc + 2] << 8)
                operand = f"#${w:04X}"
            else:
                b1 = chunk[pc + 1] if pc + 1 < len(chunk) else 0
                operand = f"#${b1:02X}"
        elif mode in ("abs", "absx", "absy", "ind", "indx", "indl", "rel16", "blk"):
            size = 3
            if pc + 2 < len(chunk):
                w = chunk[pc + 1] | (chunk[pc + 2] << 8)
            else:
                w = 0
            if mode == "abs":
                operand = f"${w:04X}"
            elif mode == "absx":
                operand = f"${w:04X},X"
            elif mode == "absy":
                operand = f"${w:04X},Y"
            elif mode == "ind":
                operand = f"(${w:04X})"
            elif mode == "indx":
                operand = f"(${w:04X},X)"
            elif mode == "indl":
                operand = f"[${w:04X}]"
            elif mode == "rel16":
                rel = w - 65536 if w >= 32768 else w
                operand = f"${(addr + 3 + rel) & 0xFFFF:04X}"
            else:
                operand = f"${chunk[pc+2]:02X},${chunk[pc+1]:02X}"
        else:  # absl, abslx
            size = 4
            if pc + 3 < len(chunk):
                l = chunk[pc + 1] | (chunk[pc + 2] << 8) | (chunk[pc + 3] << 16)
            else:
                l = 0
            operand = f"${l:06X}" if mode == "absl" else f"${l:06X},X"

        raw = " ".join(f"{b:02X}" for b in chunk[pc : pc + size])
        lines.append(f"${bank:02X}:{addr:04X}  {raw:<11}  {mnem} {operand}".rstrip())
        pc += size
    return lines


def disassemble_rom() -> None:
    rom = DEFAULT_ROM_PATH.read_bytes()
    n_banks = len(rom) // 0x8000
    vectors = {
        "n_banks": n_banks,
        "native_nmi": hex(struct.unpack_from("<H", rom, 0x7FEA)[0]),
        "native_irq": hex(struct.unpack_from("<H", rom, 0x7FEE)[0]),
        "emu_reset": hex(struct.unpack_from("<H", rom, 0x7FFC)[0]),
        "code_banks_summary": [],
    }
    # Heuristic: identify primary code banks (high density of JSR/JSL/RTS/RTL/REP/SEP)
    for b in range(n_banks):
        chunk = rom[b * 0x8000 : (b + 1) * 0x8000]
        ctrl_ops = sum(chunk.count(x) for x in (0x20, 0x22, 0x60, 0x6B, 0xC2, 0xE2, 0xA9, 0x8D))
        is_code = b < 0x10 or ctrl_ops > 2200
        vectors["code_banks_summary"].append({"bank": f"${b:02X}", "ctrl_ops": ctrl_ops, "disassembled": is_code})
        if is_code:
            lines = disassemble_bank(rom, b)
            (DISASM_DIR / f"bank_{b:02X}.asm").write_text("\n".join(lines), encoding="utf-8")
    (DISASM_DIR / "rom_vectors.json").write_text(json.dumps(vectors, indent=2), encoding="utf-8")
    n_dis = sum(1 for x in vectors["code_banks_summary"] if x["disassembled"])
    print(f"Disassembled {n_dis}/{n_banks} 65c816 LoROM banks into {DISASM_DIR}")


if __name__ == "__main__":
    map_live_wram()
    disassemble_rom()
