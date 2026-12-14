"""Complete WRAM field mapping (facing, stun/dizzy, rounds won, opponent ID, projectiles, RNG, game FSM)
+ locate 65c816 disassembly anchors for rules, AI, hitboxes, and motion parser."""

from __future__ import annotations

import json
import re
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
    SF2_START,
    SF2_UP,
    SnesOracle,
)

DISASM_DIR = PROJECT_ROOT / ".game_data" / "disasm"
PROBES_DIR = PROJECT_ROOT / ".game_data" / "probes"


def grep_disasm(patterns: list[str]) -> dict[str, list[str]]:
    res: dict[str, list[str]] = {p: [] for p in patterns}
    regexes = {p: re.compile(p, re.IGNORECASE) for p in patterns}
    for asm_path in sorted(DISASM_DIR.glob("bank_*.asm")):
        text = asm_path.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(text, 1):
            for p, rx in regexes.items():
                if len(res[p]) < 25 and rx.search(line):
                    res[p].append(f"{asm_path.name}:{idx}: {line}")
    return res


def probe_remaining_wram() -> dict[str, Any]:
    out: dict[str, Any] = {}
    with SnesOracle(render_video=False) as o:
        st0 = (PROBES_DIR / "r1_exact_start.state").read_bytes()
        o.load_state_bytes(st0)
        w0 = o.wram.copy()

        # 1. Check P1 & P2 full 0x200 struct comparison at Round 1 start (Ryu vs Blanka)
        # In SF2:WW SNES, character IDs are typically:
        # 0=Ryu, 1=E.Honda, 2=Blanka, 3=Guile, 4=Ken, 5=Chun-Li, 6=Zangief, 7=Dhalsim,
        # 8=M.Bison or Balrog, 9=Vega, 10=Sagat, 11=M.Bison (we will verify every ID 0..11!)
        # Find offsets where P1==0 and P2==2 (Blanka)!
        char_id_cands = []
        for off in range(0x200):
            if w0[0x0C00 + off] == 0 and w0[0x0E00 + off] == 2:
                char_id_cands.append((f"+0x{off:03X}", hex(0x7E0C00 + off), hex(0x7E0E00 + off)))
        print("Char ID (P1=0, P2=2) struct offsets:", char_id_cands)
        out["char_id_cands"] = char_id_cands

        # 2. Find facing byte: jump over Blanka (hold UP+RIGHT until P1 X > P2 X!)
        o.load_state_bytes(st0)
        facing_trace = []
        for f in range(120):
            o.step(SF2_UP | SF2_RIGHT if f < 40 else 0, frames=1)
            x1 = o.u16(0x7E0C07)
            x2 = o.u16(0x7E0E07)
            if x1 > x2 + 20 and o.u16(0x7E0C0A) == 192:
                w_crossed = o.wram.copy()
                # Find bytes in 0x0C00..0x0DFF that flipped 0<->1 (or 0<->0x80 or 0<->2) while P2 flipped opposite!
                flips = []
                for off in range(0x200):
                    a0, a1 = int(w0[0x0C00 + off]), int(w_crossed[0x0C00 + off])
                    b0, b1 = int(w0[0x0E00 + off]), int(w_crossed[0x0E00 + off])
                    if a0 != a1 and b0 != b1 and a0 == b1 and b0 == a1:
                        flips.append((f"+0x{off:03X}", a0, a1, b0, b1))
                print(f"Crossed over at f={f} (x1={x1}, x2={x2}), exact symmetric facing flips:", flips)
                out["facing_flips"] = flips
                break

        # 3. Find projectile slot struct (scan ALL of 0x7E0000..0x7E3000 while Hadouken flies!)
        o.load_state_bytes(st0)
        o.step(SF2_DOWN, frames=2)
        o.step(SF2_DOWN | SF2_RIGHT, frames=2)
        o.step(SF2_RIGHT | SF2_LP, frames=4)
        o.step(0, frames=12)
        wh1 = o.wram.copy()
        o.step(0, frames=4)
        wh2 = o.wram.copy()
        o.step(0, frames=4)
        wh3 = o.wram.copy()
        # Look for a u16 X position that increases steadily by +8..+24 pixels per 4 frames!
        proj_x = []
        for i in range(0x0000, 0x3000):
            v1 = int(wh1[i]) | (int(wh1[i + 1]) << 8)
            v2 = int(wh2[i]) | (int(wh2[i + 1]) << 8)
            v3 = int(wh3[i]) | (int(wh3[i + 1]) << 8)
            d1 = v2 - v1
            d2 = v3 - v2
            if 4 <= d1 <= 24 and abs(d1 - d2) <= 2 and 150 <= v1 <= 450:
                proj_x.append((hex(0x7E0000 + i), v1, v2, v3, d1))
        print("Hadouken projectile X u16 (f+12, +16, +20):", proj_x)
        out["proj_x"] = proj_x

        # 4. Find stun / dizzy accumulator & rounds won!
        # Let Ryu get hit repeatedly by Blanka, track bytes in 0x0C00..0x0DFF that increase on each HP drop!
        o.load_state_bytes(st0)
        hp_prev = o.u8(0x7E0C2B)
        hit_snaps = [o.wram[0x0C00:0x0E00].copy()]
        for f in range(600):
            o.step(0, frames=1)
            hp_now = o.u8(0x7E0C2B)
            if hp_now < hp_prev:
                hit_snaps.append(o.wram[0x0C00:0x0E00].copy())
                hp_prev = hp_now
                if len(hit_snaps) >= 5:
                    break
        stun_cands = []
        if len(hit_snaps) >= 4:
            for off in range(0x200):
                vals = [int(s[off]) for s in hit_snaps]
                if vals[0] == 0 and vals[1] > 0 and vals[2] > vals[1] and vals[3] >= vals[2]:
                    stun_cands.append((f"+0x{off:03X} ({hex(0x7E0C00 + off)})", vals))
        print("Stun/dizzy accumulator candidates:", stun_cands)
        out["stun_cands"] = stun_cands

        # 5. Let Blanka win Round 1 -> find P2 rounds won byte & round-end / next-round state!
        o.load_state_bytes(st0)
        w_r1 = o.wram.copy()
        for f in range(1800):
            o.step(0, frames=1)
            if o.u8(0x7E0C2B) == 0 or o.u8(0x7E0C2B) == 255:
                # Wait for KO -> Round 2 start (HP returns to 176)
                ko_frame = f
                for g in range(500):
                    o.step(0, frames=1)
                    if o.u8(0x7E0C2B) == 176 and o.u8(0x7E0E2B) == 176 and g > 60:
                        w_r2 = o.wram.copy()
                        rwin_cands = [
                            (hex(0x7E0000 + i), int(w_r1[i]), int(w_r2[i]))
                            for i in range(0x2000)
                            if w_r1[i] == 0 and w_r2[i] == 1
                        ]
                        print(f"KO at +{ko_frame}f, R2 start +{g}f. Bytes 0->1 (rounds won / round idx):", rwin_cands[:30])
                        out["r1_to_r2_0_to_1"] = rwin_cands[:40]
                        break
                break

        # 6. Measure exact frame data of Ryu's standing normals & specials (startup, active, recovery, damage)
        # Check P1+0x03 (state), P1+0x49 (move id), P1+0x1A..1B (anim ptr), P1+0xB1 (strength) over 60 frames!
        ryu_traces = {}
        for name, seq in [
            ("stand_lp", [(SF2_LP, 2)]),
            ("stand_mp", [(SF2_MP, 2)]),
            ("stand_hp", [(SF2_HP, 2)]),
            ("stand_lk", [(SF2_LK, 2)]),
            ("stand_mk", [(SF2_MK, 2)]),
            ("stand_hk", [(SF2_HK, 2)]),
            ("crouch_lp", [(SF2_DOWN | SF2_LP, 2), (SF2_DOWN, 20)]),
            ("crouch_mp", [(SF2_DOWN | SF2_MP, 2), (SF2_DOWN, 25)]),
            ("crouch_hp", [(SF2_DOWN | SF2_HP, 2), (SF2_DOWN, 35)]),
            ("crouch_lk", [(SF2_DOWN | SF2_LK, 2), (SF2_DOWN, 20)]),
            ("crouch_mk", [(SF2_DOWN | SF2_MK, 2), (SF2_DOWN, 28)]),
            ("crouch_hk", [(SF2_DOWN | SF2_HK, 2), (SF2_DOWN, 42)]),
            ("hadouken_lp", [(SF2_DOWN, 2), (SF2_DOWN | SF2_RIGHT, 2), (SF2_RIGHT | SF2_LP, 2)]),
            ("hadouken_hp", [(SF2_DOWN, 2), (SF2_DOWN | SF2_RIGHT, 2), (SF2_RIGHT | SF2_HP, 2)]),
            ("shoryuken_lp", [(SF2_RIGHT, 2), (SF2_DOWN, 2), (SF2_DOWN | SF2_RIGHT | SF2_LP, 2)]),
            ("shoryuken_hp", [(SF2_RIGHT, 2), (SF2_DOWN, 2), (SF2_DOWN | SF2_RIGHT | SF2_HP, 2)]),
            ("tatsu_lk", [(SF2_DOWN, 2), (SF2_DOWN | SF2_LEFT, 2), (SF2_LEFT | SF2_LK, 2)]),
            ("tatsu_hk", [(SF2_DOWN, 2), (SF2_DOWN | SF2_LEFT, 2), (SF2_LEFT | SF2_HK, 2)]),
        ]:
            o.load_state_bytes(st0)
            # Run sequence + up to 65 idle/crouch frames, recording when P1+0x03 enters/exits attack (10 or 12)
            atk_start = None
            atk_end = None
            max_y_delta = 0
            x_delta = 0
            x0 = o.u16(0x7E0C07)
            y0 = o.u16(0x7E0C0A)
            states = []
            frame_idx = 0
            for btn, cnt in seq:
                for _ in range(cnt):
                    o.step(btn, frames=1)
                    st_b = o.u8(0x7E0C03)
                    states.append((frame_idx, st_b, o.u8(0x7E0C49), o.u8(0x7E0CB1), o.u16(0x7E0C07) - x0, y0 - o.u16(0x7E0C0A)))
                    if st_b in (10, 12) and atk_start is None:
                        atk_start = frame_idx
                    frame_idx += 1
            for _ in range(70):
                o.step(0, frames=1)
                st_b = o.u8(0x7E0C03)
                dy = y0 - o.u16(0x7E0C0A)
                dx = o.u16(0x7E0C07) - x0
                if dy > max_y_delta:
                    max_y_delta = dy
                x_delta = dx
                if st_b in (10, 12) and atk_start is None:
                    atk_start = frame_idx
                if atk_start is not None and st_b not in (10, 12) and atk_end is None:
                    atk_end = frame_idx
                    break
                frame_idx += 1
            ryu_traces[name] = {
                "atk_start": atk_start,
                "atk_end": atk_end,
                "total_atk_frames": (atk_end - atk_start) if (atk_start is not None and atk_end is not None) else None,
                "max_y_delta": max_y_delta,
                "x_delta": x_delta,
            }
        print("Ryu live move frame durations:", json.dumps(ryu_traces, indent=2))
        out["ryu_live_move_frames"] = ryu_traces

    # 7. Grep disassembly for key WRAM hooks ($7F7F50, $0C2B, $0E2B, $1AC8, $0C03, $0C07, $0C0A)
    out["disasm_refs"] = grep_disasm([
        r"\$7F7F50",
        r"\$0C2B|\$0E2B",
        r"\$1AC8",
        r"\$0C07|\$0E07",
        r"\$0C03|\$0E03",
        r"\$0C00|\$0E00",
    ])
    (PROJECT_ROOT / ".game_data" / "wram_complete.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    probe_remaining_wram()
