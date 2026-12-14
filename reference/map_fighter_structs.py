"""Precision WRAM mapper for P1/P2 fighter structs, projectiles, match FSM, and all 12 opponents."""

from __future__ import annotations

import json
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

PROBES_DIR = PROJECT_ROOT / ".game_data" / "probes"


def main() -> None:
    out: dict[str, Any] = {}
    with SnesOracle(render_video=False) as o:
        state0 = (PROBES_DIR / "r1_exact_start.state").read_bytes()
        o.load_state_bytes(state0)
        w0 = o.wram.copy()

        # 1. Find twin HP bytes (both P1 and P2 full HP = 0xB0 = 176 or 0x90 = 144) across 0x7E0A00..0x7E1FFF
        for val in (176, 144, 175, 177):
            locs = [hex(0x7E0000 + i) for i in range(0x0A00, 0x2000) if w0[i] == val]
            if locs:
                print(f"WRAM 0x7E0A00..0x7E1FFF == {val} ({hex(val)}):", locs[:30])
                out[f"wram_eq_{val}"] = locs

        # 2. Find ALL u16 pairs in 0x0A00..0x1FFF that change symmetrically when walking right vs left
        o.load_state_bytes(state0)
        o.step(SF2_RIGHT, frames=12)
        wr = o.wram.copy()
        o.load_state_bytes(state0)
        o.step(SF2_LEFT, frames=12)
        wl = o.wram.copy()
        x_locs = []
        for i in range(0x0A00, 0x2000):
            v0 = int(w0[i]) | (int(w0[i + 1]) << 8)
            vr = int(wr[i]) | (int(wr[i + 1]) << 8)
            vl = int(wl[i]) | (int(wl[i + 1]) << 8)
            if 5 < (vr - v0) < 80 and 5 < (v0 - vl) < 80:
                x_locs.append((hex(0x7E0000 + i), v0, vr, vl))
        print("P1 X u16 in 0x7E0A00..0x7E1FFF:", x_locs)
        out["p1_x"] = x_locs

        # 3. Jump UP 12f -> find P1 Y in 0x0A00..0x1FFF
        o.load_state_bytes(state0)
        o.step(0, frames=12)
        wi = o.wram.copy()
        o.load_state_bytes(state0)
        o.step(SF2_UP, frames=12)
        wu = o.wram.copy()
        y_locs = []
        for i in range(0x0A00, 0x2000):
            v0 = int(wi[i]) | (int(wi[i + 1]) << 8)
            vu = int(wu[i]) | (int(wu[i + 1]) << 8)
            if 10 < abs(vu - v0) < 120 and v0 < 512 and vu < 512:
                y_locs.append((hex(0x7E0000 + i), v0, vu))
        print("P1 Y u16 in 0x7E0A00..0x7E1FFF:", y_locs)
        out["p1_y"] = y_locs

        # 4. Find EXACT HP by letting Ryu get hit by Blanka (compare w0 vs 300 frames later)
        o.load_state_bytes(state0)
        o.step(0, frames=300)
        wh = o.wram.copy()
        hp_drop = [
            (hex(0x7E0000 + i), int(w0[i]), int(wh[i]))
            for i in range(0x0A00, 0x2000)
            if w0[i] in (176, 144) and 1 <= wh[i] < w0[i]
        ]
        print("Confirmed HP drop (0x7E0A00..0x7E1FFF):", hp_drop)
        out["hp_drop_confirmed"] = hp_drop

        # 5. Find P2 HP by hitting Blanka with Hadoukens!
        o.load_state_bytes(state0)
        for _ in range(3):
            o.step(SF2_DOWN, frames=2)
            o.step(SF2_DOWN | SF2_RIGHT, frames=2)
            o.step(SF2_RIGHT | SF2_LP, frames=4)
            o.step(0, frames=40)
        w_p2hit = o.wram.copy()
        p2_hp_drop = [
            (hex(0x7E0000 + i), int(w0[i]), int(w_p2hit[i]))
            for i in range(0x0A00, 0x2000)
            if w0[i] in (176, 144) and 1 <= w_p2hit[i] < w0[i]
        ]
        print("Confirmed P2 HP drop after Hadoukens:", p2_hp_drop)
        out["p2_hp_drop_confirmed"] = p2_hp_drop

        # 6. Compare P1 struct around confirmed P1 base (likely 0x7E0B00..0x7E0CFF or 0x7E0C00..0x7E0DFF)
        # Check diffs for LP, MP, HP, LK, MK, HK, Crouch, Hadouken, Shoryuken, Tatsumaki!
        moves = {
            "lp": [(SF2_LP, 4)],
            "mp": [(SF2_MP, 4)],
            "hp": [(SF2_HP, 4)],
            "lk": [(SF2_LK, 4)],
            "mk": [(SF2_MK, 4)],
            "hk": [(SF2_HK, 4)],
            "crouch": [(SF2_DOWN, 6)],
            "crouch_hk": [(SF2_DOWN | SF2_HK, 6)],
            "hadouken": [(SF2_DOWN, 2), (SF2_DOWN | SF2_RIGHT, 2), (SF2_RIGHT | SF2_LP, 4), (0, 8)],
            "shoryuken": [(SF2_RIGHT, 2), (SF2_DOWN, 2), (SF2_DOWN | SF2_RIGHT | SF2_HP, 4), (0, 6)],
            "tatsu": [(SF2_DOWN, 2), (SF2_DOWN | SF2_LEFT, 2), (SF2_LEFT | SF2_HK, 4), (0, 6)],
        }
        move_dumps: dict[str, Any] = {}
        # Find base stride between P1 HP and P2 HP!
        p1_base = 0x0B00
        p2_base = 0x0D00
        if hp_drop and p2_hp_drop:
            a1 = int(hp_drop[0][0], 16) - 0x7E0000
            a2 = int(p2_hp_drop[0][0], 16) - 0x7E0000
            stride = a2 - a1
            print(f"Detected P1/P2 HP at 0x7E{a1:04X} / 0x7E{a2:04X}, stride = 0x{stride:X}")
            p1_base = a1 & ~0xFF
            p2_base = a2 & ~0xFF
            out["p1_base_approx"] = hex(0x7E0000 + p1_base)
            out["p2_base_approx"] = hex(0x7E0000 + p2_base)
            out["stride"] = hex(stride)

        # Dump raw 0x200 bytes around p1_base and p2_base at idle
        out["p1_block_idle"] = {f"+0x{i:03X} ({hex(0x7E0000 + p1_base + i)})": int(w0[p1_base + i]) for i in range(0x200) if w0[p1_base + i] != 0}
        out["p2_block_idle"] = {f"+0x{i:03X} ({hex(0x7E0000 + p2_base + i)})": int(w0[p2_base + i]) for i in range(0x200) if w0[p2_base + i] != 0}

        for mname, seq in moves.items():
            o.load_state_bytes(state0)
            for btn, f in seq:
                o.step(btn, frames=f)
            wm = o.wram.copy()
            # Diff against idle at same total frame count
            tot = sum(f for _, f in seq)
            o.load_state_bytes(state0)
            o.step(0, frames=tot)
            wi_m = o.wram.copy()
            diffs = [
                (f"0x7E{p1_base + i:04X}", int(wi_m[p1_base + i]), int(wm[p1_base + i]))
                for i in range(0x200)
                if wi_m[p1_base + i] != wm[p1_base + i]
            ]
            move_dumps[mname] = diffs[:30]
        out["move_diffs"] = move_dumps
        print("Move diffs LP:", move_dumps["lp"][:12])
        print("Move diffs HP:", move_dumps["hp"][:12])
        print("Move diffs Hadouken:", move_dumps["hadouken"][:12])
        print("Move diffs Shoryuken:", move_dumps["shoryuken"][:12])

        # 7. Check projectile region (0x7E0F00..0x7E1500) during Hadouken vs idle!
        o.load_state_bytes(state0)
        o.step(SF2_DOWN, frames=2)
        o.step(SF2_DOWN | SF2_RIGHT, frames=2)
        o.step(SF2_RIGHT | SF2_LP, frames=4)
        o.step(0, frames=14)
        wh1 = o.wram.copy()
        o.step(0, frames=6)
        wh2 = o.wram.copy()
        o.load_state_bytes(state0)
        o.step(0, frames=22)
        wi1 = o.wram.copy()
        proj_diffs = [
            (f"0x7E{i:04X}", int(wi1[i]), int(wh1[i]), int(wh2[i]))
            for i in range(0x0E00, 0x1600)
            if wi1[i] != wh1[i] and wh1[i] != wh2[i]
        ]
        print("Active projectile changing bytes (idle, hado+14f, hado+20f):", proj_diffs[:25])
        out["projectile_bytes"] = proj_diffs[:50]

    (PROJECT_ROOT / ".game_data" / "wram_structs.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
