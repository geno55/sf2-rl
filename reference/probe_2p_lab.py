"""2P VS-mode lab probe on snes9x_libretro.dll to measure clean undisturbed WRAM offsets & Ryu frame/damage data."""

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


def boot_vs_ryu_vs_ryu(o: SnesOracle) -> bytes:
    """Boot directly into V.S. BATTLE -> Ryu (P1) vs Ryu (P2), returning exact Round 1 controllable state."""
    o.step(0, frames=720)
    o.step(SF2_START, frames=4)
    o.step(0, frames=90)
    # Move down once to V.S. BATTLE
    o.step(SF2_DOWN, frames=4)
    o.step(0, frames=15)
    o.step(SF2_START, frames=4)
    o.step(0, frames=180)
    # Select Ryu for P1 (LP) and P2's default (Ken/Guile) with P2 LP, then confirm stage (LP)!
    o.step(SF2_LP, frames=6)
    o.step(0, frames=30)
    o.step(0, frames=6, p2=SF2_LP)
    o.step(0, frames=60)
    o.step(SF2_LP, frames=6)
    o.step(0, frames=60)
    o.step(SF2_START, frames=6)
    # Wait until Round 1 is controllable (timer==0x99, x0>0, and holding RIGHT moves P1 X at 0x7E0C07)
    for _ in range(900):
        st = o.save_state_bytes()
        x0 = o.u16(0x7E0C07)
        if x0 > 100 and o.u8(0x7E0C2B) == 176 and o.u8(0x7E0E2B) == 176 and o.u8(0x7E1AC8) in (0x99, 0x98):
            o.step(SF2_RIGHT, frames=3)
            x1 = o.u16(0x7E0C07)
            o.load_state_bytes(st)
            if x1 > x0:
                return st
        o.step(0, frames=2)
    raise RuntimeError("Could not reach VS Round 1 controllable start")


def main() -> None:
    report: dict[str, Any] = {}
    with SnesOracle(render_video=False) as o:
        st0 = boot_vs_ryu_vs_ryu(o)
        o.save_state(PROBES_DIR / "vs_ryu_ken.state")
        w0 = o.wram.copy()
        print(
            f"VS Round 1 start: frame={o.frame}, "
            f"P1=({o.u16(0x7E0C07)},{o.u16(0x7E0C0A)},hp={o.u8(0x7E0C2B)}), "
            f"P2=({o.u16(0x7E0E07)},{o.u16(0x7E0E0A)},hp={o.u8(0x7E0E2B)}), "
            f"timer={o.u8(0x7E1AC8):#x}"
        )

        # 1. Exact character ID offset: P1=Ryu(0), P2=Ken(4)
        char_offs = [
            f"+0x{off:03X}"
            for off in range(0x200)
            if w0[0x0C00 + off] == 0 and w0[0x0E00 + off] == 4
        ]
        print("Exact Char ID offset (Ryu=0, Ken=4):", char_offs)
        report["char_id_offsets"] = char_offs

        # 2. Exact facing flip: walk P1 close to P2 and jump over P2
        o.load_state_bytes(st0)
        o.step(SF2_RIGHT, frames=30)
        o.step(SF2_UP | SF2_RIGHT, frames=45)
        o.step(0, frames=20)
        wc = o.wram.copy()
        flips = []
        for off in range(0x200):
            a0, a1 = int(w0[0x0C00 + off]), int(wc[0x0C00 + off])
            b0, b1 = int(w0[0x0E00 + off]), int(wc[0x0E00 + off])
            if a0 != a1 and b0 != b1 and a0 == b1 and b0 == a1 and (a0, a1) in ((0, 1), (1, 0), (0, 2), (2, 0), (0, 0x40), (0x40, 0), (0, 0x80), (0x80, 0)):
                flips.append((f"+0x{off:03X}", a0, a1))
        print(f"Facing flip after jumpover (x1={o.u16(0x7E0C07)}, x2={o.u16(0x7E0E07)}):", flips)
        report["facing_offsets"] = flips

        # 3. Exact projectile slot scan (throw LP/MP/HP Hadouken from far range, track every 5 frames!)
        for pname, pbtn in [("hadouken_lp", SF2_LP), ("hadouken_mp", SF2_MP), ("hadouken_hp", SF2_HP)]:
            o.load_state_bytes(st0)
            o.step(SF2_LEFT, frames=40)  # back up to give plenty of flight distance
            o.step(SF2_DOWN, frames=2)
            o.step(SF2_DOWN | SF2_RIGHT, frames=2)
            o.step(SF2_RIGHT | pbtn, frames=3)
            # Track active frames & scan 0x0000..0x2000 for projectile X
            w_pre = o.wram.copy()
            o.step(0, frames=15)
            wp1 = o.wram.copy()
            o.step(0, frames=5)
            wp2 = o.wram.copy()
            o.step(0, frames=5)
            wp3 = o.wram.copy()
            cands = []
            for i in range(0x0000, 0x2000):
                v1 = int(wp1[i]) | (int(wp1[i + 1]) << 8)
                v2 = int(wp2[i]) | (int(wp2[i + 1]) << 8)
                v3 = int(wp3[i]) | (int(wp3[i + 1]) << 8)
                d1, d2 = v2 - v1, v3 - v2
                if 5 <= d1 <= 35 and abs(d1 - d2) <= 2 and 100 <= v1 <= 480:
                    cands.append((hex(0x7E0000 + i), v1, v2, v3, d1 / 5.0))
            print(f"{pname} projectile X u16 (px/frame):", cands[:10])
            report[f"{pname}_proj"] = cands[:10]

        # 4. Measure undisturbed Ryu damage, chip damage, stun/dizzy, hitstun, blockstun, and total frames!
        def measure_move(name: str, seq: list[tuple[int, int]], walk_in: int = 0, p2_block: int = 0) -> dict[str, Any]:
            o.load_state_bytes(st0)
            if walk_in > 0:
                o.step(SF2_RIGHT, frames=walk_in)
            hp2_before = o.u8(0x7E0E2B)
            x1_0 = o.u16(0x7E0C07)
            x2_0 = o.u16(0x7E0E07)
            hit_frame = None
            atk_start = None
            atk_end = None
            p2_hit_start = None
            p2_hit_end = None
            t = 0
            for btn, cnt in seq:
                for _ in range(cnt):
                    o.step(btn, frames=1, p2=p2_block)
                    s1 = o.u8(0x7E0C03)
                    s2 = o.u8(0x7E0E03)
                    if s1 in (10, 12) and atk_start is None:
                        atk_start = t
                    if o.u8(0x7E0E2B) < hp2_before and hit_frame is None:
                        hit_frame = t
                    if s2 not in (0, 2, 4) and p2_hit_start is None and hit_frame is not None:
                        p2_hit_start = t
                    t += 1
            for _ in range(90):
                o.step(0, frames=1, p2=p2_block)
                s1 = o.u8(0x7E0C03)
                s2 = o.u8(0x7E0E03)
                if s1 in (10, 12) and atk_start is None:
                    atk_start = t
                if atk_start is not None and s1 not in (10, 12) and atk_end is None:
                    atk_end = t
                if o.u8(0x7E0E2B) < hp2_before and hit_frame is None:
                    hit_frame = t
                if s2 in (14, 16, 18, 20, 22, 24, 6, 8) and p2_hit_start is None and t >= (atk_start or 0):
                    p2_hit_start = t
                if p2_hit_start is not None and s2 in (0, 2, 4) and p2_hit_end is None:
                    p2_hit_end = t
                t += 1
            return {
                "dmg": hp2_before - o.u8(0x7E0E2B),
                "atk_start": atk_start,
                "hit_frame": hit_frame,
                "atk_end": atk_end,
                "total_frames": (atk_end - atk_start) if (atk_start is not None and atk_end is not None) else None,
                "p2_state_on_hit": None,
                "x1_dx": o.u16(0x7E0C07) - x1_0,
                "x2_dx": o.u16(0x7E0E07) - x2_0,
            }

        # Check exact hit distance (walk in 45f gets close range!)
        o.load_state_bytes(st0)
        o.step(SF2_RIGHT, frames=45)
        print(f"After walk_in=45: x1={o.u16(0x7E0C07)}, x2={o.u16(0x7E0E07)}, dx={o.u16(0x7E0E07)-o.u16(0x7E0C07)}")

        ryu_moves = {
            "stand_lp_far": ([(SF2_LP, 2)], 25),
            "stand_mp_far": ([(SF2_MP, 2)], 25),
            "stand_hp_far": ([(SF2_HP, 2)], 25),
            "stand_lk_far": ([(SF2_LK, 2)], 25),
            "stand_mk_far": ([(SF2_MK, 2)], 25),
            "stand_hk_far": ([(SF2_HK, 2)], 25),
            "crouch_lp": ([(SF2_DOWN | SF2_LP, 2)], 35),
            "crouch_mp": ([(SF2_DOWN | SF2_MP, 2)], 35),
            "crouch_hp": ([(SF2_DOWN | SF2_HP, 2)], 35),
            "crouch_lk": ([(SF2_DOWN | SF2_LK, 2)], 35),
            "crouch_mk": ([(SF2_DOWN | SF2_MK, 2)], 30),
            "crouch_hk": ([(SF2_DOWN | SF2_HK, 2)], 30),
            "hadouken_lp": ([(SF2_DOWN, 2), (SF2_DOWN | SF2_RIGHT, 2), (SF2_RIGHT | SF2_LP, 2)], 0),
            "hadouken_mp": ([(SF2_DOWN, 2), (SF2_DOWN | SF2_RIGHT, 2), (SF2_RIGHT | SF2_MP, 2)], 0),
            "hadouken_hp": ([(SF2_DOWN, 2), (SF2_DOWN | SF2_RIGHT, 2), (SF2_RIGHT | SF2_HP, 2)], 0),
            "shoryuken_lp": ([(SF2_RIGHT, 2), (SF2_DOWN, 2), (SF2_DOWN | SF2_RIGHT | SF2_LP, 2)], 40),
            "shoryuken_hp": ([(SF2_RIGHT, 2), (SF2_DOWN, 2), (SF2_DOWN | SF2_RIGHT | SF2_HP, 2)], 40),
            "tatsu_lk": ([(SF2_DOWN, 2), (SF2_DOWN | SF2_LEFT, 2), (SF2_LEFT | SF2_LK, 2)], 25),
            "tatsu_hk": ([(SF2_DOWN, 2), (SF2_DOWN | SF2_LEFT, 2), (SF2_LEFT | SF2_HK, 2)], 10),
            "throw_hp": ([(SF2_RIGHT | SF2_HP, 2)], 60),
        }
        lab_moves: dict[str, Any] = {}
        for mname, (seq, wi) in ryu_moves.items():
            hit_res = measure_move(mname, seq, walk_in=wi, p2_block=0)
            blk_res = measure_move(mname, seq, walk_in=wi, p2_block=SF2_RIGHT)  # P2 faces left -> RIGHT is back/block!
            lab_moves[mname] = {"hit": hit_res, "stand_block": blk_res}
        report["ryu_lab_moves"] = lab_moves
        for k, v in lab_moves.items():
            h, b = v["hit"], v["stand_block"]
            print(f"  {k:<15}: dmg={h['dmg']:>2} (chip={b['dmg']:>2}) total={str(h['total_frames']):>4} hit_f={str(h['hit_frame']):>4} x2_dx={h['x2_dx']:>3}")

        # 5. Find exact stun/dizzy accumulator & P2 state codes on hit, block, knockdown, dizzy, KO, rounds won!
        o.load_state_bytes(st0)
        o.step(SF2_RIGHT, frames=55)
        snaps = [o.wram[0x0E00:0x1000].copy()]
        p2_states_seen = set()
        for k in range(5):
            o.step(SF2_HP, frames=2)
            for _ in range(30):
                o.step(0, frames=1)
                p2_states_seen.add((o.u8(0x7E0E03), o.u8(0x7E0E04), o.u8(0x7E0E05)))
            snaps.append(o.wram[0x0E00:0x1000].copy())
        stun_offs = []
        for off in range(0x200):
            vals = [int(s[off]) for s in snaps]
            if vals[0] == 0 and vals[1] > 0 and vals[2] > vals[1]:
                stun_offs.append((f"+0x{off:03X}", vals))
        print("Stun/dizzy candidates in P2 struct:", stun_offs[:15])
        print("P2 (state+03, +04, +05) values on hit/dizzy:", sorted(p2_states_seen)[:25])
        report["stun_offsets"] = stun_offs[:15]
        report["p2_hit_states"] = [list(x) for x in sorted(p2_states_seen)[:30]]

        # 6. Win Round 1 cleanly as P1 -> find P1 rounds won byte!
        o.load_state_bytes(st0)
        w_r1 = o.wram.copy()
        for _ in range(20):
            o.step(SF2_RIGHT, frames=10)
            o.step(SF2_DOWN | SF2_HK, frames=3)
            o.step(0, frames=55)
            if o.u8(0x7E0E2B) == 0 or o.u8(0x7E0E2B) > 176:
                break
        # Advance to Round 2 start
        for _ in range(400):
            o.step(0, frames=1)
            if o.u8(0x7E0C2B) == 176 and o.u8(0x7E0E2B) == 176 and o.u8(0x7E1AC8) == 0x99:
                w_r2 = o.wram.copy()
                p1_rw = [
                    hex(0x7E0000 + i)
                    for i in range(0x2000)
                    if w_r1[i] == 0 and w_r2[i] == 1
                ]
                print("P1 Round 1 win -> bytes 0->1:", p1_rw[:25])
                report["p1_round_win_bytes"] = p1_rw[:30]
                break

    (PROJECT_ROOT / ".game_data" / "lab_2p.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
