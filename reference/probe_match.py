"""Find exact menu state transitions, enter Round 1 as Ryu on Difficulty 7, and map combat WRAM."""

from __future__ import annotations

import sys
from pathlib import Path
from PIL import Image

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

OUT = PROJECT_ROOT / ".game_data" / "probes"
OUT.mkdir(parents=True, exist_ok=True)


def save_png(oracle: SnesOracle, name: str) -> None:
    Image.fromarray(oracle.render_rgb()).save(OUT / f"{name}.png")


def main() -> None:
    with SnesOracle(render_video=True) as o:
        # 1. Boot -> Title -> OPTION MODE -> Difficulty 7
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

        # Exit OPTION MODE -> mosaic back to title screen
        o.step(SF2_START, frames=4)
        o.step(0, frames=180)
        # Skip mosaic -> opens GAME START / V.S. BATTLE / OPTION MODE menu
        o.step(SF2_START, frames=4)
        o.step(0, frames=60)
        # Pick GAME START -> PLAYER SELECT
        o.step(SF2_START, frames=4)
        o.step(0, frames=180)
        save_png(o, "s2_char_sel")

        # Select Ryu with LP (Y) — standard SF2 character select!
        o.step(SF2_LP, frames=4)
        o.step(0, frames=180)
        save_png(o, "s3_after_ryu_lp")

        # Step through map/VS/Round 1/Fight!
        for i in range(1, 14):
            o.step(0, frames=60)
            if i in (4, 8, 11, 13):
                save_png(o, f"s4_f{o.frame:04d}")
        print(f"At frame {o.frame}, diff={o.u8(0x7F7F50)}")

        # Save state and probe combat WRAM
        st = o.save_state_bytes()
        o.save_state(OUT / "r1_fight.state")

        w0 = o.wram.copy()
        # Check HP = 176 (0xB0) across entire 128KB WRAM
        hp_all = [hex(0x7E0000 + i) for i in range(0x10000) if w0[i] == 176]
        print("WRAM 7E0000-7EFFFF bytes == 176 (0xB0):", hp_all[:40])

        # Walk right 20f vs walk left 20f across low 8KB
        o.load_state_bytes(st)
        o.step(SF2_RIGHT, frames=20)
        wr = o.wram.copy()
        save_png(o, "s5_walk_right")
        o.load_state_bytes(st)
        o.step(SF2_LEFT, frames=20)
        wl = o.wram.copy()
        x_cands = [
            (hex(0x7E0000 + i), int(w0[i]), int(wr[i]), int(wl[i]))
            for i in range(0x4000)
            if int(wr[i]) > int(w0[i]) + 10 and int(wl[i]) < int(w0[i]) - 10
        ]
        print("P1 X candidates:", x_cands[:20])

        # Jump up 15f
        o.load_state_bytes(st)
        o.step(SF2_UP, frames=15)
        wu = o.wram.copy()
        save_png(o, "s6_jump")
        y_cands = [
            (hex(0x7E0000 + i), int(w0[i]), int(wu[i]))
            for i in range(0x2000)
            if 15 <= abs(int(wu[i]) - int(w0[i])) <= 120
        ]
        print("P1 Y candidates:", y_cands[:25])

        # Timer wait 180f
        o.load_state_bytes(st)
        o.step(0, frames=180)
        wt = o.wram.copy()
        t_cands = [
            (hex(0x7E0000 + i), hex(int(w0[i])), hex(int(wt[i])))
            for i in range(0x2000)
            if w0[i] in (0x99, 0x98, 0x97, 99, 98, 97) and 1 <= int(w0[i]) - int(wt[i]) <= 6
        ]
        print("Timer candidates:", t_cands[:20])

        # Throw Hadouken (D:2, D+R:2, R+LP:4)
        o.load_state_bytes(st)
        o.step(SF2_DOWN, frames=2)
        o.step(SF2_DOWN | SF2_RIGHT, frames=2)
        o.step(SF2_RIGHT | SF2_LP, frames=4)
        o.step(0, frames=14)
        save_png(o, "s7_hadouken")


if __name__ == "__main__":
    main()
