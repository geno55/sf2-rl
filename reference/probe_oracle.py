"""Probe cold-boot sequence, Options -> Difficulty 7 (8 stars), Ryu select, and live WRAM layout."""

from __future__ import annotations

import sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference.snes_oracle import (
    PROJECT_ROOT,
    SF2_DOWN,
    SF2_LEFT,
    SF2_LP,
    SF2_RIGHT,
    SF2_START,
    SF2_UP,
    SnesOracle,
)

OUT = PROJECT_ROOT / ".game_data" / "probes"
OUT.mkdir(parents=True, exist_ok=True)


def save_png(oracle: SnesOracle, name: str) -> None:
    try:
        Image.fromarray(oracle.render_rgb()).save(OUT / f"{name}.png")
    except RuntimeError as e:
        print(f"  [skip {name}: {e}]")


def main() -> None:
    with SnesOracle(render_video=True) as o:
        # 1. Watch boot sequence up to title screen
        for f in range(0, 720, 60):
            o.step(0, frames=60)
            save_png(o, f"boot_{o.frame:04d}")
        print(f"Booted to frame {o.frame}, ram_hash={o.ram_hash()}")

        # Press START at title screen
        o.step(SF2_START, frames=4)
        o.step(0, frames=90)
        save_png(o, f"after_start_{o.frame:04d}")

        # Try pressing DOWN to highlight OPTIONS (SF2:WW title menu: GAME START / VS BATTLE / OPTION)
        wram_before_down = o.wram.copy()
        o.step(SF2_DOWN, frames=4)
        o.step(0, frames=20)
        save_png(o, f"down1_{o.frame:04d}")
        diffs1 = [i for i in range(0x2000) if o.wram[i] != wram_before_down[i]]
        print("Down1 WRAM diffs (low 8KB):", [(hex(0x7E0000 + i), int(wram_before_down[i]), int(o.wram[i])) for i in diffs1[:20]])

        o.step(SF2_DOWN, frames=4)
        o.step(0, frames=20)
        save_png(o, f"down2_{o.frame:04d}")

        # Press START to enter OPTION menu
        o.step(SF2_START, frames=4)
        o.step(0, frames=60)
        save_png(o, f"option_screen_{o.frame:04d}")

        # Capture WRAM before pressing RIGHT on difficulty (first item in OPTION menu is usually LEVEL / DIFFICULTY!)
        wram_opt0 = o.wram.copy()
        for k in range(5):
            o.step(SF2_RIGHT, frames=4)
            o.step(0, frames=15)
        save_png(o, f"option_right5_{o.frame:04d}")
        diffs_opt = [i for i in range(0x2000) if o.wram[i] != wram_opt0[i]]
        print("Option RIGHT x5 diffs (low 8KB):", [(hex(0x7E0000 + i), int(wram_opt0[i]), int(o.wram[i])) for i in diffs_opt[:30]])


if __name__ == "__main__":
    main()
