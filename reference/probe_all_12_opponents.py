"""Probe all 12 SF2:WW SNES opponents (IDs 0..11) on Difficulty 7 via snes9x_libretro.dll.

Discovers exact character ID -> name mapping, stage bounds, walk/jump physics,
and captures clean Level-7 Round-1 oracle save states into `.game_data/oracle_states/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference.snes_oracle import (
    PROJECT_ROOT,
    SF2_DOWN,
    SF2_LEFT,
    SF2_LP,
    SF2_RIGHT,
    SF2_START,
    SnesOracle,
)

ORACLE_STATES = PROJECT_ROOT / ".game_data" / "oracle_states"
ORACLE_STATES.mkdir(parents=True, exist_ok=True)
PROBES_DIR = PROJECT_ROOT / ".game_data" / "probes"


def boot_and_select_ryu_with_delay(o: SnesOracle, extra_delay: int = 0) -> None:
    """Cold boot -> OPTION MODE -> Difficulty 7 -> GAME START -> Select RYU with optional RNG delay."""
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
    o.step(SF2_START, frames=4)
    o.step(0, frames=180)
    o.step(SF2_START, frames=4)
    o.step(0, frames=60)
    o.step(SF2_START, frames=4)
    o.step(0, frames=180 + extra_delay)
    o.step(SF2_LP, frames=4)


def wait_for_round1_control(o: SnesOracle, max_frames: int = 900) -> bytes:
    for _ in range(max_frames // 2):
        st = o.save_state_bytes()
        x0 = o.u16(0x7E0C07)
        if x0 > 100 and o.u8(0x7E0C2B) == 176 and o.u8(0x7E0E2B) == 176 and o.u8(0x7E1AC8) in (0x99, 0x98):
            o.step(SF2_RIGHT, frames=3)
            x1 = o.u16(0x7E0C07)
            o.load_state_bytes(st)
            if x1 > x0:
                return st
        o.step(0, frames=2)
    raise RuntimeError("Could not reach controllable Round 1 start")


def main() -> None:
    # 1. Probe stage bounds (walk all the way left and right on Ryu vs Ken VS state!)
    with SnesOracle(render_video=False) as o:
        vs_st = (PROBES_DIR / "vs_ryu_ken.state").read_bytes()
        o.load_state_bytes(vs_st)
        # Walk P1 left for 200 frames -> left wall
        o.step(SF2_LEFT, frames=200)
        x_left = o.u16(0x7E0C07)
        # Walk P2 right for 200 frames -> right wall
        o.load_state_bytes(vs_st)
        o.step(0, frames=200, p2=SF2_RIGHT)
        x_right = o.u16(0x7E0E07)
        # Measure Ryu exact forward & backward walk speed (px / 20 frames)
        o.load_state_bytes(vs_st)
        x0 = o.u16(0x7E0C07)
        o.step(SF2_RIGHT, frames=20)
        vx_fwd = (o.u16(0x7E0C07) - x0) / 20.0
        o.load_state_bytes(vs_st)
        o.step(SF2_LEFT, frames=20)
        vx_back = (x0 - o.u16(0x7E0C07)) / 20.0
        # Measure Ryu exact jump arc (frame by frame Y & X for UP, UP+RIGHT, UP+LEFT)
        jump_arcs = {}
        for jname, jbtn in [("neutral_jump", 0x10), ("fwd_jump", 0x10 | SF2_RIGHT), ("back_jump", 0x10 | SF2_LEFT)]:
            o.load_state_bytes(vs_st)
            x_s, y_s = o.u16(0x7E0C07), o.u16(0x7E0C0A)
            arc = []
            for f in range(60):
                o.step(jbtn if f < 4 else 0, frames=1)
                arc.append((f, o.u16(0x7E0C07) - x_s, y_s - o.u16(0x7E0C0A)))
                if f > 10 and o.u16(0x7E0C0A) == y_s:
                    break
            jump_arcs[jname] = {
                "air_frames": len(arc),
                "peak_dy": max(a[2] for a in arc),
                "total_dx": arc[-1][1],
                "samples": arc[::4],
            }
        # Measure pushbox min distance (walk P1 into P2 until X stops increasing)
        o.load_state_bytes(vs_st)
        o.step(SF2_RIGHT, frames=80)
        push_dx = o.u16(0x7E0E07) - o.u16(0x7E0C07)

        physics = {
            "stage_x_left": x_left,
            "stage_x_right": x_right,
            "stage_width": x_right - x_left,
            "ground_y": 192,
            "start_p1_x": x0,
            "start_p2_x": 304,
            "pushbox_min_dx": push_dx,
            "ryu_walk_fwd_px_per_f": vx_fwd,
            "ryu_walk_back_px_per_f": vx_back,
            "ryu_jump_arcs": jump_arcs,
        }
        print("Measured SF2 SNES stage & Ryu physics:", json.dumps(physics, indent=2))

    # 2. Discover World Warrior first-match opponents across different select-frame delays (RNG!)
    found_opps: dict[int, dict[str, Any]] = {}
    with SnesOracle(render_video=True) as o:
        for delay in [0, 3, 7, 11, 17, 23, 31, 41, 53, 67, 83, 97, 113, 131]:
            o.runner.hard_reset()
            o.core.lib.retro_set_controller_port_device(1, 1)
            boot_and_select_ryu_with_delay(o, extra_delay=delay)
            st = wait_for_round1_control(o)
            opp_id = o.u8(0x7E0ED1)
            if opp_id not in found_opps:
                o.save_state(ORACLE_STATES / f"opp_{opp_id:02d}_diff7.state")
                Image.fromarray(o.render_rgb()).save(ORACLE_STATES / f"opp_{opp_id:02d}_diff7.png")
                found_opps[opp_id] = {
                    "opp_id": opp_id,
                    "delay": delay,
                    "frame": o.frame,
                    "diff": o.u8(0x7F7F50),
                    "p1_x": o.u16(0x7E0C07),
                    "p2_x": o.u16(0x7E0E07),
                    "p1_hp": o.u8(0x7E0C2B),
                    "p2_hp": o.u8(0x7E0E2B),
                }
                print(f"Captured World Warrior opp_id={opp_id} at delay={delay}, frame={o.frame}")
            if len(found_opps) >= 8:
                break

    out = {"physics": physics, "captured_world_warriors": found_opps}
    (PROJECT_ROOT / ".game_data" / "physics_and_opponents.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(f"Captured {len(found_opps)}/8 World Warriors via pure cold-boot RNG delays.")


if __name__ == "__main__":
    main()
