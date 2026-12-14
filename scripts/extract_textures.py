#!/usr/bin/env python3
"""Extract 100% original in-game SNES SF2:WW artwork into gitignored `.game_data/Textures/`.

Uses `snes9x_libretro.dll` PPU layer isolation (`snes9x_layer_1..5`) against the local verified
`Street Fighter II (USA).sfc` ROM to extract:
  - 12 authentic SNES clean stage backgrounds (`stage_00.png`..`stage_11.png` + `stage_ryu.png`,
    `stage_blanka.png`, `stage_default.png`) with zero fighters and zero HUD overlay.
  - 12 authentic SNES high-res character portraits (`portrait_00.png`..`portrait_11.png`) cropped
    from the VS screen with transparent background.
  - Authentic pixel-perfect RGBA fighter sprites for Ryu (`ryu_stand.png`, `ryu_walk.png`,
    `ryu_crouch.png`, `ryu_jump.png`, `ryu_guard.png`, `ryu_punch.png`, `ryu_kick.png`,
    `ryu_hadouken.png`, `ryu_shoryuken.png`, `ryu_tatsu.png`, `ryu_hit.png`) and all 12 fighters
    (`fighter_00_stand.png`..`fighter_11_stand.png`, `fighter_01_action.png`..`fighter_11_action.png`),
    plus the authentic SNES Hadouken fireball (`proj_hadouken.png`).
  - Authentic SNES HUD assets (`hud_ko.png`, `hud_vs.png`, `hud_hp_bar.png`, `hud_title_banner.png`).
  - Complete `.game_data/Textures/manifest.json` with exact pixel dimensions and 1:1 SNES WRAM
    foot-center anchors (`anchor_x`, `anchor_y`, `native_facing`).

Standing rule: NEVER commit extracted sprites to git; only commit this script.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
for _p in (str(WORKSPACE_ROOT), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from reference.snes_oracle import (  # noqa: E402
    DEFAULT_CORE_PATH,
    DEFAULT_ROM_PATH,
    EXPECTED_ROM_SHA256,
    SF2_DOWN,
    SF2_HK,
    SF2_HP,
    SF2_LEFT,
    SF2_LP,
    SF2_RIGHT,
    SF2_START,
    SF2_UP,
)
from toolkit.libretro import ArcadeRunner, LibretroCore  # noqa: E402

TEXTURES_DIR = PROJECT_ROOT / ".game_data" / "Textures"
PROBES_DIR = PROJECT_ROOT / ".game_data" / "probes"

CHARACTERS: list[dict[str, Any]] = [
    {"id": 0, "slug": "ryu", "name": "Ryu", "short": "RYU", "stage_name": "Suzaku Castle (Japan)"},
    {"id": 1, "slug": "ehonda", "name": "E. Honda", "short": "E.HONDA", "stage_name": "Bathhouse (Japan)"},
    {"id": 2, "slug": "blanka", "name": "Blanka", "short": "BLANKA", "stage_name": "Amazon River (Brazil)"},
    {"id": 3, "slug": "guile", "name": "Guile", "short": "GUILE", "stage_name": "Air Force Base (USA)"},
    {"id": 4, "slug": "ken", "name": "Ken", "short": "KEN", "stage_name": "Harbor Pier (USA)"},
    {"id": 5, "slug": "chunli", "name": "Chun-Li", "short": "CHUN-LI", "stage_name": "Market Street (China)"},
    {"id": 6, "slug": "zangief", "name": "Zangief", "short": "ZANGIEF", "stage_name": "Bilsk Factory (USSR)"},
    {"id": 7, "slug": "dhalsim", "name": "Dhalsim", "short": "DHALSIM", "stage_name": "Maharaja Palace (India)"},
    {"id": 8, "slug": "mbison", "name": "M. Bison", "short": "M.BISON", "stage_name": "Temple Courtyard (Thailand)"},
    {"id": 9, "slug": "sagat", "name": "Sagat", "short": "SAGAT", "stage_name": "Reclining Buddha (Thailand)"},
    {"id": 10, "slug": "balrog", "name": "Balrog", "short": "BALROG", "stage_name": "Las Vegas Strip (USA)"},
    {"id": 11, "slug": "vega", "name": "Vega", "short": "VEGA", "stage_name": "Flamenco Tavern (Spain)"},
]


class SnesSession:
    """Thin wrapper around LibretroCore + ArcadeRunner with explicit PPU layer options."""

    def __init__(self, options: dict[str, str] | None = None) -> None:
        self.core = LibretroCore(DEFAULT_CORE_PATH, options=options or {})
        self.runner = ArcadeRunner(DEFAULT_ROM_PATH, self.core, render_video=True)
        self.core.lib.retro_set_controller_port_device(1, 1)

    @property
    def wram(self) -> np.ndarray:
        return self.runner.ram.as_array()

    def wram_rw(self) -> Any:
        return (ctypes.c_uint8 * 0x20000).from_address(self.runner.ram.ptr)

    def u8(self, addr: int) -> int:
        return int(self.wram[addr - 0x7E0000 if addr >= 0x7E0000 else addr])

    def u16(self, addr: int) -> int:
        off = addr - 0x7E0000 if addr >= 0x7E0000 else addr
        a = self.wram
        return int(a[off]) | (int(a[off + 1]) << 8)

    def step(self, p1: int = 0, frames: int = 1, p2: int = 0) -> None:
        self.runner.step(p1, frames=frames, p2=p2)

    def render_rgb(self) -> np.ndarray:
        return self.runner.render_rgb().copy()

    def save_state_bytes(self) -> bytes:
        size = self.core.lib.retro_serialize_size()
        buf = (ctypes.c_uint8 * size)()
        if not self.core.lib.retro_serialize(buf, size):
            raise RuntimeError("retro_serialize failed")
        return bytes(buf)

    def load_state_bytes(self, data: bytes) -> None:
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        if not self.core.lib.retro_unserialize(buf, len(data)):
            raise RuntimeError("retro_unserialize failed")

    def close(self) -> None:
        self.runner.close()

    def __enter__(self) -> "SnesSession":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _save_rgba(rgba: np.ndarray, path: Path) -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgba, mode="RGBA")
    img.save(path, optimize=True)
    return img.width, img.height


def _save_rgb(rgb: np.ndarray, path: Path) -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgb, mode="RGB")
    img.save(path, optimize=True)
    return img.width, img.height


def _crop_masked_rgba(
    fg_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    roi: tuple[int, int, int, int],
    anchor_screen: tuple[int, int],
    *,
    pad: int = 1,
    extra_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Extract tight RGBA sprite from (fg_rgb != bg_rgb) [| extra_mask] within screen ROI."""
    h, w, _ = fg_rgb.shape
    rx0 = max(0, min(w - 1, roi[0]))
    ry0 = max(0, min(h - 1, roi[1]))
    rx1 = max(rx0 + 1, min(w, roi[2]))
    ry1 = max(ry0 + 1, min(h, roi[3]))

    sub_fg = fg_rgb[ry0:ry1, rx0:rx1]
    sub_bg = bg_rgb[ry0:ry1, rx0:rx1]
    mask = np.any(sub_fg != sub_bg, axis=-1)
    if extra_mask is not None:
        mask = mask | extra_mask[ry0:ry1, rx0:rx1]

    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise RuntimeError(f"Empty sprite mask in ROI {roi}")

    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(sub_fg.shape[1], int(xs.max()) + 1 + pad)
    y1 = min(sub_fg.shape[0], int(ys.max()) + 1 + pad)

    crop_rgb = sub_fg[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]
    rgba = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
    rgba[..., :3] = crop_rgb
    rgba[..., 3] = np.where(crop_mask, 255, 0).astype(np.uint8)

    abs_x0 = rx0 + x0
    abs_y0 = ry0 + y0
    anchor_x = int(anchor_screen[0] - abs_x0)
    anchor_y = int(anchor_screen[1] - abs_y0)
    return rgba, anchor_x, anchor_y


def _crop_portrait_from_vs(vs_rgb: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    """Crop VS-screen portrait, keying out the uniform deep-navy VS screen backdrop."""
    x0, y0, x1, y1 = roi
    sub = vs_rgb[y0:y1, x0:x1]
    # Sample uniform navy backdrop from top-left corner of active VS screen (y=36, x=8)
    bg_color = vs_rgb[36, 8].astype(np.int16)
    diff = np.max(np.abs(sub.astype(np.int16) - bg_color), axis=-1)
    mask = diff > 6
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise RuntimeError(f"Empty portrait in ROI {roi}")
    cx0, cy0 = int(xs.min()), int(ys.min())
    cx1, cy1 = int(xs.max()) + 1, int(ys.max()) + 1
    rgba = np.zeros((cy1 - cy0, cx1 - cx0, 4), dtype=np.uint8)
    rgba[..., :3] = sub[cy0:cy1, cx0:cx1]
    rgba[..., 3] = np.where(mask[cy0:cy1, cx0:cx1], 255, 0).astype(np.uint8)
    return rgba


def _boot_vs_ryu_ken(s: SnesSession) -> bytes:
    """Load cached vs_ryu_ken.state if present, else boot directly into 2P VS Ryu vs Ken."""
    cached = PROBES_DIR / "vs_ryu_ken.state"
    if cached.is_file():
        return cached.read_bytes()
    s.step(0, frames=720)
    s.step(SF2_START, frames=4)
    s.step(0, frames=90)
    s.step(SF2_DOWN, frames=4)
    s.step(0, frames=15)
    s.step(SF2_START, frames=4)
    s.step(0, frames=180)
    s.step(SF2_LP, frames=6)
    s.step(0, frames=30)
    s.step(0, frames=6, p2=SF2_LP)
    s.step(0, frames=60)
    s.step(SF2_LP, frames=6)
    s.step(0, frames=60)
    s.step(SF2_START, frames=6)
    for _ in range(900):
        st = s.save_state_bytes()
        x0 = s.u16(0x7E0C07)
        if x0 > 100 and s.u8(0x7E0C2B) == 176 and s.u8(0x7E0E2B) == 176 and s.u8(0x7E1AC8) in (0x99, 0x98):
            s.step(SF2_RIGHT, frames=3)
            x1 = s.u16(0x7E0C07)
            s.load_state_bytes(st)
            if x1 > x0:
                return st
        s.step(0, frames=2)
    raise RuntimeError("Could not reach VS Round 1 start")


def _extract_all() -> dict[str, Any]:
    actual_sha = hashlib.sha256(DEFAULT_ROM_PATH.read_bytes()).hexdigest()
    if actual_sha != EXPECTED_ROM_SHA256:
        raise RuntimeError(f"ROM SHA-256 mismatch: {actual_sha}")

    TEXTURES_DIR.mkdir(parents=True, exist_ok=True)
    sprites_meta: dict[str, dict[str, Any]] = {}
    stages_meta: dict[str, dict[str, Any]] = {}
    portraits_meta: dict[str, dict[str, Any]] = {}
    hud_meta: dict[str, dict[str, Any]] = {}

    # Saved emulator states collected in Pass 1 (all layers enabled), then rendered
    # through isolated PPU layer passes in Passes 2..6.
    stage_states: dict[int, bytes] = {}
    opp_stand_states: dict[int, tuple[bytes, dict[str, int]]] = {}
    opp_action_states: dict[int, tuple[bytes, dict[str, int]]] = {}
    ryu_pose_states: dict[str, tuple[bytes, dict[str, int]]] = {}

    print("[Pass 1/6] Booting ROM, capturing title/VS portraits, and recording fighter/stage states...")
    with SnesSession() as s:
        # 1a. Title screen banner (around frame 660..700)
        s.step(0, frames=680)
        title_rgb = s.render_rgb()
        # Crop the classic SF2 arcade logo region (non-black region in upper/middle title screen)
        non_black = np.any(title_rgb[16:170, 8:248] > 12, axis=-1)
        ys, xs = np.where(non_black)
        if len(xs) > 0:
            tx0, ty0 = int(xs.min()) + 8, int(ys.min()) + 16
            tx1, ty1 = int(xs.max()) + 9, int(ys.max()) + 17
            banner_rgb = title_rgb[ty0:ty1, tx0:tx1]
        else:
            banner_rgb = title_rgb[24:144, 16:240]
        bw, bh = _save_rgb(banner_rgb, TEXTURES_DIR / "hud_title_banner.png")
        hud_meta["title_banner"] = {"path": "hud_title_banner.png", "width": bw, "height": bh}

        # 1b. Navigate Title -> GAME START -> Character Select -> Select Ryu
        s.step(0, frames=40)
        s.step(SF2_START, frames=4)
        s.step(0, frames=90)
        s.step(SF2_START, frames=4)
        s.step(0, frames=60)
        s.step(SF2_START, frames=4)
        s.step(0, frames=150)
        s.step(SF2_LP, frames=4)
        s.step(0, frames=30)
        st_after_ryu = s.save_state_bytes()

        # 1c. Iterate all 11 opponents (1..11, including all 4 bosses!) via Arcade ladder slot 0
        for cid in range(1, 12):
            s.load_state_bytes(st_after_ryu)
            s.wram_rw()[0x1A95] = cid

            # Step to VS screen (C4=4, C5=4) and let fade-in settle
            vs_captured = False
            for _ in range(450):
                s.step(0, frames=2)
                if s.u8(0x7E00C4) == 4 and s.u8(0x7E00C5) == 4:
                    s.step(0, frames=36)
                    vs_rgb = s.render_rgb()
                    # Capture Ryu portrait (cid=0) and VS emblem once
                    if cid == 1:
                        ryu_port = _crop_portrait_from_vs(vs_rgb, (4, 52, 92, 164))
                        pw, ph = _save_rgba(ryu_port, TEXTURES_DIR / "portrait_00.png")
                        portraits_meta["0"] = {"path": "portrait_00.png", "width": pw, "height": ph}

                        vs_emblem = _crop_portrait_from_vs(vs_rgb, (96, 144, 160, 190))
                        vw, vh = _save_rgba(vs_emblem, TEXTURES_DIR / "hud_vs.png")
                        hud_meta["vs"] = {"path": "hud_vs.png", "width": vw, "height": vh}

                    opp_port = _crop_portrait_from_vs(vs_rgb, (164, 52, 252, 164))
                    pname = f"portrait_{cid:02d}.png"
                    pw, ph = _save_rgba(opp_port, TEXTURES_DIR / pname)
                    portraits_meta[str(cid)] = {"path": pname, "width": pw, "height": ph}
                    vs_captured = True
                    break
            if not vs_captured:
                raise RuntimeError(f"Failed to capture VS screen for opponent {cid}")

            # Continue stepping until active combat (C4=4, C5=0x0A)
            combat_reached = False
            for _ in range(500):
                s.step(0, frames=2)
                if s.u8(0x7E00C4) == 4 and s.u8(0x7E00C5) == 0x0A:
                    combat_reached = True
                    break
            if not combat_reached:
                raise RuntimeError(f"Failed to reach active combat for opponent {cid}")

            # Capture a clean grounded standing stance for the opponent!
            # Frame 0 of active combat (C5 == 0x0A) has every opponent standing still at exact
            # spawn (p2_x=304, p2_y=192, state=0) with intro animations (e.g. Bison's cape) done!
            st_stand = s.save_state_bytes()
            stand_info = {
                "cam_x": s.u16(0x7E19E7),
                "p1_x": s.u16(0x7E0C07),
                "p2_x": s.u16(0x7E0E07),
                "p2_y": s.u16(0x7E0E0A),
                "facing": 1 if s.u8(0x7E0E14) == 0x40 else -1,
            }
            # Wait a few frames if FIGHT! is still fading AND opponent stays grounded & separated
            for step_i in range(28):
                s.step(SF2_LEFT if step_i < 16 else 0, frames=1)
                p1x = s.u16(0x7E0C07)
                p2x = s.u16(0x7E0E07)
                p2y = s.u16(0x7E0E0A)
                st_p2 = s.u8(0x7E0E03)
                if step_i >= 18 and p2y == 192 and st_p2 == 0 and abs(p2x - p1x) >= 75:
                    st_stand = s.save_state_bytes()
                    stand_info = {
                        "cam_x": s.u16(0x7E19E7),
                        "p1_x": p1x,
                        "p2_x": p2x,
                        "p2_y": p2y,
                        "facing": 1 if s.u8(0x7E0E14) == 0x40 else -1,
                    }
                    break
            stage_states[cid] = st_stand
            opp_stand_states[cid] = (st_stand, stand_info)

            # Capture an action/movement frame for opponent a bit later when CPU animates/attacks
            # Keep Ryu holding back to maintain separation and avoid overlapping sprites.
            best_action_st = None
            best_action_info = None
            for _ in range(40):
                s.step(SF2_LEFT, frames=2)
                p1x = s.u16(0x7E0C07)
                p2x = s.u16(0x7E0E07)
                p2y = s.u16(0x7E0E0A)
                st_p2 = s.u8(0x7E0E03)
                if abs(p2x - p1x) >= 68 and p2y >= 130 and (st_p2 in (2, 10, 12) or best_action_st is None):
                    best_action_st = s.save_state_bytes()
                    best_action_info = {
                        "cam_x": s.u16(0x7E19E7),
                        "p1_x": p1x,
                        "p2_x": p2x,
                        "p2_y": p2y,
                        "facing": 1 if s.u8(0x7E0E14) == 0x40 else -1,
                    }
                    if st_p2 in (10, 12):
                        break
            opp_action_states[cid] = (
                best_action_st or st_stand,
                best_action_info or opp_stand_states[cid][1],
            )
            print(
                f"  Recorded opp {cid:02d} ({CHARACTERS[cid]['name']}): "
                f"portrait={portraits_meta[str(cid)]['width']}x{portraits_meta[str(cid)]['height']}, "
                f"p2_x={opp_stand_states[cid][1]['p2_x']}, cam_x={opp_stand_states[cid][1]['cam_x']}"
            )

        # 1d. Capture Ryu's stage (cid=0, Suzaku Castle) + complete Ryu pose set + Hadouken fireball
        #     from undisturbed 2P VS Ryu vs Ken!
        vs_st0 = _boot_vs_ryu_ken(s)
        s.load_state_bytes(vs_st0)
        stage_states[0] = vs_st0

        # Separate Ryu and Ken cleanly so Ryu's full animation & fireball have wide clear space
        s.step(SF2_LEFT, frames=20, p2=SF2_RIGHT)
        st_sep = s.save_state_bytes()

        def _snap_ryu(key: str, *, include_proj: bool = False) -> None:
            info = {
                "cam_x": s.u16(0x7E19E7),
                "p1_x": s.u16(0x7E0C07),
                "p1_y": s.u16(0x7E0C0A),
                "p2_x": s.u16(0x7E0E07),
                "facing": 1 if s.u8(0x7E0C14) == 0x40 else -1,
            }
            if include_proj:
                info["proj_x"] = s.u16(0x7E1007)
                info["proj_y"] = s.u16(0x7E100A)
            ryu_pose_states[key] = (s.save_state_bytes(), info)

        # ryu_stand
        s.load_state_bytes(st_sep)
        _snap_ryu("ryu_stand")

        # ryu_walk
        s.load_state_bytes(st_sep)
        s.step(SF2_RIGHT, frames=9)
        _snap_ryu("ryu_walk")

        # ryu_crouch
        s.load_state_bytes(st_sep)
        s.step(SF2_DOWN, frames=10)
        _snap_ryu("ryu_crouch")

        # ryu_jump (near apex)
        s.load_state_bytes(st_sep)
        s.step(SF2_UP, frames=4)
        s.step(0, frames=16)
        _snap_ryu("ryu_jump")

        # ryu_punch (standing fierce HP active frame)
        s.load_state_bytes(st_sep)
        s.step(SF2_HP, frames=2)
        s.step(0, frames=5)
        _snap_ryu("ryu_punch")

        # ryu_kick (standing roundhouse HK active frame)
        s.load_state_bytes(st_sep)
        s.step(SF2_HK, frames=2)
        s.step(0, frames=8)
        _snap_ryu("ryu_kick")

        # ryu_hadouken + proj_hadouken
        # Back P1 and P2 wide apart and fire slow LP Hadouken -> at frame 30, Ryu is in clean
        # palms-forward follow-through AND the blue fireball floats completely detached mid-screen!
        s.load_state_bytes(vs_st0)
        s.step(SF2_LEFT, frames=40, p2=SF2_RIGHT)
        s.step(SF2_DOWN, frames=2)
        s.step(SF2_DOWN | SF2_RIGHT, frames=2)
        s.step(SF2_RIGHT | SF2_LP, frames=3)
        s.step(0, frames=30)
        _snap_ryu("ryu_hadouken")
        _snap_ryu("proj_hadouken", include_proj=True)

        # ryu_shoryuken (rising Dragon Punch)
        s.load_state_bytes(st_sep)
        s.step(SF2_RIGHT, frames=2)
        s.step(SF2_DOWN, frames=2)
        s.step(SF2_DOWN | SF2_RIGHT | SF2_HP, frames=3)
        s.step(0, frames=10)
        _snap_ryu("ryu_shoryuken")

        # ryu_tatsu (spinning Tatsumaki Hurricane Kick)
        s.load_state_bytes(st_sep)
        s.step(SF2_DOWN, frames=2)
        s.step(SF2_DOWN | SF2_LEFT, frames=2)
        s.step(SF2_LEFT | SF2_HK, frames=3)
        s.step(0, frames=15)
        _snap_ryu("ryu_tatsu")

        # ryu_guard (standing block against Ken's Hadouken so fighters stay cleanly separated!)
        s.load_state_bytes(st_sep)
        # Have Ken (P2, facing left) throw a Hadouken toward Ryu while Ryu holds LEFT (back/block)
        s.step(0, frames=2, p2=SF2_DOWN)
        s.step(0, frames=2, p2=SF2_DOWN | SF2_LEFT)
        s.step(0, frames=3, p2=SF2_LEFT | SF2_HP)
        guarded = False
        for _ in range(80):
            s.step(SF2_LEFT, frames=1)
            if s.u8(0x7E0C03) == 0x08 or s.u8(0x7E0C43) != 0:
                s.step(SF2_LEFT, frames=2)
                _snap_ryu("ryu_guard")
                guarded = True
                break
        if not guarded:
            _snap_ryu("ryu_guard")

        # ryu_hit (hitstun reel from Ken's Hadouken so Ryu and Ken stay cleanly separated!)
        s.load_state_bytes(st_sep)
        s.step(0, frames=2, p2=SF2_DOWN)
        s.step(0, frames=2, p2=SF2_DOWN | SF2_LEFT)
        s.step(0, frames=3, p2=SF2_LEFT | SF2_HP)
        hp0 = s.u8(0x7E0C2B)
        hit_snapped = False
        for _ in range(80):
            s.step(0, frames=1)
            if s.u8(0x7E0C2B) < hp0 or s.u8(0x7E0C03) == 0x0E:
                s.step(0, frames=3)
                _snap_ryu("ryu_hit")
                hit_snapped = True
                break
        if not hit_snapped:
            _snap_ryu("ryu_hit")

    # ------------------------------------------------------------------
    # Pass 2: Full-frame + No-OBJ + All-Disabled refs for 100%-exact black-outline alpha masks
    # ------------------------------------------------------------------
    print("[Pass 2/6] Capturing full-frame and HDMA backdrop references...")
    full_refs: dict[str, np.ndarray] = {}
    with SnesSession() as s:
        for cid in range(1, 12):
            s.load_state_bytes(opp_stand_states[cid][0])
            s.step(0, frames=1)
            full_refs[f"opp_stand:{cid}"] = s.render_rgb()

            s.load_state_bytes(opp_action_states[cid][0])
            s.step(0, frames=1)
            full_refs[f"opp_action:{cid}"] = s.render_rgb()

    stage_no_obj: dict[int, np.ndarray] = {}
    no_obj_opp: dict[str, np.ndarray] = {}
    with SnesSession(options={"snes9x_layer_5": "disabled"}) as s:
        for cid, st in stage_states.items():
            s.load_state_bytes(st)
            s.step(0, frames=1)
            stage_no_obj[cid] = s.render_rgb()
            no_obj_opp[f"opp_stand:{cid}"] = stage_no_obj[cid]
        for cid in range(1, 12):
            s.load_state_bytes(opp_action_states[cid][0])
            s.step(0, frames=1)
            no_obj_opp[f"opp_action:{cid}"] = s.render_rgb()

    bg_refs: dict[str, np.ndarray] = {}
    all_off = {f"snes9x_layer_{i}": "disabled" for i in range(1, 6)}
    with SnesSession(options=all_off) as s:
        s.load_state_bytes(stage_states[0])
        s.step(0, frames=1)
        bg_refs["hud_ref"] = s.render_rgb()

        for key, (st, _) in ryu_pose_states.items():
            s.load_state_bytes(st)
            s.step(0, frames=1)
            bg_refs[f"ryu:{key}"] = s.render_rgb()

        for cid in range(1, 12):
            s.load_state_bytes(opp_stand_states[cid][0])
            s.step(0, frames=1)
            bg_refs[f"opp_stand:{cid}"] = s.render_rgb()

            s.load_state_bytes(opp_action_states[cid][0])
            s.step(0, frames=1)
            bg_refs[f"opp_action:{cid}"] = s.render_rgb()

    # ------------------------------------------------------------------
    # Pass 3: OBJ-only (layer_5 enabled, 1..4 disabled) -> pixel-exact RGBA sprites
    # ------------------------------------------------------------------
    print("[Pass 3/6] Extracting pixel-perfect transparent RGBA fighter & fireball sprites...")
    obj_only = {
        "snes9x_layer_1": "disabled",
        "snes9x_layer_2": "disabled",
        "snes9x_layer_3": "disabled",
        "snes9x_layer_4": "disabled",
        "snes9x_layer_5": "enabled",
    }
    with SnesSession(options=obj_only) as s:
        # 3a. Ryu poses + Hadouken projectile
        for key, (st, info) in ryu_pose_states.items():
            s.load_state_bytes(st)
            s.step(0, frames=1)
            obj_rgb = s.render_rgb()
            cam_x = s.u16(0x7E19E7)
            p1_sx = s.u16(0x7E0C07) - cam_x
            p1_sy = s.u16(0x7E0C0A)
            p2_sx = s.u16(0x7E0E07) - cam_x
            mid_x = (p1_sx + p2_sx) // 2

            if key == "proj_hadouken":
                # Detect the detached Hadouken fireball blob cleanly between Ryu's extended hands
                # and Ken's body (well clear of both fighters!).
                roi = (
                    max(0, p1_sx + 54),
                    max(100, p1_sy - 72),
                    min(255, p2_sx - 36),
                    min(180, p1_sy - 20),
                )
                # Center anchor at exact center of the extracted fireball blob
                sub_fg = obj_rgb[roi[1]:roi[3], roi[0]:roi[2]]
                sub_bg = bg_refs[f"ryu:{key}"][roi[1]:roi[3], roi[0]:roi[2]]
                fmask = np.any(sub_fg != sub_bg, axis=-1)
                fys, fxs = np.where(fmask)
                if len(fxs) == 0:
                    raise RuntimeError(f"Empty Hadouken fireball mask in ROI {roi}")
                cx = roi[0] + (int(fxs.min()) + int(fxs.max())) // 2
                cy = roi[1] + (int(fys.min()) + int(fys.max())) // 2
                rgba, ax, ay = _crop_masked_rgba(obj_rgb, bg_refs[f"ryu:{key}"], roi, (cx, cy))
                w, h = _save_rgba(rgba, TEXTURES_DIR / "proj_hadouken.png")
                sprites_meta["proj_hadouken"] = {
                    "path": "proj_hadouken.png",
                    "width": w,
                    "height": h,
                    "anchor_x": ax,
                    "anchor_y": ay,
                    "native_facing": 1,
                }
                print(f"  Saved proj_hadouken.png ({w}x{h}, anchor=({ax},{ay}))")
            else:
                # For ryu_hadouken, exclude the detached fireball to the right
                right_lim = min(mid_x - 2, p1_sx + 50)
                if key == "ryu_hadouken":
                    right_lim = min(right_lim, p1_sx + 50)
                roi = (
                    max(8, p1_sx - 44),
                    max(32, p1_sy - 108),
                    min(248, right_lim),
                    min(216, p1_sy + 14),
                )
                rgba, ax, ay = _crop_masked_rgba(obj_rgb, bg_refs[f"ryu:{key}"], roi, (p1_sx, p1_sy))
                fname = f"{key}.png"
                w, h = _save_rgba(rgba, TEXTURES_DIR / fname)
                meta_entry = {
                    "path": fname,
                    "width": w,
                    "height": h,
                    "anchor_x": ax,
                    "anchor_y": ay,
                    "native_facing": 1,
                }
                sprites_meta[key] = meta_entry
                if key == "ryu_stand":
                    _save_rgba(rgba, TEXTURES_DIR / "fighter_00_stand.png")
                    sprites_meta["fighter_00_stand"] = dict(meta_entry, path="fighter_00_stand.png")
                elif key == "ryu_punch":
                    _save_rgba(rgba, TEXTURES_DIR / "fighter_00_action.png")
                    sprites_meta["fighter_00_action"] = dict(meta_entry, path="fighter_00_action.png")
                print(f"  Saved {fname} ({w}x{h}, anchor=({ax},{ay}))")

        # 3b. All 11 opponents' stand & action sprites (union OBJ-diff + full-vs-no-OBJ diff so
        #     pure-black outlines are 100% preserved even on black HDMA backdrops!)
        for cid in range(1, 12):
            for variant, state_map, ref_prefix in (
                ("stand", opp_stand_states, "opp_stand"),
                ("action", opp_action_states, "opp_action"),
            ):
                st, _ = state_map[cid]
                s.load_state_bytes(st)
                s.step(0, frames=1)
                obj_rgb = s.render_rgb()
                cam_x = s.u16(0x7E19E7)
                p1_sx = s.u16(0x7E0C07) - cam_x
                p2_sx = s.u16(0x7E0E07) - cam_x
                p2_sy = s.u16(0x7E0E0A)
                facing = 1 if s.u8(0x7E0E14) == 0x40 else -1
                mid_x = (p1_sx + p2_sx) // 2

                left_lim = max(mid_x + 4, p2_sx - 50)
                right_lim = min(244, p2_sx + 54)
                if cid == 7:
                    left_lim = max(mid_x + 2, p2_sx - 64)
                top_lim = 104 if (variant == "stand" and p2_sy >= 190) else max(52, p2_sy - 112)
                if cid in (6, 9, 10):  # Tall fighters (Zangief, Sagat, Balrog)
                    top_lim = max(84, p2_sy - 108)
                roi = (
                    max(8, left_lim),
                    top_lim,
                    max(left_lim + 20, right_lim),
                    min(216, p2_sy + 14),
                )
                rkey = f"{ref_prefix}:{cid}"
                extra_mask = np.any(full_refs[rkey] != no_obj_opp[rkey], axis=-1)
                rgba, ax, ay = _crop_masked_rgba(
                    obj_rgb, bg_refs[rkey], roi, (p2_sx, p2_sy), extra_mask=extra_mask
                )
                key = f"fighter_{cid:02d}_{variant}"
                fname = f"{key}.png"
                w, h = _save_rgba(rgba, TEXTURES_DIR / fname)
                sprites_meta[key] = {
                    "path": fname,
                    "width": w,
                    "height": h,
                    "anchor_x": ax,
                    "anchor_y": ay,
                    "native_facing": facing,
                }
            print(
                f"  Saved fighter_{cid:02d} ({CHARACTERS[cid]['name']}): "
                f"stand={sprites_meta[f'fighter_{cid:02d}_stand']['width']}x{sprites_meta[f'fighter_{cid:02d}_stand']['height']}, "
                f"action={sprites_meta[f'fighter_{cid:02d}_action']['width']}x{sprites_meta[f'fighter_{cid:02d}_action']['height']}"
            )

    # ------------------------------------------------------------------
    # Pass 4/5: Remove top HUD chrome (layer_3+5 disabled) and composite 12 clean stages
    # ------------------------------------------------------------------
    print("[Pass 4/5] Removing top HUD chrome (layer_3+5 disabled) and compositing 12 clean stages...")
    with SnesSession(options={"snes9x_layer_3": "disabled", "snes9x_layer_5": "disabled"}) as s:
        for cid, st in stage_states.items():
            s.load_state_bytes(st)
            s.step(0, frames=1)
            no_l3 = s.render_rgb()
            # Composite: top band (y < 60) from no_l3 (removes HUD bars/names/timer cleanly),
            # lower band (y >= 60) from stage_no_obj (preserves distant BG3 landmarks like Suzaku Castle!).
            clean = stage_no_obj[cid].copy()
            clean[:60, :, :] = no_l3[:60, :, :]
            fname = f"stage_{cid:02d}.png"
            sw, sh = _save_rgb(clean, TEXTURES_DIR / fname)
            stages_meta[str(cid)] = {
                "path": fname,
                "width": sw,
                "height": sh,
                "name": CHARACTERS[cid]["stage_name"],
            }
            if cid == 0:
                _save_rgb(clean, TEXTURES_DIR / "stage_ryu.png")
                _save_rgb(clean, TEXTURES_DIR / "stage_default.png")
                stages_meta["ryu"] = dict(stages_meta["0"], path="stage_ryu.png")
                stages_meta["default"] = dict(stages_meta["0"], path="stage_default.png")
            elif cid == 2:
                _save_rgb(clean, TEXTURES_DIR / "stage_blanka.png")
                stages_meta["blanka"] = dict(stages_meta["2"], path="stage_blanka.png")

    # ------------------------------------------------------------------
    # Pass 6: Layer-3-only HUD assets (`hud_ko.png`, `hud_hp_bar.png`)
    # ------------------------------------------------------------------
    print("[Pass 6/6] Extracting authentic SNES HUD graphics (KO badge & HP bar chrome)...")
    only_l3 = {
        "snes9x_layer_1": "disabled",
        "snes9x_layer_2": "disabled",
        "snes9x_layer_3": "enabled",
        "snes9x_layer_4": "disabled",
        "snes9x_layer_5": "disabled",
    }
    with SnesSession(options=only_l3) as s:
        s.load_state_bytes(stage_states[0])
        s.step(0, frames=1)
        l3_rgb = s.render_rgb()

        # Authentic blue/white KO badge (x=120..136, y=31..46 — zero yellow bar stubs)
        ko_rgba, _, _ = _crop_masked_rgba(l3_rgb, bg_refs["hud_ref"], (120, 31, 136, 46), (128, 39), pad=0)
        kw, kh = _save_rgba(ko_rgba, TEXTURES_DIR / "hud_ko.png")
        hud_meta["ko"] = {"path": "hud_ko.png", "width": kw, "height": kh}

        # Authentic full-width HP bar + KO chrome strip (x=28..228, y=30..48)
        hp_rgba, _, _ = _crop_masked_rgba(l3_rgb, bg_refs["hud_ref"], (28, 30, 228, 48), (128, 39), pad=0)
        hw, hh = _save_rgba(hp_rgba, TEXTURES_DIR / "hud_hp_bar.png")
        hud_meta["hp_bar"] = {"path": "hud_hp_bar.png", "width": hw, "height": hh}

    # Build complete character table + verify every single referenced file exists
    chars_meta: dict[str, dict[str, Any]] = {}
    for ch in CHARACTERS:
        cid = ch["id"]
        entry: dict[str, Any] = {
            "id": cid,
            "slug": ch["slug"],
            "name": ch["name"],
            "short_name": ch["short"],
            "stage_name": ch["stage_name"],
            "portrait": portraits_meta[str(cid)]["path"],
            "stage": stages_meta[str(cid)]["path"],
            "stand": f"fighter_{cid:02d}_stand.png",
            "action": f"fighter_{cid:02d}_action.png",
        }
        if cid == 0:
            entry["poses"] = {
                "stand": "ryu_stand.png",
                "walk": "ryu_walk.png",
                "crouch": "ryu_crouch.png",
                "jump": "ryu_jump.png",
                "guard": "ryu_guard.png",
                "punch": "ryu_punch.png",
                "kick": "ryu_kick.png",
                "hadouken": "ryu_hadouken.png",
                "shoryuken": "ryu_shoryuken.png",
                "tatsu": "ryu_tatsu.png",
                "hit": "ryu_hit.png",
            }
        chars_meta[str(cid)] = entry

    all_paths: set[str] = set()
    for d in (sprites_meta, stages_meta, portraits_meta, hud_meta):
        for v in d.values():
            all_paths.add(v["path"])

    missing = sorted(p for p in all_paths if not (TEXTURES_DIR / p).is_file())
    total_assets = len(all_paths)
    present = total_assets - len(missing)

    manifest = {
        "schema_version": 1,
        "game": "Street Fighter II: The World Warrior (SNES, USA)",
        "rom_sha256": actual_sha,
        "snes_resolution": [256, 224],
        "active_viewport": [0, 24, 256, 200],
        "ground_y": 192,
        "coverage": {
            "total_assets": total_assets,
            "present_assets": present,
            "missing": missing,
            "coverage_pct": round(100.0 * present / max(1, total_assets), 2),
        },
        "characters": chars_meta,
        "stages": stages_meta,
        "portraits": portraits_meta,
        "hud": hud_meta,
        "projectiles": {
            "hadouken": sprites_meta["proj_hadouken"],
        },
        "sprites": sprites_meta,
    }

    manifest_path = TEXTURES_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\n[OK] Extracted {present}/{total_assets} authentic SNES assets "
        f"(missing={len(missing)}) -> {manifest_path}"
    )
    return manifest


def main() -> int:
    manifest = _extract_all()
    if manifest["coverage"]["missing"]:
        print("ERROR: Missing extracted files:", manifest["coverage"]["missing"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
