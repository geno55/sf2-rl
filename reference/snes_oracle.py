"""Live differential oracle wrapping snes9x_libretro.dll via toolkit/libretro.py.

Never ships to production or git-committed bundles; references local gitignored
`.game_data/cores/snes9x_libretro.dll` and `.game_data/rom/Street Fighter II (USA).sfc`.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Ensure workspace root is importable for toolkit.libretro
_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from toolkit.libretro import (  # noqa: E402
    ArcadeRunner,
    InputRecorder,
    LibretroCore,
    RP_A,
    RP_B,
    RP_DOWN,
    RP_L,
    RP_LEFT,
    RP_R,
    RP_RIGHT,
    RP_SELECT,
    RP_START,
    RP_UP,
    RP_X,
    RP_Y,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORE_PATH = PROJECT_ROOT / ".game_data" / "cores" / "snes9x_libretro.dll"
DEFAULT_ROM_PATH = PROJECT_ROOT / ".game_data" / "rom" / "Street Fighter II (USA).sfc"
EXPECTED_ROM_SHA256 = "2b34161e96ef3f0f48cecd67e531a9bb94310652d8686f301bac426e4ab97e77"

# Standard SNES Street Fighter II: The World Warrior default button mapping
# (verified against live ROM in Phase 0/1)
SF2_UP = RP_UP
SF2_DOWN = RP_DOWN
SF2_LEFT = RP_LEFT
SF2_RIGHT = RP_RIGHT
SF2_LP = RP_Y      # Jab
SF2_MP = RP_X      # Strong
SF2_HP = RP_L      # Fierce
SF2_LK = RP_B      # Short
SF2_MK = RP_A      # Forward
SF2_HK = RP_R      # Roundhouse
SF2_START = RP_START
SF2_SELECT = RP_SELECT


def _wram_off(addr: int) -> int:
    """Convert SNES WRAM address (0x7E0000..0x7FFFFF) or raw offset to 0..0x1FFFF."""
    if 0x7E0000 <= addr <= 0x7FFFFF:
        return addr - 0x7E0000
    if 0 <= addr < 0x20000:
        return addr
    raise ValueError(f"Invalid SNES WRAM address: {addr:#x}")


class SnesOracle:
    """Deterministic cold-boot SNES oracle for Street Fighter II (USA).sfc."""

    def __init__(
        self,
        rom_path: Path | str = DEFAULT_ROM_PATH,
        core_path: Path | str = DEFAULT_CORE_PATH,
        *,
        render_video: bool = False,
        verify_rom_sha: bool = True,
    ) -> None:
        self.rom_path = Path(rom_path)
        self.core_path = Path(core_path)
        if verify_rom_sha:
            actual = hashlib.sha256(self.rom_path.read_bytes()).hexdigest()
            if actual != EXPECTED_ROM_SHA256:
                raise RuntimeError(
                    f"ROM SHA-256 mismatch: expected {EXPECTED_ROM_SHA256}, got {actual}"
                )
        self.core = LibretroCore(self.core_path)
        self.runner = ArcadeRunner(self.rom_path, self.core, render_video=render_video)
        self.core.lib.retro_set_controller_port_device(1, 1)  # Enable P2 SNES Joypad for 2P lab probes
        self.recorder = InputRecorder()

    @property
    def frame(self) -> int:
        return self.runner.frame

    @property
    def wram(self) -> np.ndarray:
        return self.runner.ram.as_array()

    def u8(self, addr: int) -> int:
        return int(self.wram[_wram_off(addr)])

    def s8(self, addr: int) -> int:
        v = self.u8(addr)
        return v - 256 if v >= 128 else v

    def u16(self, addr: int) -> int:
        off = _wram_off(addr)
        arr = self.wram
        return int(arr[off]) | (int(arr[off + 1]) << 8)

    def s16(self, addr: int) -> int:
        v = self.u16(addr)
        return v - 65536 if v >= 32768 else v

    def read_bytes(self, addr: int, length: int) -> bytes:
        off = _wram_off(addr)
        return self.wram[off : off + length].tobytes()

    def step(self, p1: int = 0, frames: int = 1, p2: int = 0) -> None:
        self.runner.step(p1, frames=frames, recorder=self.recorder, p2=p2)

    def ram_hash(self) -> str:
        return self.runner.ram_hash()

    def render_rgb(self) -> np.ndarray:
        return self.runner.render_rgb()

    def save_state_bytes(self) -> bytes:
        size = self.core.lib.retro_serialize_size()
        import ctypes

        buf = (ctypes.c_uint8 * size)()
        if not self.core.lib.retro_serialize(buf, size):
            raise RuntimeError("retro_serialize failed")
        return bytes(buf)

    def load_state_bytes(self, data: bytes) -> None:
        import ctypes

        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        if not self.core.lib.retro_unserialize(buf, len(data)):
            raise RuntimeError("retro_unserialize failed")

    def save_state(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.save_state_bytes())
        return out

    def load_state(self, path: str | Path) -> None:
        self.load_state_bytes(Path(path).read_bytes())

    def close(self) -> None:
        self.runner.close()

    def __enter__(self) -> "SnesOracle":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
