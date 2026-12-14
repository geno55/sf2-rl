"""Zero-JSON ctypes wrapper for `target/release/sf2_py.dll` with CUDA-pinned host buffers
and mandatory binary + obs-schema SHA lock."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DLL = PROJECT_ROOT / "target" / "release" / "sf2_py.dll"

OBS_DIM = 80
NUM_ACTIONS = 29
NUM_CHARS = 12
EXPECTED_OBS_SCHEMA_HASH = 0x5F20_0080_0029_0002

CHAR_NAMES = [
    "RYU", "E.HONDA", "BLANKA", "GUILE", "KEN", "CHUN-LI",
    "ZANGIEF", "DHALSIM", "M.BISON", "SAGAT", "BALROG", "VEGA",
]

ACTION_NAMES = [
    "NEUTRAL", "WALK_FWD", "WALK_BACK", "CROUCH", "CROUCH_BACK", "CROUCH_FWD",
    "JUMP_UP", "JUMP_FWD", "JUMP_BACK",
    "ST_LP", "ST_MP", "ST_HP", "ST_LK", "ST_MK", "ST_HK",
    "CR_LP", "CR_MP", "CR_HP", "CR_LK", "CR_MK", "CR_HK",
    "THROW_FWD", "THROW_BACK",
    "HADO_LP", "HADO_MP", "HADO_HP", "SRK_LP", "SRK_HP", "TATSU_LK",
]


class RewardCfgC(ctypes.Structure):
    _fields_ = [
        ("hp_delta_weight", ctypes.c_float),
        ("round_win_reward", ctypes.c_float),
        ("match_win_reward", ctypes.c_float),
        ("block_bonus", ctypes.c_float),
        ("anti_air_bonus", ctypes.c_float),
        ("time_penalty", ctypes.c_float),
        ("decision_stride", ctypes.c_uint32),
        ("domain_rand_enabled", ctypes.c_uint32),
        ("ai_latency_jitter_max", ctypes.c_uint32),
    ]


class EpisodeStatsC(ctypes.Structure):
    _fields_ = [
        ("opponent_id", ctypes.c_uint32),
        ("match_won", ctypes.c_uint32),
        ("rounds_won", ctypes.c_uint32),
        ("rounds_lost", ctypes.c_uint32),
        ("total_frames", ctypes.c_uint32),
        ("dmg_dealt", ctypes.c_int32),
        ("dmg_taken", ctypes.c_int32),
        ("chip_dealt", ctypes.c_int32),
        ("chip_taken", ctypes.c_int32),
        ("blocks", ctypes.c_uint32),
        ("specials_fired", ctypes.c_uint32),
        ("anti_airs", ctypes.c_uint32),
        ("throws_landed", ctypes.c_uint32),
        ("dizzies_inflicted", ctypes.c_uint32),
        ("dizzies_suffered", ctypes.c_uint32),
        ("timeouts", ctypes.c_uint32),
    ]


def load_sf2_lib(dll_path: Path | str = DEFAULT_DLL) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dll_path))
    lib.sf2_engine_git_sha.restype = ctypes.c_char_p
    lib.sf2_obs_schema_hash.restype = ctypes.c_uint64
    lib.sf2_obs_dim.restype = ctypes.c_uint32
    lib.sf2_num_actions.restype = ctypes.c_uint32

    lib.sf2_pool_new.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.POINTER(RewardCfgC)]
    lib.sf2_pool_new.restype = ctypes.c_void_p
    lib.sf2_pool_free.argtypes = [ctypes.c_void_p]
    lib.sf2_pool_set_reward_cfg.argtypes = [ctypes.c_void_p, ctypes.POINTER(RewardCfgC)]
    lib.sf2_pool_set_opp_weights.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.sf2_pool_reset_all.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int32,
    ]
    lib.sf2_pool_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(EpisodeStatsC),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.sf2_record_replay.argtypes = [
        ctypes.c_uint8,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.sf2_record_replay.restype = ctypes.c_int32

    # Hard Schema & Dimension Lock (Truth Gate #6)
    schema = int(lib.sf2_obs_schema_hash())
    if schema != EXPECTED_OBS_SCHEMA_HASH:
        raise RuntimeError(
            f"SF2 obs_schema_hash mismatch! DLL={schema:#018x}, expected={EXPECTED_OBS_SCHEMA_HASH:#018x}"
        )
    if int(lib.sf2_obs_dim()) != OBS_DIM or int(lib.sf2_num_actions()) != NUM_ACTIONS:
        raise RuntimeError("SF2 OBS_DIM / NUM_ACTIONS mismatch with compiled Rust DLL")
    return lib


class RustSf2VecEnv:
    """Zero-copy CUDA-pinned vectorized SF2 environment backed by Rust `FastPool`."""

    def __init__(
        self,
        num_envs: int,
        num_threads: int = 8,
        seed: int = 42,
        *,
        pin_memory: bool = True,
        hp_delta_weight: float = 1.0,
        round_win_reward: float = 1.0,
        match_win_reward: float = 2.0,
        block_bonus: float = 0.0,
        anti_air_bonus: float = 0.0,
        time_penalty: float = 0.0,
        decision_stride: int = 2,
        domain_rand: bool = True,
        ai_latency_jitter_max: int = 2,
        dll_path: Path | str = DEFAULT_DLL,
    ) -> None:
        self.lib = load_sf2_lib(dll_path)
        self.engine_git_sha: str = self.lib.sf2_engine_git_sha().decode()
        self.obs_schema_hash: int = int(self.lib.sf2_obs_schema_hash())
        self.num_envs = num_envs
        self.cfg = RewardCfgC(
            hp_delta_weight=hp_delta_weight,
            round_win_reward=round_win_reward,
            match_win_reward=match_win_reward,
            block_bonus=block_bonus,
            anti_air_bonus=anti_air_bonus,
            time_penalty=time_penalty,
            decision_stride=decision_stride,
            domain_rand_enabled=1 if domain_rand else 0,
            ai_latency_jitter_max=ai_latency_jitter_max,
        )
        self._pool = self.lib.sf2_pool_new(num_envs, num_threads, seed, ctypes.byref(self.cfg))
        if not self._pool:
            raise RuntimeError("sf2_pool_new returned NULL")

        use_pin = pin_memory and torch.cuda.is_available()
        self.obs_t = torch.zeros((num_envs, OBS_DIM), dtype=torch.float32, pin_memory=use_pin)
        self.mask_t = torch.zeros((num_envs,), dtype=torch.int32, pin_memory=use_pin)
        self.rew_t = torch.zeros((num_envs,), dtype=torch.float32, pin_memory=use_pin)
        self.done_t = torch.zeros((num_envs,), dtype=torch.uint8, pin_memory=use_pin)
        self.act_t = torch.zeros((num_envs,), dtype=torch.uint8, pin_memory=use_pin)

        self._obs_np = self.obs_t.numpy()
        self._mask_np = self.mask_t.numpy().view(np.uint32)
        self._rew_np = self.rew_t.numpy()
        self._done_np = self.done_t.numpy()
        self._act_np = self.act_t.numpy()

        self._stats_buf = (EpisodeStatsC * num_envs)()
        self._stats_valid = np.zeros((num_envs,), dtype=np.uint8)

        self._obs_ptr = self._obs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._mask_ptr = self._mask_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        self._rew_ptr = self._rew_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._done_ptr = self._done_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._act_ptr = self._act_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._valid_ptr = self._stats_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    def set_opp_weights(self, weights: list[float] | np.ndarray) -> None:
        arr = np.asarray(weights, dtype=np.float32)
        assert arr.shape == (NUM_CHARS,)
        self.lib.sf2_pool_set_opp_weights(self._pool, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    def set_reward_cfg(self, **kwargs: float | int) -> None:
        for k, v in kwargs.items():
            setattr(self.cfg, k, v)
        self.lib.sf2_pool_set_reward_cfg(self._pool, ctypes.byref(self.cfg))

    def reset(self, forced_opp: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
        self.lib.sf2_pool_reset_all(self._pool, self._obs_ptr, self._mask_ptr, forced_opp)
        return self.obs_t, self.mask_t

    def step(
        self, actions: np.ndarray | torch.Tensor, collect_stats: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
        if isinstance(actions, torch.Tensor):
            self.act_t.copy_(actions.to(dtype=torch.uint8, non_blocking=False))
        else:
            np.copyto(self._act_np, actions, casting="unsafe")
        self.lib.sf2_pool_step(
            self._pool,
            self._act_ptr,
            self._obs_ptr,
            self._mask_ptr,
            self._rew_ptr,
            self._done_ptr,
            self._stats_buf if collect_stats else None,
            self._valid_ptr if collect_stats else None,
        )
        completed: list[dict] = []
        if collect_stats:
            idxs = np.nonzero(self._stats_valid)[0]
            for i in idxs:
                st = self._stats_buf[int(i)]
                completed.append({
                    "opponent_id": int(st.opponent_id),
                    "match_won": int(st.match_won),
                    "rounds_won": int(st.rounds_won),
                    "rounds_lost": int(st.rounds_lost),
                    "total_frames": int(st.total_frames),
                    "dmg_dealt": int(st.dmg_dealt),
                    "dmg_taken": int(st.dmg_taken),
                    "chip_dealt": int(st.chip_dealt),
                    "chip_taken": int(st.chip_taken),
                    "blocks": int(st.blocks),
                    "specials_fired": int(st.specials_fired),
                    "anti_airs": int(st.anti_airs),
                    "throws_landed": int(st.throws_landed),
                    "dizzies_inflicted": int(st.dizzies_inflicted),
                    "dizzies_suffered": int(st.dizzies_suffered),
                    "timeouts": int(st.timeouts),
                })
        return self.obs_t, self.mask_t, self.rew_t, self.done_t, completed

    def record_replay(self, opponent_id: int, seed: int, actions: np.ndarray, label: str, out_path: Path | str) -> None:
        arr = np.ascontiguousarray(actions, dtype=np.uint8)
        rc = self.lib.sf2_record_replay(
            opponent_id,
            seed,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            len(arr),
            label.encode(),
            str(out_path).encode(),
        )
        if rc != 0:
            raise RuntimeError(f"sf2_record_replay failed with rc={rc}")

    def close(self) -> None:
        if getattr(self, "_pool", None):
            self.lib.sf2_pool_free(self._pool)
            self._pool = None

    def __del__(self) -> None:
        self.close()
