//! `sf2-py`: Zero-JSON `#[repr(C)]` C-ABI exposing `FastPool`, `engine_git_sha`,
//! `obs_schema_hash`, and `.sf2replay` recording directly to Python `ctypes` + CUDA-pinned buffers.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::slice;

use sf2_defs::{NUM_ACTIONS, NUM_CHARS, OBS_DIM, OBS_SCHEMA_HASH};
use sf2_env::{record_replay_json, EpisodeStats, FastPool, RewardCfg};

const GIT_SHA: &str = concat!(env!("SF2_ENGINE_GIT_SHA"), "\0");

#[no_mangle]
pub extern "C" fn sf2_engine_git_sha() -> *const c_char {
    GIT_SHA.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn sf2_obs_schema_hash() -> u64 {
    OBS_SCHEMA_HASH
}

#[no_mangle]
pub extern "C" fn sf2_obs_dim() -> u32 {
    OBS_DIM as u32
}

#[no_mangle]
pub extern "C" fn sf2_num_actions() -> u32 {
    NUM_ACTIONS as u32
}

#[no_mangle]
pub extern "C" fn sf2_pool_new(
    num_envs: u32,
    num_threads: u32,
    base_seed: u64,
    cfg: *const RewardCfg,
) -> *mut FastPool {
    let reward_cfg = if cfg.is_null() {
        RewardCfg::default()
    } else {
        unsafe { *cfg }
    };
    let pool = FastPool::new(num_envs as usize, num_threads as usize, base_seed, reward_cfg);
    Box::into_raw(Box::new(pool))
}

#[no_mangle]
pub extern "C" fn sf2_pool_free(pool: *mut FastPool) {
    if !pool.is_null() {
        unsafe {
            drop(Box::from_raw(pool));
        }
    }
}

#[no_mangle]
pub extern "C" fn sf2_pool_set_reward_cfg(pool: *mut FastPool, cfg: *const RewardCfg) {
    if pool.is_null() || cfg.is_null() {
        return;
    }
    unsafe {
        (*pool).set_reward_cfg(*cfg);
    }
}

#[no_mangle]
pub extern "C" fn sf2_pool_set_opp_weights(pool: *mut FastPool, weights_ptr: *const f32) {
    if pool.is_null() || weights_ptr.is_null() {
        return;
    }
    unsafe {
        let sl = slice::from_raw_parts(weights_ptr, NUM_CHARS);
        let mut arr = [0.0f32; NUM_CHARS];
        arr.copy_from_slice(sl);
        (*pool).set_opp_weights(arr);
    }
}

#[no_mangle]
pub extern "C" fn sf2_pool_reset_all(
    pool: *mut FastPool,
    obs_ptr: *mut f32,
    masks_ptr: *mut u32,
    forced_opp: i32,
) {
    if pool.is_null() || obs_ptr.is_null() || masks_ptr.is_null() {
        return;
    }
    unsafe {
        let p = &mut *pool;
        let obs = slice::from_raw_parts_mut(obs_ptr, p.num_envs * OBS_DIM);
        let masks = slice::from_raw_parts_mut(masks_ptr, p.num_envs);
        p.reset_all(obs, masks, forced_opp);
    }
}

#[no_mangle]
pub extern "C" fn sf2_pool_step(
    pool: *mut FastPool,
    actions_ptr: *const u8,
    obs_ptr: *mut f32,
    masks_ptr: *mut u32,
    rewards_ptr: *mut f32,
    dones_ptr: *mut u8,
    stats_ptr: *mut EpisodeStats,
    stats_valid_ptr: *mut u8,
) {
    if pool.is_null()
        || actions_ptr.is_null()
        || obs_ptr.is_null()
        || masks_ptr.is_null()
        || rewards_ptr.is_null()
        || dones_ptr.is_null()
    {
        return;
    }
    unsafe {
        let p = &mut *pool;
        let n = p.num_envs;
        let actions = slice::from_raw_parts(actions_ptr, n);
        let obs = slice::from_raw_parts_mut(obs_ptr, n * OBS_DIM);
        let masks = slice::from_raw_parts_mut(masks_ptr, n);
        let rewards = slice::from_raw_parts_mut(rewards_ptr, n);
        let dones = slice::from_raw_parts_mut(dones_ptr, n);
        let stats_opt = if stats_ptr.is_null() {
            None
        } else {
            Some(slice::from_raw_parts_mut(stats_ptr, n))
        };
        let valid_opt = if stats_valid_ptr.is_null() {
            None
        } else {
            Some(slice::from_raw_parts_mut(stats_valid_ptr, n))
        };
        p.step_all(actions, obs, masks, rewards, dones, stats_opt, valid_opt);
    }
}

/// Write a deterministic `.sf2replay` JSON file to `out_path` from an action array. Returns 0 on success.
#[no_mangle]
pub extern "C" fn sf2_record_replay(
    opponent_id: u8,
    seed: u64,
    actions_ptr: *const u8,
    num_actions: u32,
    policy_label_ptr: *const c_char,
    out_path_ptr: *const c_char,
) -> i32 {
    if actions_ptr.is_null() || policy_label_ptr.is_null() || out_path_ptr.is_null() {
        return -1;
    }
    unsafe {
        let actions = slice::from_raw_parts(actions_ptr, num_actions as usize);
        let label = CStr::from_ptr(policy_label_ptr).to_str().unwrap_or("policy");
        let path = match CStr::from_ptr(out_path_ptr).to_str() {
            Ok(s) => s,
            Err(_) => return -2,
        };
        let sha = env!("SF2_ENGINE_GIT_SHA");
        let json = record_replay_json(opponent_id, seed, actions, label, sha);
        match std::fs::write(path, json) {
            Ok(_) => 0,
            Err(_) => -3,
        }
    }
}

/// Free a C string if ever needed.
#[no_mangle]
pub extern "C" fn sf2_free_cstring(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}
