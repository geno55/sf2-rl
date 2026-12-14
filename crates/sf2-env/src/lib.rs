//! `sf2-env`: Vectorized SF2 RL environment, custom spin-wait `FastPool`,
//! 72-dim facing-normalized `ObsAdapter`, 29-action legal mask, and `.sf2replay` recorder.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use sf2_defs::*;
use sf2_sim::{DomainRandCfg, FighterFsm, FighterState, FrameEvents, Rng, SimState};

/// Reward shaping configuration (annealable from dense HP-delta -> pure outcome win/loss).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RewardCfg {
    pub hp_delta_weight: f32,      // e.g. 1.0 (scaled per 176 HP)
    pub round_win_reward: f32,     // e.g. 1.0
    pub match_win_reward: f32,     // e.g. 2.0
    pub block_bonus: f32,          // e.g. 0.0 (shadow-logged / annealed to 0)
    pub anti_air_bonus: f32,       // e.g. 0.0
    pub time_penalty: f32,         // e.g. 0.0
    pub decision_stride: u32,      // default 2 frames (30 Hz)
    pub domain_rand_enabled: u32,  // 0 or 1
    pub ai_latency_jitter_max: u32,// 0..2 frames
}

impl Default for RewardCfg {
    fn default() -> Self {
        Self {
            hp_delta_weight: 1.0,
            round_win_reward: 1.0,
            match_win_reward: 2.0,
            block_bonus: 0.0,
            anti_air_bonus: 0.0,
            time_penalty: 0.0,
            decision_stride: 2,
            domain_rand_enabled: 1,
            ai_latency_jitter_max: 2,
        }
    }
}

/// Episode-level diagnostic summary written out on episode completion (feeds Behavior Runner!).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct EpisodeStats {
    pub opponent_id: u32,
    pub match_won: u32,
    pub rounds_won: u32,
    pub rounds_lost: u32,
    pub total_frames: u32,
    pub dmg_dealt: i32,
    pub dmg_taken: i32,
    pub chip_dealt: i32,
    pub chip_taken: i32,
    pub blocks: u32,
    pub specials_fired: u32,
    pub anti_airs: u32,
    pub throws_landed: u32,
    pub dizzies_inflicted: u32,
    pub dizzies_suffered: u32,
    pub timeouts: u32,
}

#[inline]
fn fsm_bucket(f: &FighterState) -> usize {
    match f.fsm {
        FighterFsm::IdleWalk => 0,
        FighterFsm::Crouch => 1,
        FighterFsm::Jump => 2,
        FighterFsm::Normal => 3,
        FighterFsm::Special => 4,
        FighterFsm::Hitstun | FighterFsm::Guard | FighterFsm::Knockdown => 5,
        FighterFsm::Dizzy => 6,
    }
}

/// Extract exact 72-dim normalized `f32` observation (matches Python `ObsAdapter` bit-for-bit!).
pub fn extract_obs(sim: &SimState, out: &mut [f32]) {
    debug_assert!(out.len() >= OBS_DIM);
    for v in out.iter_mut().take(OBS_DIM) {
        *v = 0.0;
    }

    let p1 = &sim.f[0];
    let p2 = &sim.f[1];
    let fs = p1.facing as f32;
    let dx_world = (p2.x() - p1.x()) as f32;
    let rel_dx = fs * dx_world;
    let h1 = ((GROUND_Y - p1.y()) as f32) / 128.0;
    let h2 = ((GROUND_Y - p2.y()) as f32) / 128.0;

    // [0..10] Facing & Relative Geometry
    out[0] = fs;
    out[1] = (rel_dx / 256.0).clamp(-1.5, 1.5);
    out[2] = (dx_world.abs() / 256.0).clamp(0.0, 1.5);
    out[3] = h1.clamp(-0.5, 1.5);
    out[4] = h2.clamp(-0.5, 1.5);
    out[5] = (h2 - h1).clamp(-1.5, 1.5);
    out[6] = (fs * (p1.vx_fp as f32 / 256.0) / 4.0).clamp(-2.0, 2.0);
    out[7] = ((p1.vy_fp as f32 / 256.0) / 8.0).clamp(-2.0, 2.0);
    out[8] = (fs * (p2.vx_fp as f32 / 256.0) / 4.0).clamp(-2.0, 2.0);
    out[9] = ((p2.vy_fp as f32 / 256.0) / 8.0).clamp(-2.0, 2.0);

    // [10..16] Wall & Camera Margins
    let m1 = p1.spec().wall_margin;
    let stage_min = CAM_MIN_X + m1;
    let stage_max = CAM_MAX_X + SCREEN_W - m1;
    let cam_min = sim.cam_x + m1;
    let cam_max = sim.cam_x + SCREEN_W - m1;
    let (d_back_w, d_front_w, d_back_e, d_front_e, self_c, opp_c) = if p1.facing >= 0 {
        (
            (p1.x() - stage_min) as f32,
            (stage_max - p1.x()) as f32,
            (p1.x() - cam_min) as f32,
            (cam_max - p1.x()) as f32,
            if p1.wall_contact == 1 { 1.0 } else { 0.0 },
            if p2.wall_contact == 2 { 1.0 } else { 0.0 },
        )
    } else {
        (
            (stage_max - p1.x()) as f32,
            (p1.x() - stage_min) as f32,
            (cam_max - p1.x()) as f32,
            (p1.x() - cam_min) as f32,
            if p1.wall_contact == 2 { 1.0 } else { 0.0 },
            if p2.wall_contact == 1 { 1.0 } else { 0.0 },
        )
    };
    out[10] = (d_back_w / 256.0).clamp(0.0, 2.0);
    out[11] = (d_front_w / 256.0).clamp(0.0, 2.0);
    out[12] = (d_back_e / 256.0).clamp(0.0, 1.5);
    out[13] = (d_front_e / 256.0).clamp(0.0, 1.5);
    out[14] = self_c;
    out[15] = opp_c;

    // [16..27] Vitals, Stun & Guard
    let hp1 = (p1.hp.clamp(0, MAX_HP) as f32) / (MAX_HP as f32);
    let hp2 = (p2.hp.clamp(0, MAX_HP) as f32) / (MAX_HP as f32);
    out[16] = hp1;
    out[17] = hp2;
    out[18] = hp1 - hp2;
    out[19] = ((p1.stun_meter as f32) / (STUN_THRESHOLD as f32)).clamp(0.0, 1.0);
    out[20] = ((p2.stun_meter as f32) / (STUN_THRESHOLD as f32)).clamp(0.0, 1.0);
    out[21] = if p1.fsm == FighterFsm::Dizzy { 1.0 } else { 0.0 };
    out[22] = if p2.fsm == FighterFsm::Dizzy { 1.0 } else { 0.0 };
    out[23] = if p1.fsm == FighterFsm::Guard { 1.0 } else { 0.0 };
    out[24] = if p2.fsm == FighterFsm::Guard { 1.0 } else { 0.0 };
    out[25] = if p1.is_invuln() { 1.0 } else { 0.0 };
    out[26] = if p2.is_invuln() { 1.0 } else { 0.0 };

    // [27..38] Self Action FSM (11)
    out[27 + fsm_bucket(p1)] = 1.0;
    out[34] = if p1.is_attacking() { 1.0 } else { 0.0 };
    out[35] = if p1.is_airborne() { 1.0 } else { 0.0 };
    out[36] = if p1.active_hitbox().is_some() { 1.0 } else { 0.0 };
    out[37] = (sim.p1_act_q.remaining() as f32) / 6.0;

    // [38..48] Opponent Action FSM (10)
    out[38 + fsm_bucket(p2)] = 1.0;
    out[45] = if p2.is_attacking() { 1.0 } else { 0.0 };
    out[46] = if p2.is_airborne() { 1.0 } else { 0.0 };
    out[47] = if p2.active_hitbox().is_some() { 1.0 } else { 0.0 };

    // [48..57] Projectile Slots (9)
    let pr0 = &sim.projs[0];
    if pr0.active {
        out[51] = 1.0;
        if pr0.live {
            out[48] = 1.0;
            out[49] = (fs * ((pr0.x() - p1.x()) as f32) / 256.0).clamp(-1.5, 1.5);
            out[50] = (((GROUND_Y - pr0.y) as f32) / 128.0).clamp(-0.5, 1.5);
        }
    }
    let pr1 = &sim.projs[1];
    if pr1.active {
        out[56] = 1.0;
        if pr1.live {
            out[52] = 1.0;
            out[53] = (fs * ((pr1.x() - p1.x()) as f32) / 256.0).clamp(-1.5, 1.5);
            out[54] = (((GROUND_Y - pr1.y) as f32) / 128.0).clamp(-0.5, 1.5);
            out[55] = (fs * (pr1.vx_fp as f32 / 256.0) / 4.0).clamp(-2.0, 2.0);
        }
    }

    // [57..60] Match Context (3)
    out[57] = (sim.timer_seconds() as f32) / 99.0;
    out[58] = (p1.rounds_won as f32) / 2.0;
    out[59] = (p2.rounds_won as f32) / 2.0;

    // [60..72] Opponent ID One-Hot (12)
    let oid = (sim.opponent_id as usize).min(NUM_CHARS - 1);
    out[60 + oid] = 1.0;

    // [72..80] De-aliased Knockdown, Timers, Crouch, Opponent Move ID/Strength & Hitstop (8)
    out[72] = if p1.fsm == FighterFsm::Knockdown { 1.0 } else { 0.0 };
    out[73] = if p2.fsm == FighterFsm::Knockdown { 1.0 } else { 0.0 };
    out[74] = (p1.move_frame.max(p1.hitstun_timer).max(p1.blockstun_timer) as f32 / 32.0).clamp(0.0, 2.0);
    out[75] = (p2.move_frame.max(p2.hitstun_timer).max(p2.blockstun_timer) as f32 / 32.0).clamp(0.0, 2.0);
    out[76] = if p2.is_crouching() { 1.0 } else { 0.0 };
    out[77] = if p2.is_attacking() { ((p2.move_id as u8) as f32 / 46.0).clamp(0.0, 1.0) } else { 0.0 };
    out[78] = if p2.is_attacking() { (MOVE_SPECS[p2.move_id as usize].strength as u8 as f32) / 3.0 } else { 0.0 };
    out[79] = if sim.hitstop > 0 { 1.0 } else { 0.0 };
}

/// Compute 29-bit legal action mask (prevents action conflation: masks Hadouken when own slot busy,
/// masks grounded specials & throws while airborne).
#[inline]
pub fn legal_action_mask(sim: &SimState) -> u32 {
    let mut mask: u32 = (1u32 << NUM_ACTIONS) - 1;
    let p1 = &sim.f[0];
    if sim.projs[0].active {
        // Mask HADOUKEN_LP/MP/HP (23, 24, 25) so policy never silently degrades into whiffed st.P
        mask &= !((1u32 << 23) | (1u32 << 24) | (1u32 << 25));
    }
    if p1.is_airborne() {
        // Mask crouching normals (15..20), throws (21..22), and grounded specials (23..28)
        mask &= !(((1u32 << 14) - 1) << 15);
    }
    mask
}

/// Single RL environment wrapping `SimState` with auto-reset and episode stats.
#[derive(Clone)]
pub struct Sf2Env {
    pub sim: SimState,
    pub cfg: RewardCfg,
    pub rng: Rng,
    pub opp_weights: [f32; NUM_CHARS],
    pub fixed_opp: Option<u8>,
    pub stats: EpisodeStats,
}

impl Sf2Env {
    pub fn new(seed: u64, cfg: RewardCfg) -> Self {
        let mut rng = Rng::new(seed);
        // Default uniform over the 11 Arcade opponents (1..11; Ryu=0 has weight 0 in Arcade!)
        let mut weights = [1.0f32; NUM_CHARS];
        weights[0] = 0.0;
        let opp = Self::sample_opp(&mut rng, &weights);
        let dr = DomainRandCfg {
            enabled: cfg.domain_rand_enabled != 0,
            ai_latency_jitter_max: cfg.ai_latency_jitter_max as u8,
            start_delay_jitter: 0,
        };
        let sim = SimState::new(opp, rng.next_u64(), dr);
        Self {
            sim,
            cfg,
            rng,
            opp_weights: weights,
            fixed_opp: None,
            stats: EpisodeStats { opponent_id: opp as u32, ..Default::default() },
        }
    }

    fn sample_opp(rng: &mut Rng, weights: &[f32; NUM_CHARS]) -> u8 {
        let sum: f32 = weights.iter().sum();
        if sum <= 0.0 {
            return 1 + (rng.next_u8() % 11);
        }
        let mut r = ((rng.next_u64() as f64) / (u64::MAX as f64)) as f32 * sum;
        for (i, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return i as u8;
            }
        }
        11
    }

    pub fn reset(&mut self, forced_opp: Option<u8>) {
        let opp = forced_opp.or(self.fixed_opp).unwrap_or_else(|| Self::sample_opp(&mut self.rng, &self.opp_weights));
        let dr = DomainRandCfg {
            enabled: self.cfg.domain_rand_enabled != 0,
            ai_latency_jitter_max: self.cfg.ai_latency_jitter_max as u8,
            start_delay_jitter: 0,
        };
        self.sim = SimState::new(opp, self.rng.next_u64(), dr);
        self.stats = EpisodeStats { opponent_id: opp as u32, ..Default::default() };
    }

    pub fn step(&mut self, action: u8, obs_out: &mut [f32]) -> (f32, bool, u32, Option<EpisodeStats>) {
        let stride = self.cfg.decision_stride.max(1).min(4) as usize;
        let ev: FrameEvents = self.sim.step_action(action, stride);

        // Accumulate episode diagnostics
        self.stats.total_frames += stride as u32;
        self.stats.dmg_dealt += ev.p1_dmg_dealt;
        self.stats.dmg_taken += ev.p1_dmg_taken;
        self.stats.chip_dealt += ev.p1_chip_dealt;
        self.stats.chip_taken += ev.p1_chip_taken;
        if ev.p1_blocked_hit { self.stats.blocks += 1; }
        if ev.p1_special_fired { self.stats.specials_fired += 1; }
        if ev.p1_anti_air_hit { self.stats.anti_airs += 1; }
        if ev.p1_throw_landed { self.stats.throws_landed += 1; }
        if ev.p1_inflicted_dizzy { self.stats.dizzies_inflicted += 1; }
        if ev.p1_suffered_dizzy { self.stats.dizzies_suffered += 1; }
        if ev.round_ended {
            if ev.round_winner > 0 { self.stats.rounds_won += 1; }
            else if ev.round_winner < 0 { self.stats.rounds_lost += 1; }
            if self.sim.round_frames >= ROUND_MAX_FRAMES { self.stats.timeouts += 1; }
        }

        // Compute clean zero-sum shaped + terminal-once reward
        let mut reward = self.cfg.hp_delta_weight * ((ev.p1_dmg_dealt - ev.p1_dmg_taken) as f32 / (MAX_HP as f32));
        if ev.p1_blocked_hit { reward += self.cfg.block_bonus; }
        if ev.p1_anti_air_hit { reward += self.cfg.anti_air_bonus; }
        reward -= self.cfg.time_penalty;

        if ev.round_ended {
            reward += (ev.round_winner as f32) * self.cfg.round_win_reward;
        }
        let mut done = false;
        let mut finished_stats = None;
        if ev.match_ended {
            done = true;
            self.stats.match_won = if ev.match_winner > 0 { 1 } else { 0 };
            reward += (ev.match_winner as f32) * self.cfg.match_win_reward;
            finished_stats = Some(self.stats);
            // Auto-reset immediately so next observation is fresh Match Frame 0
            self.reset(None);
        }

        extract_obs(&self.sim, obs_out);
        let mask = legal_action_mask(&self.sim);
        (reward, done, mask, finished_stats)
    }
}

/// 128-byte cache-line-aligned worker command slot to prevent false sharing.
#[repr(align(128))]
struct WorkerSlot {
    epoch: AtomicUsize,
    done_epoch: AtomicUsize,
}

struct SharedBatchPtrs {
    actions_ptr: usize,
    obs_ptr: usize,
    masks_ptr: usize,
    rewards_ptr: usize,
    dones_ptr: usize,
    stats_ptr: usize,
    stats_valid_ptr: usize,
    mode: u8, // 0 = step, 1 = reset, 2 = update_cfg, 3 = update_weights
    new_cfg: RewardCfg,
    new_weights: [f32; NUM_CHARS],
    forced_opp: i32, // -1 = sample
}

struct PoolShared {
    shutdown: AtomicBool,
    slots: Vec<WorkerSlot>,
    batch: UnsafeCell<SharedBatchPtrs>,
}

unsafe impl Sync for PoolShared {}
unsafe impl Send for PoolShared {}

/// Custom spin-wait `FastPool` stepping `N` independent `Sf2Env`s with zero allocator churn.
pub struct FastPool {
    pub num_envs: usize,
    pub num_threads: usize,
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
    epoch: usize,
}

impl FastPool {
    pub fn new(num_envs: usize, num_threads: usize, base_seed: u64, cfg: RewardCfg) -> Self {
        let num_threads = num_threads.max(1).min(num_envs.max(1));
        let mut slots = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            slots.push(WorkerSlot {
                epoch: AtomicUsize::new(0),
                done_epoch: AtomicUsize::new(0),
            });
        }
        let shared = Arc::new(PoolShared {
            shutdown: AtomicBool::new(false),
            slots,
            batch: UnsafeCell::new(SharedBatchPtrs {
                actions_ptr: 0,
                obs_ptr: 0,
                masks_ptr: 0,
                rewards_ptr: 0,
                dones_ptr: 0,
                stats_ptr: 0,
                stats_valid_ptr: 0,
                mode: 0,
                new_cfg: cfg,
                new_weights: [1.0; NUM_CHARS],
                forced_opp: -1,
            }),
        });

        let mut handles = Vec::with_capacity(num_threads);
        let chunk = (num_envs + num_threads - 1) / num_threads;
        for tid in 0..num_threads {
            let start = (tid * chunk).min(num_envs);
            let end = ((tid + 1) * chunk).min(num_envs);
            let sh = Arc::clone(&shared);
            handles.push(thread::spawn(move || {
                let mut envs: Vec<Sf2Env> = (start..end)
                    .map(|i| Sf2Env::new(base_seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)), cfg))
                    .collect();
                let mut local_epoch = 0usize;
                loop {
                    // Tight spin-wait (eliminates OS futex wakeup latency on short per-step batches!)
                    let mut spins = 0u32;
                    loop {
                        if sh.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                        let target = sh.slots[tid].epoch.load(Ordering::Acquire);
                        if target != local_epoch {
                            local_epoch = target;
                            break;
                        }
                        spins = spins.wrapping_add(1);
                        if spins < 2000 {
                            std::hint::spin_loop();
                        } else {
                            thread::yield_now();
                        }
                    }

                    unsafe {
                        let b = &*sh.batch.get();
                        match b.mode {
                            0 => {
                                let actions = std::slice::from_raw_parts(b.actions_ptr as *const u8, num_envs);
                                let obs = std::slice::from_raw_parts_mut(b.obs_ptr as *mut f32, num_envs * OBS_DIM);
                                let masks = std::slice::from_raw_parts_mut(b.masks_ptr as *mut u32, num_envs);
                                let rewards = std::slice::from_raw_parts_mut(b.rewards_ptr as *mut f32, num_envs);
                                let dones = std::slice::from_raw_parts_mut(b.dones_ptr as *mut u8, num_envs);
                                let stats_out = if b.stats_ptr != 0 {
                                    Some(std::slice::from_raw_parts_mut(b.stats_ptr as *mut EpisodeStats, num_envs))
                                } else {
                                    None
                                };
                                let stats_valid = if b.stats_valid_ptr != 0 {
                                    Some(std::slice::from_raw_parts_mut(b.stats_valid_ptr as *mut u8, num_envs))
                                } else {
                                    None
                                };

                                for (local_i, env) in envs.iter_mut().enumerate() {
                                    let gi = start + local_i;
                                    let (r, d, m, st_opt) = env.step(actions[gi], &mut obs[gi * OBS_DIM..(gi + 1) * OBS_DIM]);
                                    rewards[gi] = r;
                                    dones[gi] = if d { 1 } else { 0 };
                                    masks[gi] = m;
                                    if let (Some(so), Some(sv)) = (stats_out.as_deref(), stats_valid.as_deref()) {
                                        let _ = (so, sv);
                                    }
                                    if let Some(st) = st_opt {
                                        if b.stats_ptr != 0 && b.stats_valid_ptr != 0 {
                                            *(b.stats_ptr as *mut EpisodeStats).add(gi) = st;
                                            *(b.stats_valid_ptr as *mut u8).add(gi) = 1;
                                        }
                                    } else if b.stats_valid_ptr != 0 {
                                        *(b.stats_valid_ptr as *mut u8).add(gi) = 0;
                                    }
                                }
                            }
                            1 => {
                                let obs = std::slice::from_raw_parts_mut(b.obs_ptr as *mut f32, num_envs * OBS_DIM);
                                let masks = std::slice::from_raw_parts_mut(b.masks_ptr as *mut u32, num_envs);
                                let forced = if b.forced_opp >= 0 { Some(b.forced_opp as u8) } else { None };
                                for (local_i, env) in envs.iter_mut().enumerate() {
                                    let gi = start + local_i;
                                    env.fixed_opp = forced;
                                    env.reset(forced);
                                    extract_obs(&env.sim, &mut obs[gi * OBS_DIM..(gi + 1) * OBS_DIM]);
                                    masks[gi] = legal_action_mask(&env.sim);
                                }
                            }
                            2 => {
                                for env in envs.iter_mut() {
                                    env.cfg = b.new_cfg;
                                }
                            }
                            3 => {
                                for env in envs.iter_mut() {
                                    env.opp_weights = b.new_weights;
                                }
                            }
                            _ => {}
                        }
                    }

                    sh.slots[tid].done_epoch.store(local_epoch, Ordering::Release);
                }
            }));
        }

        Self { num_envs, num_threads, shared, handles, epoch: 0 }
    }

    fn dispatch(&mut self) {
        self.epoch += 1;
        let target = self.epoch;
        for tid in 0..self.num_threads {
            self.shared.slots[tid].epoch.store(target, Ordering::Release);
        }
        for tid in 0..self.num_threads {
            while self.shared.slots[tid].done_epoch.load(Ordering::Acquire) != target {
                std::hint::spin_loop();
            }
        }
    }

    pub fn reset_all(&mut self, obs: &mut [f32], masks: &mut [u32], forced_opp: i32) {
        assert_eq!(obs.len(), self.num_envs * OBS_DIM);
        assert_eq!(masks.len(), self.num_envs);
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.mode = 1;
            b.obs_ptr = obs.as_mut_ptr() as usize;
            b.masks_ptr = masks.as_mut_ptr() as usize;
            b.forced_opp = forced_opp;
        }
        self.dispatch();
    }

    pub fn set_reward_cfg(&mut self, cfg: RewardCfg) {
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.mode = 2;
            b.new_cfg = cfg;
        }
        self.dispatch();
    }

    pub fn set_opp_weights(&mut self, weights: [f32; NUM_CHARS]) {
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.mode = 3;
            b.new_weights = weights;
        }
        self.dispatch();
    }

    pub fn step_all(
        &mut self,
        actions: &[u8],
        obs: &mut [f32],
        masks: &mut [u32],
        rewards: &mut [f32],
        dones: &mut [u8],
        stats_out: Option<&mut [EpisodeStats]>,
        stats_valid: Option<&mut [u8]>,
    ) {
        assert_eq!(actions.len(), self.num_envs);
        assert_eq!(obs.len(), self.num_envs * OBS_DIM);
        assert_eq!(masks.len(), self.num_envs);
        assert_eq!(rewards.len(), self.num_envs);
        assert_eq!(dones.len(), self.num_envs);
        unsafe {
            let b = &mut *self.shared.batch.get();
            b.mode = 0;
            b.actions_ptr = actions.as_ptr() as usize;
            b.obs_ptr = obs.as_mut_ptr() as usize;
            b.masks_ptr = masks.as_mut_ptr() as usize;
            b.rewards_ptr = rewards.as_mut_ptr() as usize;
            b.dones_ptr = dones.as_mut_ptr() as usize;
            b.stats_ptr = stats_out.map(|s| s.as_mut_ptr() as usize).unwrap_or(0);
            b.stats_valid_ptr = stats_valid.map(|s| s.as_mut_ptr() as usize).unwrap_or(0);
        }
        self.dispatch();
    }
}

impl Drop for FastPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Format a fighter's frame payload for `.sf2replay` JSON (zero-dep formatter).
fn fmt_fighter_json(f: &FighterState) -> String {
    let hb = f.hurtbox();
    let pb = f.pushbox();
    let ab = match f.active_hitbox() {
        Some(a) => format!("[{},{},{},{}]", a.x0, a.y0, a.x1 - a.x0, a.y1 - a.y0),
        None => "null".to_string(),
    };
    format!(
        "{{\"cid\":{},\"x\":{},\"y\":{},\"facing\":{},\"hp\":{},\"stun\":{},\"dizzy\":{},\"state\":{},\"move\":{},\"rounds\":{},\"atk_box\":{},\"hurt_box\":[{},{},{},{}],\"push_box\":[{},{},{},{}]}}",
        f.char_id, f.x(), f.y(), f.facing, f.hp, f.stun_meter, f.dizzy_timer,
        f.fsm as u8, f.move_id as u8, f.rounds_won, ab,
        hb.x0, hb.y0, hb.x1 - hb.x0, hb.y1 - hb.y0,
        pb.x0, pb.y0, pb.x1 - pb.x0, pb.y1 - pb.y0
    )
}

/// Record a full deterministic `.sf2replay` JSON string from an action sequence (compatible with `sf2-viewer`).
pub fn record_replay_json(
    opponent_id: u8,
    seed: u64,
    actions: &[u8],
    policy_label: &str,
    git_sha: &str,
) -> String {
    let mut sim = SimState::new(opponent_id, seed, DomainRandCfg::default());
    let mut frames_json = Vec::with_capacity(actions.len() + 1);
    let mut events_json = Vec::new();
    let mut frame_idx = 0usize;

    for &act in actions {
        let ev = sim.step_action(act, 2);
        if ev.p1_dmg_dealt > 0 {
            events_json.push(format!(
                "{{\"frame\":{},\"kind\":\"hit\",\"actor\":0,\"move\":\"{}\",\"dmg\":{}}}",
                frame_idx, sim.f[0].move_id as u8, ev.p1_dmg_dealt
            ));
        }
        if ev.p1_dmg_taken > 0 {
            events_json.push(format!(
                "{{\"frame\":{},\"kind\":\"hit\",\"actor\":1,\"move\":\"{}\",\"dmg\":{}}}",
                frame_idx, sim.f[1].move_id as u8, ev.p1_dmg_taken
            ));
        }
        if ev.round_ended {
            events_json.push(format!(
                "{{\"frame\":{},\"kind\":\"round_end\",\"actor\":{},\"move\":\"ko\",\"dmg\":0}}",
                frame_idx, if ev.round_winner > 0 { 0 } else { 1 }
            ));
        }
        let mut projs_s = Vec::new();
        for p in &sim.projs {
            if p.active {
                projs_s.push(format!(
                    "{{\"owner\":{},\"x\":{},\"y\":{},\"facing\":{},\"kind\":{},\"live\":{}}}",
                    p.owner, p.x(), p.y, p.facing, p.kind, p.live
                ));
            }
        }
        let rew = (ev.p1_dmg_dealt - ev.p1_dmg_taken) as f32 / (MAX_HP as f32);
        frames_json.push(format!(
            "{{\"f\":{},\"timer\":{},\"cam_x\":{},\"hitstop\":{},\"p1\":{},\"p2\":{},\"projs\":[{}],\"rl\":{{\"action\":{},\"reward\":{:.4}}}}}",
            frame_idx, sim.timer_seconds(), sim.cam_x, sim.hitstop,
            fmt_fighter_json(&sim.f[0]), fmt_fighter_json(&sim.f[1]),
            projs_s.join(","), act, rew
        ));
        frame_idx += 1;
        if sim.match_over {
            break;
        }
    }

    let outcome = if sim.match_winner > 0 {
        "p1_win"
    } else if sim.match_winner < 0 {
        "p2_win"
    } else {
        "ongoing"
    };
    let opp_name = CHAR_SPECS[(opponent_id as usize).min(NUM_CHARS - 1)].name;
    format!(
        "{{\"meta\":{{\"seed\":{},\"opponent_id\":{},\"opponent_name\":\"{}\",\"difficulty\":7,\"outcome\":\"{}\",\"policy_label\":\"{}\",\"engine_git_sha\":\"{}\",\"obs_schema_hash\":\"0x{:016x}\",\"total_frames\":{}}},\"events\":[{}],\"frames\":[{}]}}",
        seed, opponent_id, opp_name, outcome, policy_label, git_sha, OBS_SCHEMA_HASH,
        frames_json.len(), events_json.join(","), frames_json.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fastpool_parallel_equals_sequential() {
        for &n in &[1usize, 3, 7, 16, 32] {
            let cfg = RewardCfg::default();
            let mut pool = FastPool::new(n, 4, 42, cfg);
            let mut seq: Vec<Sf2Env> = (0..n)
                .map(|i| Sf2Env::new(42u64.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)), cfg))
                .collect();

            let mut obs_p = vec![0.0f32; n * OBS_DIM];
            let mut mask_p = vec![0u32; n];
            let mut rew_p = vec![0.0f32; n];
            let mut done_p = vec![0u8; n];
            pool.reset_all(&mut obs_p, &mut mask_p, 2);

            let mut obs_s = vec![0.0f32; n * OBS_DIM];
            let mut mask_s = vec![0u32; n];
            for i in 0..n {
                seq[i].fixed_opp = Some(2);
                seq[i].reset(Some(2));
                extract_obs(&seq[i].sim, &mut obs_s[i * OBS_DIM..(i + 1) * OBS_DIM]);
                mask_s[i] = legal_action_mask(&seq[i].sim);
            }
            assert_eq!(obs_p, obs_s);
            assert_eq!(mask_p, mask_s);

            for step in 0..50 {
                let acts: Vec<u8> = (0..n).map(|i| ((step * 7 + i * 3) % NUM_ACTIONS) as u8).collect();
                pool.step_all(&acts, &mut obs_p, &mut mask_p, &mut rew_p, &mut done_p, None, None);
                for i in 0..n {
                    let (r, d, m, _) = seq[i].step(acts[i], &mut obs_s[i * OBS_DIM..(i + 1) * OBS_DIM]);
                    assert!((rew_p[i] - r).abs() < 1e-6);
                    assert_eq!(done_p[i], if d { 1 } else { 0 });
                    assert_eq!(mask_p[i], m);
                }
                assert_eq!(obs_p, obs_s, "Parallel vs sequential obs mismatch at n={n}, step={step}");
            }
        }
    }
}
