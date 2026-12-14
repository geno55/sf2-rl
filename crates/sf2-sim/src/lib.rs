//! `sf2-sim`: Pure deterministic 60 Hz Street Fighter II: The World Warrior (SNES) simulator.
//!
//! Zero heap allocations per step, `Copy`-friendly POD state, exact ROM physics,
//! damage/guts/chip/stun/dizzy/hitstop/corner-pushback rules, 65c816 motion parser,
//! and ROM-faithful Level-15 (Difficulty 7) CPU AI across all 12 fighters.

use sf2_defs::*;

/// Fighter primary FSM state (matches ROM WRAM `+0x03`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FighterFsm {
    IdleWalk = 0,
    Crouch = 2,
    Jump = 4,
    Guard = 8,
    Normal = 10,
    Special = 12,
    Hitstun = 14,
    Knockdown = 16,
    Dizzy = 20,
}

/// Fast deterministic xorshift64* PRNG (cross-arch identical).
#[derive(Copy, Clone, Debug)]
pub struct Rng {
    pub state: u64,
}

impl Rng {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self { state: s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    #[inline]
    pub fn range_u32(&mut self, max_excl: u32) -> u32 {
        if max_excl <= 1 {
            return 0;
        }
        (self.next_u64() % (max_excl as u64)) as u32
    }
}

/// Axis-aligned bounding box in world pixel coords (y increases downward, ground = 192).
#[derive(Copy, Clone, Debug, Default)]
pub struct Aabb {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl Aabb {
    #[inline]
    pub const fn from_center(cx: i32, cy: i32, rx: i32, ry: i32) -> Self {
        Self { x0: cx - rx, y0: cy - ry, x1: cx + rx, y1: cy + ry }
    }

    #[inline]
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.x0 < other.x1 && self.x1 > other.x0 && self.y0 < other.y1 && self.y1 > other.y0
    }
}

/// 65c816-faithful special move motion parser (`$01:B692`, `$07:9843` min 8f window).
#[derive(Copy, Clone, Debug, Default)]
pub struct MotionParser {
    pub qcf_stage: u8,
    pub qcf_timer: u8,
    pub dp_stage: u8,
    pub dp_timer: u8,
    pub qcb_stage: u8,
    pub qcb_timer: u8,
    pub prev_btn: u8,
}

impl MotionParser {
    /// Update parser with facing-relative dir bits (0x01=B, 0x02=F, 0x04=D, 0x08=U) and 6-button byte.
    /// Priority matches ROM `$01:BF37`: Tatsumaki > Shoryuken > Hadouken.
    pub fn update(&mut self, dir: u8, btn: u8) -> Option<MoveId> {
        let rising = btn & !self.prev_btn;
        let falling = self.prev_btn & !btn; // Negative edge supported by ROM ($01:B711)!
        let edge = rising | falling;
        self.prev_btn = btn;

        // Tick timers
        if self.qcf_timer > 0 { self.qcf_timer -= 1; } else { self.qcf_stage = 0; }
        if self.dp_timer > 0 { self.dp_timer -= 1; } else { self.dp_stage = 0; }
        if self.qcb_timer > 0 { self.qcb_timer -= 1; } else { self.qcb_stage = 0; }

        let d = dir & 0x0F;
        let win = MOTION_MIN_WINDOW_FRAMES + 2; // 10f mean ROM window

        // 1. QCB (Tatsumaki): D(4) -> D+B(5) -> B(1)
        match self.qcb_stage {
            0 if d == 0x04 => { self.qcb_stage = 1; self.qcb_timer = win; }
            1 if d == 0x05 => { self.qcb_stage = 2; self.qcb_timer = win; }
            2 if d == 0x01 => { self.qcb_stage = 3; self.qcb_timer = win; }
            _ => {}
        }

        // 2. DP (Shoryuken): F(2) -> D(4) -> D+F(6)
        match self.dp_stage {
            0 if d == 0x02 => { self.dp_stage = 1; self.dp_timer = win; }
            1 if d == 0x04 => { self.dp_stage = 2; self.dp_timer = win; }
            2 if d == 0x06 => { self.dp_stage = 3; self.dp_timer = win; }
            _ => {}
        }

        // 3. QCF (Hadouken): D(4) -> D+F(6) -> F(2)
        match self.qcf_stage {
            0 if d == 0x04 => { self.qcf_stage = 1; self.qcf_timer = win; }
            1 if d == 0x06 => { self.qcf_stage = 2; self.qcf_timer = win; }
            2 if d == 0x02 => { self.qcf_stage = 3; self.qcf_timer = win; }
            _ => {}
        }

        // Check button triggers in exact ROM priority order: Tatsu > Shoryuken > Hadouken
        // Button bits: 0x01=LP, 0x02=MP, 0x04=HP, 0x10=LK, 0x20=MK, 0x40=HK
        let kick_edge = edge & 0x70;
        let punch_edge = edge & 0x07;

        if self.qcb_stage == 3 && kick_edge != 0 {
            self.qcb_stage = 0;
            return Some(if (kick_edge & 0x40) != 0 { MoveId::TatsuHk } else { MoveId::TatsuLk });
        }
        if self.dp_stage == 3 && punch_edge != 0 {
            self.dp_stage = 0;
            return Some(if (punch_edge & 0x04) != 0 { MoveId::ShoryukenHp } else { MoveId::ShoryukenLp });
        }
        if self.qcf_stage == 3 && punch_edge != 0 {
            self.qcf_stage = 0;
            if (punch_edge & 0x01) != 0 {
                return Some(MoveId::HadoukenLp);
            } else if (punch_edge & 0x02) != 0 {
                return Some(MoveId::HadoukenMp);
            } else {
                return Some(MoveId::HadoukenHp);
            }
        }
        None
    }

    #[inline]
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Shared 29-action -> legal 60 Hz SNES joypad translator (identical in Rust & Python!).
#[derive(Copy, Clone, Debug, Default)]
pub struct ActionToJoypad {
    pub queue: [u16; 6],
    pub q_len: u8,
    pub q_idx: u8,
    pub locked_facing: i8,
    pub active_special_action: u8,
}

impl ActionToJoypad {
    #[inline]
    pub fn is_busy(&self) -> bool {
        self.q_idx < self.q_len
    }

    #[inline]
    pub fn remaining(&self) -> u8 {
        self.q_len.saturating_sub(self.q_idx)
    }

    #[inline]
    pub fn abort(&mut self) {
        self.q_len = 0;
        self.q_idx = 0;
        self.active_special_action = 0;
    }

    /// Translate facing-relative action `0..28` into `k` frames (2 frames per RL step) of legal SNES joypad bits.
    pub fn enqueue_or_step(&mut self, action: u8, facing: i8, stride: usize) -> [u16; 4] {
        let mut out = [0u16; 4];
        let fwd = if facing >= 0 { JOY_RIGHT } else { JOY_LEFT };
        let back = if facing >= 0 { JOY_LEFT } else { JOY_RIGHT };

        // If a special sequence is already queued, consume from it first
        if !self.is_busy() && action >= 23 && action <= 28 {
            self.locked_facing = facing;
            self.active_special_action = action;
            self.q_idx = 0;
            self.q_len = 6;
            match action {
                23 => { // HADOUKEN_LP: D:2, D+F:2, F+LP:2
                    self.queue = [JOY_DOWN, JOY_DOWN, JOY_DOWN | fwd, JOY_DOWN | fwd, fwd | JOY_LP, fwd];
                }
                24 => { // HADOUKEN_MP
                    self.queue = [JOY_DOWN, JOY_DOWN, JOY_DOWN | fwd, JOY_DOWN | fwd, fwd | JOY_MP, fwd];
                }
                25 => { // HADOUKEN_HP
                    self.queue = [JOY_DOWN, JOY_DOWN, JOY_DOWN | fwd, JOY_DOWN | fwd, fwd | JOY_HP, fwd];
                }
                26 => { // SHORYUKEN_LP: F:2, D:2, D+F+LP:2
                    self.queue = [fwd, fwd, JOY_DOWN, JOY_DOWN, JOY_DOWN | fwd | JOY_LP, JOY_DOWN | fwd];
                }
                27 => { // SHORYUKEN_HP
                    self.queue = [fwd, fwd, JOY_DOWN, JOY_DOWN, JOY_DOWN | fwd | JOY_HP, JOY_DOWN | fwd];
                }
                _ => { // 28: TATSU_LK: D:2, D+B:2, B+LK:2
                    self.queue = [JOY_DOWN, JOY_DOWN, JOY_DOWN | back, JOY_DOWN | back, back | JOY_LK, back];
                }
            }
        }

        if self.is_busy() {
            for slot in out.iter_mut().take(stride) {
                if self.q_idx < self.q_len {
                    *slot = self.queue[self.q_idx as usize] & JOY_LEGAL_COMBAT_MASK;
                    self.q_idx += 1;
                } else {
                    *slot = 0;
                }
            }
            if !self.is_busy() {
                self.active_special_action = 0;
            }
            return out;
        }

        // Instantaneous movement, gap-free guard, normals, and throws (rising-edge frame 0, release frame 1)
        let (f0, f1) = match action {
            0 => (0, 0),
            1 => (fwd, fwd),
            2 => (back, back),                     // gap-free stand block
            3 => (JOY_DOWN, JOY_DOWN),
            4 => (JOY_DOWN | back, JOY_DOWN | back), // gap-free crouch block
            5 => (JOY_DOWN | fwd, JOY_DOWN | fwd),
            6 => (JOY_UP, JOY_UP),
            7 => (JOY_UP | fwd, JOY_UP | fwd),
            8 => (JOY_UP | back, JOY_UP | back),
            // Standing/Air normals: press frame 0, release frame 1
            9 => (JOY_LP, 0),
            10 => (JOY_MP, 0),
            11 => (JOY_HP, 0),
            12 => (JOY_LK, 0),
            13 => (JOY_MK, 0),
            14 => (JOY_HK, 0),
            // Crouching normals: keep DOWN held across both frames, release button on frame 1
            15 => (JOY_DOWN | JOY_LP, JOY_DOWN),
            16 => (JOY_DOWN | JOY_MP, JOY_DOWN),
            17 => (JOY_DOWN | JOY_HP, JOY_DOWN),
            18 => (JOY_DOWN | JOY_LK, JOY_DOWN),
            19 => (JOY_DOWN | JOY_MK, JOY_DOWN),
            20 => (JOY_DOWN | JOY_HK, JOY_DOWN),
            // Throws
            21 => (fwd | JOY_HP, fwd),
            22 => (back | JOY_HP, back),
            _ => (0, 0),
        };
        for i in 0..stride {
            out[i] = (if i == 0 { f0 } else { f1 }) & JOY_LEGAL_COMBAT_MASK;
        }
        out
    }
}

/// Projectile entity (`0x7E1000` P1 / `0x7E1050` P2).
#[derive(Copy, Clone, Debug, Default)]
pub struct ProjectileState {
    pub active: bool,
    pub live: bool, // false while dissipating after hit/clash
    pub owner: u8,
    pub x_fp: i32,
    pub y: i32,
    pub vx_fp: i32,
    pub facing: i8,
    pub dmg: i32,
    pub kind: u8, // 0=Hadouken, 1=SonicBoom, 2=YogaFire, 3=TigerHigh, 4=TigerLow
    pub dissipate_timer: u8,
}

impl ProjectileState {
    #[inline]
    pub fn x(&self) -> i32 {
        self.x_fp >> 8
    }

    #[inline]
    pub fn hitbox(&self) -> Aabb {
        Aabb::from_center(self.x(), self.y, 12, 10)
    }
}

/// Per-fighter Level-15 CPU AI state machine (replicates Banks `$03`/`$04`/`$07`).
#[derive(Copy, Clone, Debug, Default)]
pub struct Level15Ai {
    pub script_timer: u8,
    pub current_intent: u8, // 0=neutral/approach, 1=retreat, 2=stand_block, 3=crouch_block, 4=wait_land_throw
    pub close_delay: u8,
    pub react_cooldown: u8,
    pub last_threat_id: u8,
    pub attack_cooldown: u8,
    pub latency_jitter: u8,
}

/// Complete fighter state (`0x7E0C00` / `0x7E0E00`).
#[derive(Copy, Clone, Debug)]
pub struct FighterState {
    pub char_id: u8,
    pub x_fp: i32, // 8.8 fixed world X
    pub y_fp: i32, // 8.8 fixed world Y (ground = 192 << 8)
    pub vx_fp: i32,
    pub vy_fp: i32,
    pub ay_fp: i32,
    pub facing: i8, // +1 right, -1 left
    pub hp: i32,    // 0..176
    pub stun_meter: i32,
    pub stun_decay_timer: u8,
    pub dizzy_timer: u8,
    pub fsm: FighterFsm,
    pub move_id: MoveId,
    pub move_frame: u8,
    pub move_has_hit: bool,
    pub hitstun_timer: u8,
    pub blockstun_timer: u8,
    pub knockdown_timer: u8,
    pub wakeup_throw_inv: u8,
    pub invuln_timer: u8,
    pub cancel_window: u8,
    pub pushback_rem: i32,
    pub pushback_dir: i8,
    pub wall_contact: u8, // 0=none, 1=left, 2=right
    pub holding_back: bool,
    pub holding_down: bool,
    pub prev_joy: u16,
    pub rounds_won: u8,
    pub motion: MotionParser,
}

impl FighterState {
    pub fn new(char_id: u8, start_x: i32, facing: i8) -> Self {
        Self {
            char_id,
            x_fp: start_x << 8,
            y_fp: GROUND_Y << 8,
            vx_fp: 0,
            vy_fp: 0,
            ay_fp: 0,
            facing,
            hp: MAX_HP,
            stun_meter: 0,
            stun_decay_timer: 0,
            dizzy_timer: 0,
            fsm: FighterFsm::IdleWalk,
            move_id: MoveId::None,
            move_frame: 0,
            move_has_hit: false,
            hitstun_timer: 0,
            blockstun_timer: 0,
            knockdown_timer: 0,
            wakeup_throw_inv: 0,
            invuln_timer: 0,
            cancel_window: 0,
            pushback_rem: 0,
            pushback_dir: 0,
            wall_contact: 0,
            holding_back: false,
            holding_down: false,
            prev_joy: 0,
            rounds_won: 0,
            motion: MotionParser::default(),
        }
    }

    #[inline]
    pub fn spec(&self) -> &'static CharSpec {
        &CHAR_SPECS[self.char_id as usize]
    }

    #[inline]
    pub fn x(&self) -> i32 {
        self.x_fp >> 8
    }

    #[inline]
    pub fn y(&self) -> i32 {
        self.y_fp >> 8
    }

    #[inline]
    pub fn is_airborne(&self) -> bool {
        self.y() < GROUND_Y || self.fsm == FighterFsm::Jump
    }

    #[inline]
    pub fn is_crouching(&self) -> bool {
        self.fsm == FighterFsm::Crouch || self.move_id.is_crouch() || (self.fsm == FighterFsm::Guard && self.holding_down)
    }

    #[inline]
    pub fn is_attacking(&self) -> bool {
        self.fsm == FighterFsm::Normal || self.fsm == FighterFsm::Special
    }

    #[inline]
    pub fn is_invuln(&self) -> bool {
        self.invuln_timer > 0 || self.fsm == FighterFsm::Knockdown
    }

    #[inline]
    pub fn pushbox(&self) -> Aabb {
        let s = self.spec();
        let h = if self.is_crouching() { 42 } else { 66 };
        Aabb { x0: self.x() - s.push_rx, y0: self.y() - h, x1: self.x() + s.push_rx, y1: self.y() }
    }

    #[inline]
    pub fn hurtbox(&self) -> Aabb {
        let s = self.spec();
        let mut h = if self.is_crouching() { s.hurt_crouch_h } else { s.hurt_stand_h };
        let mut rx = s.hurt_rx;
        let mut cx = self.x();
        let mut y1 = self.y();
        // Tatsumaki rises and pulls feet up -> clears Sagat Low Tiger Shot (Y=160) while hit by Hadouken (Y=144)
        if self.move_id == MoveId::TatsuLk || self.move_id == MoveId::TatsuHk {
            y1 -= 16;
            h = 48;
        }
        // Dhalsim extended limb poke exposes hurtbox (authentic counter-poke mechanic!)
        if self.move_id == MoveId::OppDhalsimPoke && self.move_frame >= 6 && self.move_frame <= 20 {
            rx += 34;
            cx += (self.facing as i32) * 32;
        }
        // Slide lowers profile cleanly below standing highs
        if self.move_id == MoveId::OppSlide {
            h = 34;
        }
        Aabb { x0: cx - rx, y0: y1 - h, x1: cx + rx, y1 }
    }

    #[inline]
    pub fn active_hitbox(&self) -> Option<Aabb> {
        if !self.is_attacking() || self.move_id == MoveId::None {
            return None;
        }
        let ms = &MOVE_SPECS[self.move_id as usize];
        if ms.hb_rx == 0 || ms.hb_ry == 0 {
            return None;
        }
        if self.move_frame >= ms.startup && self.move_frame < ms.startup.saturating_add(ms.active) {
            let cx = self.x() + (self.facing as i32) * ms.hb_dx;
            let cy = self.y() - ms.hb_dy;
            Some(Aabb::from_center(cx, cy, ms.hb_rx, ms.hb_ry))
        } else {
            None
        }
    }
}

/// Optional domain randomization for zero-gap sim-to-ROM transfer.
#[derive(Copy, Clone, Debug)]
pub struct DomainRandCfg {
    pub enabled: bool,
    pub ai_latency_jitter_max: u8, // 0..2 frames
    pub start_delay_jitter: u8,    // 0..10 frames
}

impl Default for DomainRandCfg {
    fn default() -> Self {
        Self { enabled: false, ai_latency_jitter_max: 0, start_delay_jitter: 0 }
    }
}

/// Per-frame diagnostic event counters (feeds Behavior Runner 4 tables!).
#[derive(Copy, Clone, Debug, Default)]
pub struct FrameEvents {
    pub p1_dmg_dealt: i32,
    pub p1_dmg_taken: i32,
    pub p1_chip_dealt: i32,
    pub p1_chip_taken: i32,
    pub p1_blocked_hit: bool,
    pub p2_blocked_hit: bool,
    pub p1_special_fired: bool,
    pub p1_anti_air_hit: bool,
    pub p1_throw_landed: bool,
    pub p1_inflicted_dizzy: bool,
    pub p1_suffered_dizzy: bool,
    pub round_ended: bool,
    pub round_winner: i8, // +1 P1, -1 P2, 0 draw
    pub match_ended: bool,
    pub match_winner: i8, // +1 P1, -1 P2
}

/// Complete deterministic SF2:WW match state.
#[derive(Copy, Clone, Debug)]
pub struct SimState {
    pub f: [FighterState; 2],
    pub projs: [ProjectileState; 2],
    pub cam_x: i32,
    pub round_frames: i32, // 0..3040
    pub round_num: u8,     // 0..3 (4-round hard cap)
    pub hitstop: u8,
    pub match_over: bool,
    pub match_winner: i8,  // +1 P1, -1 P2, 0 ongoing
    pub frame_count: u32,
    pub rng: Rng,
    pub ai: Level15Ai,
    pub p1_act_q: ActionToJoypad,
    pub domain_rand: DomainRandCfg,
    pub opponent_id: u8,
}

impl SimState {
    pub fn new(opponent_id: u8, seed: u64, domain_rand: DomainRandCfg) -> Self {
        let mut s = Self {
            f: [
                FighterState::new(CharId::Ryu as u8, START_P1_X, 1),
                FighterState::new(opponent_id.min(11), START_P2_X, -1),
            ],
            projs: [ProjectileState::default(); 2],
            cam_x: 128,
            round_frames: 0,
            round_num: 0,
            hitstop: 0,
            match_over: false,
            match_winner: 0,
            frame_count: 0,
            rng: Rng::new(seed ^ ((opponent_id as u64) << 48)),
            ai: Level15Ai::default(),
            p1_act_q: ActionToJoypad::default(),
            domain_rand,
            opponent_id: opponent_id.min(11),
        };
        if domain_rand.enabled && domain_rand.ai_latency_jitter_max > 0 {
            s.ai.latency_jitter = (s.rng.next_u8() % (domain_rand.ai_latency_jitter_max + 1)) as u8;
        }
        s
    }

    pub fn reset_round(&mut self) {
        let rw0 = self.f[0].rounds_won;
        let rw1 = self.f[1].rounds_won;
        self.f[0] = FighterState::new(CharId::Ryu as u8, START_P1_X, 1);
        self.f[1] = FighterState::new(self.opponent_id, START_P2_X, -1);
        self.f[0].rounds_won = rw0;
        self.f[1].rounds_won = rw1;
        self.projs = [ProjectileState::default(); 2];
        self.cam_x = 128;
        self.round_frames = 0;
        self.hitstop = 0;
        self.ai = Level15Ai::default();
        self.p1_act_q.abort();
        if self.domain_rand.enabled && self.domain_rand.ai_latency_jitter_max > 0 {
            self.ai.latency_jitter = (self.rng.next_u8() % (self.domain_rand.ai_latency_jitter_max + 1)) as u8;
        }
    }

    /// Current displayed BCD-equivalent timer seconds `99..0` (`40 + 100*30 = 3040f`).
    #[inline]
    pub fn timer_seconds(&self) -> i32 {
        if self.round_frames < ROUND_TIMER_INIT_FRAMES {
            99
        } else {
            let ticks = 1 + (self.round_frames - ROUND_TIMER_INIT_FRAMES) / ROUND_TIMER_TICK_FRAMES;
            (99 - ticks).max(0)
        }
    }

    /// Step exactly `n` 60 Hz ticks holding the same raw joypads (for `step_ticks(N) == N * step_single_tick()`).
    pub fn step_ticks(&mut self, n: usize, p1_joy: u16, p2_joy_override: Option<u16>) -> FrameEvents {
        let mut agg = FrameEvents::default();
        for _ in 0..n {
            let ev = self.step_single_tick(p1_joy, p2_joy_override);
            agg.p1_dmg_dealt += ev.p1_dmg_dealt;
            agg.p1_dmg_taken += ev.p1_dmg_taken;
            agg.p1_chip_dealt += ev.p1_chip_dealt;
            agg.p1_chip_taken += ev.p1_chip_taken;
            agg.p1_blocked_hit |= ev.p1_blocked_hit;
            agg.p2_blocked_hit |= ev.p2_blocked_hit;
            agg.p1_special_fired |= ev.p1_special_fired;
            agg.p1_anti_air_hit |= ev.p1_anti_air_hit;
            agg.p1_throw_landed |= ev.p1_throw_landed;
            agg.p1_inflicted_dizzy |= ev.p1_inflicted_dizzy;
            agg.p1_suffered_dizzy |= ev.p1_suffered_dizzy;
            if ev.round_ended {
                agg.round_ended = true;
                agg.round_winner = ev.round_winner;
            }
            if ev.match_ended {
                agg.match_ended = true;
                agg.match_winner = ev.match_winner;
                break;
            }
        }
        agg
    }

    /// Step RL discrete action `0..28` for `stride` frames (default `K=2`).
    pub fn step_action(&mut self, action: u8, stride: usize) -> FrameEvents {
        // Abort queued special immediately on hitstun, dizzy, knockdown, or facing flip!
        if self.p1_act_q.is_busy() {
            let p1 = &self.f[0];
            if p1.fsm == FighterFsm::Hitstun
                || p1.fsm == FighterFsm::Knockdown
                || p1.fsm == FighterFsm::Dizzy
                || p1.facing != self.p1_act_q.locked_facing
            {
                self.p1_act_q.abort();
            }
        }
        let joys = self.p1_act_q.enqueue_or_step(action, self.f[0].facing, stride);
        let mut agg = FrameEvents::default();
        for &joy in joys.iter().take(stride) {
            let ev = self.step_single_tick(joy, None);
            agg.p1_dmg_dealt += ev.p1_dmg_dealt;
            agg.p1_dmg_taken += ev.p1_dmg_taken;
            agg.p1_chip_dealt += ev.p1_chip_dealt;
            agg.p1_chip_taken += ev.p1_chip_taken;
            agg.p1_blocked_hit |= ev.p1_blocked_hit;
            agg.p2_blocked_hit |= ev.p2_blocked_hit;
            agg.p1_special_fired |= ev.p1_special_fired;
            agg.p1_anti_air_hit |= ev.p1_anti_air_hit;
            agg.p1_throw_landed |= ev.p1_throw_landed;
            agg.p1_inflicted_dizzy |= ev.p1_inflicted_dizzy;
            agg.p1_suffered_dizzy |= ev.p1_suffered_dizzy;
            if ev.round_ended {
                agg.round_ended = true;
                agg.round_winner = ev.round_winner;
            }
            if ev.match_ended {
                agg.match_ended = true;
                agg.match_winner = ev.match_winner;
                break;
            }
        }
        agg
    }

    /// Execute one exact 60 Hz simulation frame.
    pub fn step_single_tick(&mut self, p1_joy_raw: u16, p2_joy_override: Option<u16>) -> FrameEvents {
        let mut ev = FrameEvents::default();
        if self.match_over {
            return ev;
        }
        let p1_joy = p1_joy_raw & JOY_LEGAL_COMBAT_MASK;
        self.frame_count = self.frame_count.wrapping_add(1);
        // ROM rule: Timer ticks BEFORE hitstop skip! Hitstop does NOT freeze round timer.
        self.round_frames += 1;

        if self.hitstop > 0 {
            self.hitstop -= 1;
            self.check_round_end(&mut ev);
            return ev;
        }

        // 1. Update timers & decay stun
        for i in 0..2 {
            let fi = &mut self.f[i];
            if fi.stun_decay_timer > 0 {
                fi.stun_decay_timer -= 1;
                if fi.stun_decay_timer == 0 {
                    fi.stun_meter = 0;
                }
            }
            if fi.wakeup_throw_inv > 0 {
                fi.wakeup_throw_inv -= 1;
            }
            if fi.invuln_timer > 0 {
                fi.invuln_timer -= 1;
            }
            if fi.cancel_window > 0 {
                fi.cancel_window -= 1;
            }
        }

        // 2. Process P1 human joypad input (65c816 motion parser + normals/movement/dizzy mash)
        self.process_human_input(0, p1_joy, &mut ev);

        // 3. Process P2 input: either override (for 2P lab parity probes) or ROM-faithful Level-15 CPU AI!
        if let Some(p2_joy) = p2_joy_override {
            self.process_human_input(1, p2_joy & JOY_LEGAL_COMBAT_MASK, &mut ev);
        } else {
            self.step_level15_ai();
        }

        // 4. Advance fighter FSMs, movement physics, projectiles, stage bounds & pushboxes
        for i in 0..2 {
            self.advance_fighter(i);
        }
        self.advance_projectiles();
        self.resolve_stage_camera_and_pushboxes();

        // 5. Resolve projectile-vs-projectile clash & projectile-vs-fighter hits
        self.resolve_projectile_collisions(&mut ev);

        // 6. Resolve melee/throw collisions (symmetric check, P1 then P2)
        self.resolve_melee_collision(0, 1, &mut ev);
        self.resolve_melee_collision(1, 0, &mut ev);

        // 7. Update auto-facing (ROM $00:D5DD: flips when |dx| >= 14 and grounded/idle)
        self.update_auto_facing();

        // 8. Check round & match end (KO, Double-KO, Time-Over at 3,040f, Best-of-3 / 4-round cap)
        self.check_round_end(&mut ev);
        ev
    }

    fn decode_facing_dir_btn(joy: u16, facing: i8) -> (u8, u8) {
        let mut dir = 0u8;
        let left = (joy & JOY_LEFT) != 0;
        let right = (joy & JOY_RIGHT) != 0;
        let up = (joy & JOY_UP) != 0;
        let down = (joy & JOY_DOWN) != 0;
        // SOCD safety: never both left+right or up+down
        if left != right {
            if (facing >= 0 && right) || (facing < 0 && left) {
                dir |= 0x02; // FWD
            } else {
                dir |= 0x01; // BACK
            }
        }
        if up != down {
            if down { dir |= 0x04; } else { dir |= 0x08; }
        }
        let mut btn = 0u8;
        if (joy & JOY_LP) != 0 { btn |= 0x01; }
        if (joy & JOY_MP) != 0 { btn |= 0x02; }
        if (joy & JOY_HP) != 0 { btn |= 0x04; }
        if (joy & JOY_LK) != 0 { btn |= 0x10; }
        if (joy & JOY_MK) != 0 { btn |= 0x20; }
        if (joy & JOY_HK) != 0 { btn |= 0x40; }
        (dir, btn)
    }

    fn process_human_input(&mut self, idx: usize, joy: u16, ev: &mut FrameEvents) {
        let opp = 1 - idx;
        let facing = self.f[idx].facing;
        let (dir, btn) = Self::decode_facing_dir_btn(joy, facing);
        let prev_joy = self.f[idx].prev_joy;
        self.f[idx].prev_joy = joy;
        let (prev_dir, prev_btn) = Self::decode_facing_dir_btn(prev_joy, facing);
        let btn_rising = btn & !prev_btn;

        self.f[idx].holding_back = (dir & 0x01) != 0;
        self.f[idx].holding_down = (dir & 0x04) != 0;

        // Dizzy mash recovery (ROM $00:D3BC: dir from neutral -3, button rising -1)
        if self.f[idx].fsm == FighterFsm::Dizzy {
            if prev_dir == 0 && dir != 0 {
                self.f[idx].dizzy_timer = self.f[idx].dizzy_timer.saturating_sub(3);
            }
            if btn_rising != 0 {
                self.f[idx].dizzy_timer = self.f[idx].dizzy_timer.saturating_sub(1);
            }
            return;
        }

        // Feed 65c816 motion parser every active frame (even during normal attack for 2-in-1 cancels!)
        let special_cmd = self.f[idx].motion.update(dir, btn);

        let fsm = self.f[idx].fsm;
        let can_cancel_special = fsm == FighterFsm::Normal
            && self.f[idx].cancel_window > 0
            && MOVE_SPECS[self.f[idx].move_id as usize].cancelable;

        // Check special move execution (grounded only, 1-projectile gate for Hadouken)
        if let Some(sp) = special_cmd {
            let can_start_sp = !self.f[idx].is_airborne()
                && (fsm == FighterFsm::IdleWalk || fsm == FighterFsm::Crouch || can_cancel_special);
            if can_start_sp {
                let is_hado = matches!(sp, MoveId::HadoukenLp | MoveId::HadoukenMp | MoveId::HadoukenHp);
                if !(is_hado && self.projs[idx].active) {
                    self.start_move(idx, sp);
                    if idx == 0 {
                        ev.p1_special_fired = true;
                    }
                    return;
                }
            }
        }

        // Cannot act during hitstun, guard, knockdown, or locked attack
        if matches!(
            fsm,
            FighterFsm::Hitstun | FighterFsm::Guard | FighterFsm::Knockdown | FighterFsm::Special | FighterFsm::Normal
        ) {
            return;
        }

        // Airborne normal attack
        if fsm == FighterFsm::Jump {
            if self.f[idx].move_id == MoveId::None && btn_rising != 0 {
                let mv = if (btn_rising & 0x01) != 0 { MoveId::JumpLp }
                    else if (btn_rising & 0x02) != 0 { MoveId::JumpMp }
                    else if (btn_rising & 0x04) != 0 { MoveId::JumpHp }
                    else if (btn_rising & 0x10) != 0 { MoveId::JumpLk }
                    else if (btn_rising & 0x20) != 0 { MoveId::JumpMk }
                    else { MoveId::JumpHk };
                self.f[idx].move_id = mv;
                self.f[idx].move_frame = 0;
                self.f[idx].move_has_hit = false;
            }
            return;
        }

        // Grounded Idle/Walk/Crouch: check Throw -> Normal -> Jump -> Walk/Crouch
        if btn_rising != 0 {
            // Check close-range throw: (FWD or BACK) + (MP/HP/MK/HK) within grab range
            let dx_abs = (self.f[opp].x() - self.f[idx].x()).abs();
            let grab_reach = 26 + self.f[opp].spec().throwable_rx; // Ryu 13+13+opp.$6A
            let is_throw_dir = (dir & 0x03) != 0 && (dir & 0x04) == 0;
            let is_throw_btn = (btn_rising & (0x02 | 0x04 | 0x20 | 0x40)) != 0;
            if is_throw_dir
                && is_throw_btn
                && dx_abs <= grab_reach
                && !self.f[opp].is_airborne()
                && !self.f[opp].is_invuln()
                && self.f[opp].wakeup_throw_inv == 0
                && self.f[opp].fsm != FighterFsm::Hitstun
                && self.f[opp].fsm != FighterFsm::Guard
            {
                let mv = if (dir & 0x02) != 0 { MoveId::ThrowFwd } else { MoveId::ThrowBack };
                self.start_move(idx, mv);
                return;
            }

            let crouching = (dir & 0x04) != 0;
            let mv = if crouching {
                if (btn_rising & 0x01) != 0 { MoveId::CrouchLp }
                else if (btn_rising & 0x02) != 0 { MoveId::CrouchMp }
                else if (btn_rising & 0x04) != 0 { MoveId::CrouchHp }
                else if (btn_rising & 0x10) != 0 { MoveId::CrouchLk }
                else if (btn_rising & 0x20) != 0 { MoveId::CrouchMk }
                else { MoveId::CrouchHk }
            } else {
                if (btn_rising & 0x01) != 0 { MoveId::StandLp }
                else if (btn_rising & 0x02) != 0 { MoveId::StandMp }
                else if (btn_rising & 0x04) != 0 { MoveId::StandHp }
                else if (btn_rising & 0x10) != 0 { MoveId::StandLk }
                else if (btn_rising & 0x20) != 0 { MoveId::StandMk }
                else { MoveId::StandHk }
            };
            self.start_move(idx, mv);
            return;
        }

        // Jump startup
        if (dir & 0x08) != 0 {
            let s = self.f[idx].spec();
            self.f[idx].fsm = FighterFsm::Jump;
            self.f[idx].move_id = MoveId::None;
            self.f[idx].move_frame = 0;
            self.f[idx].vy_fp = s.jump_vy_fp;
            self.f[idx].ay_fp = s.jump_g_fp;
            self.f[idx].vx_fp = if (dir & 0x02) != 0 {
                (facing as i32) * s.jump_vx_fp
            } else if (dir & 0x01) != 0 {
                -(facing as i32) * s.jump_vx_fp
            } else {
                0
            };
            return;
        }

        // Crouch vs Walk vs Idle
        if (dir & 0x04) != 0 {
            self.f[idx].fsm = FighterFsm::Crouch;
            self.f[idx].vx_fp = 0;
        } else {
            self.f[idx].fsm = FighterFsm::IdleWalk;
            let s = self.f[idx].spec();
            if (dir & 0x02) != 0 {
                self.f[idx].vx_fp = (facing as i32) * s.walk_fwd_fp;
            } else if (dir & 0x01) != 0 {
                self.f[idx].vx_fp = -(facing as i32) * s.walk_back_fp;
            } else {
                self.f[idx].vx_fp = 0;
            }
        }
    }

    fn start_move(&mut self, idx: usize, mv: MoveId) {
        let ms = &MOVE_SPECS[mv as usize];
        let facing = self.f[idx].facing as i32;
        self.f[idx].move_id = mv;
        self.f[idx].move_frame = 0;
        self.f[idx].move_has_hit = false;
        self.f[idx].fsm = if mv.is_special() { FighterFsm::Special } else { FighterFsm::Normal };
        self.f[idx].invuln_timer = ms.invuln_frames;
        self.f[idx].cancel_window = if ms.cancelable { CANCEL_WINDOW_FRAMES } else { 0 };
        self.f[idx].vx_fp = facing * ms.move_vx_fp;
        self.f[idx].vy_fp = ms.move_vy_fp;
        self.f[idx].ay_fp = ms.move_ay_fp;

        // Special homing physics for M. Bison Head Stomp (`$01:EDFB`) & Vega Flying Barcelona (`$01:F490`)
        if mv == MoveId::OppHeadStomp || mv == MoveId::OppBarcelona {
            let opp = 1 - idx;
            let dx = self.f[opp].x() - self.f[idx].x();
            let air_f = ((2 * ms.move_vy_fp) / ms.move_ay_fp.max(1)).max(24);
            self.f[idx].vx_fp = ((dx << 8) / air_f).clamp(-1600, 1600);
        }
    }

    /// ROM-faithful Level-15 (Difficulty 7) CPU AI engine for P2 (`$01:9C13..$01:B600`, Banks `$03`/`$04`/`$07`).
    fn step_level15_ai(&mut self) {
        let cid = self.f[1].char_id;
        let spec = &CHAR_SPECS[cid as usize];

        // CPU Dizzy mash recovery ($07:EF50 = 75% per frame * cpu_dizzy_mash)
        if self.f[1].fsm == FighterFsm::Dizzy {
            if (self.rng.next_u8() & 3) != 0 {
                self.f[1].dizzy_timer = self.f[1].dizzy_timer.saturating_sub(spec.cpu_dizzy_mash);
            }
            return;
        }

        if self.ai.react_cooldown > 0 { self.ai.react_cooldown -= 1; }
        if self.ai.attack_cooldown > 0 { self.ai.attack_cooldown -= 1; }

        // Cannot act while hitstun/guard/knockdown/attacking (except air jump-in attack!)
        if self.f[1].fsm == FighterFsm::Jump {
            // $07:EE10 = 96.9% jump-in air attack trigger when descending into strike altitude!
            let dx = (self.f[0].x() - self.f[1].x()).abs();
            if self.f[1].move_id == MoveId::None && dx < 68 && self.f[1].vy_fp < 0 && self.f[1].y() >= 122 {
                if (self.rng.next_u8() & 31) != 0 {
                    self.f[1].move_id = MoveId::JumpHk;
                    self.f[1].move_frame = 0;
                    self.f[1].move_has_hit = false;
                }
            }
            return;
        }
        if matches!(
            self.f[1].fsm,
            FighterFsm::Hitstun | FighterFsm::Guard | FighterFsm::Knockdown | FighterFsm::Normal | FighterFsm::Special
        ) {
            return;
        }

        let dx_abs = (self.f[0].x() - self.f[1].x()).abs();
        let p1_proj = self.projs[0];
        let p1_proj_dist = if p1_proj.active && p1_proj.live {
            (self.f[1].x() - p1_proj.x()).abs()
        } else {
            999
        };

        // --- LAYER 1: 100.0% Frame-1 Threat Preemption ($07:EE90 = FFFFFFFF, $01:AB05) ---
        // A. Incoming P1 Projectile Threat (Th00)
        if p1_proj.active && p1_proj.live && p1_proj_dist <= spec.ai_proj_react_range && self.ai.react_cooldown == 0 {
            let roll = self.rng.next_u8() & 15; // 0..15 matching 16-slot ROM reaction table
            self.ai.react_cooldown = 12 + self.ai.latency_jitter;
            if p1_proj_dist < 28 {
                // Too close to jump -> crouch block ($01:A250)
                self.ai_set_block(true, 18);
                return;
            }
            if roll < spec.ai_th00_jump_fb {
                // Forward jump over fireball!
                self.ai_jump(1);
                return;
            } else if roll < spec.ai_th00_jump_fb + spec.ai_th00_slide_or_stomp {
                // Character-specific fireball bypass (Bison Head Stomp/Psycho, Dhalsim Slide, Ken SRK)
                match cid {
                    8 => { self.start_move(1, if (roll & 1) == 0 { MoveId::OppPsychoCrusher } else { MoveId::OppHeadStomp }); return; }
                    7 => { self.start_move(1, MoveId::OppSlide); return; }
                    4 => { self.start_move(1, MoveId::ShoryukenHp); return; }
                    _ => {}
                }
            } else if roll < spec.ai_th00_jump_fb + spec.ai_th00_slide_or_stomp + spec.ai_th00_counter_proj {
                if !self.projs[1].active {
                    match cid {
                        0 | 4 => { self.start_move(1, MoveId::HadoukenHp); return; }
                        3 => { self.start_move(1, MoveId::OppSonicBoom); return; }
                        9 => { self.start_move(1, MoveId::OppTigerHigh); return; }
                        6 => { self.start_move(1, MoveId::OppLariat); return; }
                        8 => { self.start_move(1, MoveId::OppPsychoCrusher); return; }
                        _ => {}
                    }
                }
            }
            // Otherwise block fireball cleanly
            self.ai_set_block(true, 20);
            return;
        }

        // B. P1 Airborne Jump-In Threat (Th06, Frame-1 anti-air / landing throw)
        if self.f[0].is_airborne() && dx_abs < 110 && self.ai.react_cooldown == 0 {
            let roll = self.rng.next_u8() & 15;
            self.ai.react_cooldown = 16 + self.ai.latency_jitter;
            if roll < spec.ai_th06_antiair_spec && dx_abs < 82 {
                // Instant 0-charge / 0-motion anti-air!
                let aa = match cid {
                    0 | 4 => MoveId::ShoryukenHp,
                    3 => MoveId::OppFlashKick,
                    9 => MoveId::OppTigerUpper,
                    8 => MoveId::OppPsychoCrusher,
                    10 => MoveId::StandHp, // Balrog 16/16 fierce anti-air!
                    1 => MoveId::OppHeadbutt,
                    2 => MoveId::OppBlankaBall,
                    6 => MoveId::OppLariat,
                    _ => MoveId::CrouchHp,
                };
                self.start_move(1, aa);
                return;
            } else if roll < spec.ai_th06_antiair_spec + spec.ai_th06_antiair_air && dx_abs < 96 {
                // Vega 16/16 / Chun-Li / Bison air-to-air intercept!
                self.ai_jump(if dx_abs > 50 { 1 } else { 0 });
                return;
            } else if roll < spec.ai_th06_antiair_spec + spec.ai_th06_antiair_air + spec.ai_th06_land_throw {
                // Stand-block jump-in then Frame-1 landing throw
                self.ai.current_intent = 4;
                self.ai_set_block(false, 18);
                return;
            } else {
                self.ai_set_block(false, 20);
                return;
            }
        }

        // C. Frame-1 Grounded P1 Attack Startup / Whiff-Punish Check ($01:AB4D)
        if self.f[0].is_attacking() && dx_abs < 90 {
            let mv0 = self.f[0].move_id;
            let ms0 = &MOVE_SPECS[mv0 as usize];
            let p1_recovering = self.f[0].move_frame >= ms0.startup.saturating_add(ms0.active);
            // If P1 whiffed and is in recovery frames, Level-15 CPU immediately punishes!
            if p1_recovering && self.ai.attack_cooldown == 0 {
                self.ai.attack_cooldown = 6;
                let punish = match cid {
                    6 if dx_abs <= 62 => MoveId::OppSpd,
                    6 => MoveId::OppLariat,
                    5 if dx_abs <= 64 => MoveId::CrouchHk,
                    5 => MoveId::OppElectricity,
                    7 if dx_abs <= 115 => MoveId::OppDhalsimPoke,
                    10 => MoveId::OppDashPunch,
                    11 => MoveId::OppSlide,
                    8 => MoveId::OppScissorKick,
                    9 => MoveId::OppTigerUpper,
                    1 => MoveId::OppHeadbutt,
                    2 => MoveId::OppBlankaBall,
                    3 => MoveId::OppFlashKick,
                    _ => MoveId::CrouchHk,
                };
                self.start_move(1, punish);
                return;
            }
            let threat = mv0 as u8;
            if threat != self.ai.last_threat_id || self.ai.react_cooldown == 0 {
                self.ai.last_threat_id = threat;
                let need_low = ms0.height == AtkHeight::Low;
                // 92% reactively block P1 grounded attack on Frame 1 (Level-15 $07:EE90 = 100%)
                if self.rng.next_u8() < 236 {
                    self.ai_set_block(need_low, 14);
                    return;
                }
            }
        } else {
            self.ai.last_threat_id = 0;
        }

        // --- LAYER 2: 1-Frame Close-Range Proximity Interrupt ($07:EE50 = 96.9%, |dx| < width + 37) ---
        let close_thresh = spec.wall_margin + 44;
        if dx_abs <= close_thresh && self.ai.attack_cooldown == 0 {
            if self.ai.close_delay > 0 {
                self.ai.close_delay -= 1;
            } else {
                self.ai.close_delay = 1 + self.ai.latency_jitter; // Lv15 DP+$0129 = 1f!
                let roll = self.rng.next_u8() & 15;
                self.ai.attack_cooldown = 4 + (self.rng.next_u8() & 5);
                // Instant throw / SPD check if P1 is throwable & grounded
                let grab_reach = if cid == 6 { 64 } else { 30 + self.f[0].spec().throwable_rx };
                if dx_abs <= grab_reach
                    && !self.f[0].is_airborne()
                    && !self.f[0].is_invuln()
                    && self.f[0].wakeup_throw_inv == 0
                    && self.f[0].fsm != FighterFsm::Hitstun
                    && self.f[0].fsm != FighterFsm::Guard
                    && (roll < 5 || (cid == 6 && roll < 11) || self.ai.current_intent == 4)
                {
                    self.ai.current_intent = 0;
                    self.start_move(1, if cid == 6 { MoveId::OppSpd } else { MoveId::ThrowFwd });
                    return;
                }
                // Character-specific close mixup / boss signature scripts (Banks $03/$04)
                let mv = match cid {
                    10 => { // Balrog: Dash Straight/Upper + fierce/sweep
                        if roll < 9 { MoveId::OppDashPunch } else if roll < 13 { MoveId::StandHp } else { MoveId::CrouchHk }
                    }
                    11 => { // Vega: Slide + Claw fierce + Flying Barcelona
                        if roll < 6 { MoveId::OppSlide } else if roll < 12 { MoveId::StandHp } else { MoveId::OppBarcelona }
                    }
                    9 => { // Sagat: Tiger Uppercut + Tiger Knee + Low sweep
                        if roll < 6 { MoveId::OppTigerUpper } else if roll < 11 { MoveId::OppTigerKnee } else { MoveId::CrouchHk }
                    }
                    8 => { // M. Bison: Scissor Kick + Psycho Crusher + Head Stomp + Sweep
                        if roll < 6 { MoveId::OppScissorKick }
                        else if roll < 10 { MoveId::OppPsychoCrusher }
                        else if roll < 13 { MoveId::OppHeadStomp }
                        else { MoveId::CrouchHk }
                    }
                    1 => if roll < 7 { MoveId::OppHeadbutt } else if roll < 12 { MoveId::OppElectricity } else { MoveId::CrouchHk },
                    2 => if roll < 7 { MoveId::OppBlankaBall } else if roll < 12 { MoveId::OppElectricity } else { MoveId::CrouchHk },
                    3 => if roll < 6 { MoveId::OppFlashKick } else if roll < 11 { MoveId::CrouchMk } else { MoveId::CrouchHk },
                    5 => if roll < 6 { MoveId::OppElectricity } else if roll < 11 { MoveId::CrouchHk } else { MoveId::StandHk },
                    6 => if roll < 8 { MoveId::OppLariat } else if roll < 12 { MoveId::StandHp } else { MoveId::CrouchHk },
                    7 => if roll < 7 { MoveId::OppSlide } else if roll < 12 { MoveId::OppDhalsimPoke } else { MoveId::CrouchHk },
                    _ => if roll < 5 { MoveId::ShoryukenHp } else if roll < 10 { MoveId::CrouchMk } else { MoveId::CrouchHk },
                };
                self.start_move(1, mv);
                return;
            }
        }

        // --- LAYER 3: Mid/Far Main Script (Neutral Pacing, Boss Specials & Zoning) ---
        if self.ai.script_timer > 0 {
            self.ai.script_timer -= 1;
        } else {
            let roll = self.rng.next_u8() & 15;
            self.ai.script_timer = 5 + (self.rng.next_u8() & 9);
            // Mid/far signature specials
            if self.ai.attack_cooldown == 0 && dx_abs >= 60 {
                let try_special = match cid {
                    9 if !self.projs[1].active && roll < 8 => Some(if (roll & 1) == 0 { MoveId::OppTigerHigh } else { MoveId::OppTigerLow }),
                    9 if roll < 12 => Some(MoveId::OppTigerKnee),
                    8 if roll < 6 => Some(MoveId::OppPsychoCrusher),
                    8 if roll < 11 => Some(MoveId::OppScissorKick),
                    8 if roll < 14 => Some(MoveId::OppHeadStomp),
                    11 if roll < 6 => Some(MoveId::OppBarcelona),
                    11 if roll < 12 && dx_abs < 125 => Some(MoveId::OppSlide),
                    10 if roll < 11 && dx_abs < 145 => Some(MoveId::OppDashPunch),
                    3 if !self.projs[1].active && roll < 8 => Some(MoveId::OppSonicBoom),
                    0 | 4 if !self.projs[1].active && roll < 7 => Some(MoveId::HadoukenHp),
                    7 if !self.projs[1].active && dx_abs >= 120 && roll < 7 => Some(MoveId::HadoukenLp),
                    7 if dx_abs < 122 && roll < 12 => Some(MoveId::OppDhalsimPoke),
                    7 if dx_abs < 105 && roll < 15 => Some(MoveId::OppSlide),
                    5 if dx_abs < 68 && roll < 9 => Some(MoveId::CrouchHk),
                    5 if dx_abs < 110 && roll < 13 => Some(MoveId::OppSlide),
                    2 if roll < 8 && dx_abs < 145 => Some(MoveId::OppBlankaBall),
                    1 if roll < 8 && dx_abs < 135 => Some(MoveId::OppHeadbutt),
                    _ => None,
                };
                if let Some(sp) = try_special {
                    self.ai.attack_cooldown = 10 + (self.rng.next_u8() & 9);
                    self.start_move(1, sp);
                    return;
                }
            }
            // Walk aggressively into range (avoid mindless jumping into random anti-airs!)
            self.ai.current_intent = if dx_abs > 55 {
                if roll < 13 { 0 } else { 1 }
            } else {
                if roll < 8 { 0 } else if roll < 12 { 3 } else { 1 }
            };
        }

        // Execute current neutral intent
        match self.ai.current_intent {
            2 => {
                self.f[1].fsm = FighterFsm::IdleWalk;
                self.f[1].holding_back = true;
                self.f[1].holding_down = false;
                self.f[1].vx_fp = 0;
            }
            3 => {
                self.f[1].fsm = FighterFsm::Crouch;
                self.f[1].holding_back = true;
                self.f[1].holding_down = true;
                self.f[1].vx_fp = 0;
            }
            1 => {
                self.f[1].fsm = FighterFsm::IdleWalk;
                self.f[1].holding_back = true;
                self.f[1].holding_down = false;
                self.f[1].vx_fp = -(self.f[1].facing as i32) * spec.walk_back_fp;
            }
            _ => {
                self.f[1].fsm = FighterFsm::IdleWalk;
                self.f[1].holding_back = false;
                self.f[1].holding_down = false;
                self.f[1].vx_fp = (self.f[1].facing as i32) * spec.walk_fwd_fp;
            }
        }
    }

    #[inline]
    fn ai_set_block(&mut self, crouch: bool, frames: u8) {
        self.ai.current_intent = if crouch { 3 } else { 2 };
        self.ai.script_timer = frames;
        self.f[1].holding_back = true;
        self.f[1].holding_down = crouch;
        self.f[1].vx_fp = 0;
        self.f[1].fsm = if crouch { FighterFsm::Crouch } else { FighterFsm::IdleWalk };
    }

    #[inline]
    fn ai_jump(&mut self, dir_sign: i32) {
        let s = self.f[1].spec();
        let facing = self.f[1].facing as i32;
        self.f[1].fsm = FighterFsm::Jump;
        self.f[1].move_id = MoveId::None;
        self.f[1].move_frame = 0;
        self.f[1].vy_fp = s.jump_vy_fp;
        self.f[1].ay_fp = s.jump_g_fp;
        self.f[1].vx_fp = dir_sign * facing * s.jump_vx_fp;
    }

    fn advance_fighter(&mut self, idx: usize) {
        let f = &mut self.f[idx];

        // Apply residual horizontal pushback (smooth per-frame decay matching $07:9105)
        if f.pushback_rem > 0 {
            let step = (f.pushback_rem + 3) / 4;
            let step = step.min(f.pushback_rem);
            f.x_fp += (f.pushback_dir as i32) * (step << 8);
            f.pushback_rem -= step;
        }

        match f.fsm {
            FighterFsm::IdleWalk | FighterFsm::Crouch => {
                f.x_fp += f.vx_fp;
            }
            FighterFsm::Jump => {
                f.x_fp += f.vx_fp;
                f.y_fp -= f.vy_fp;
                f.vy_fp -= f.ay_fp;
                if f.move_id != MoveId::None {
                    f.move_frame = f.move_frame.saturating_add(1);
                }
                if f.y_fp >= (GROUND_Y << 8) {
                    f.y_fp = GROUND_Y << 8;
                    f.vx_fp = 0;
                    f.vy_fp = 0;
                    f.ay_fp = 0;
                    f.move_id = MoveId::None;
                    f.move_frame = 0;
                    f.fsm = FighterFsm::IdleWalk;
                }
            }
            FighterFsm::Guard => {
                if f.blockstun_timer > 0 {
                    f.blockstun_timer -= 1;
                } else {
                    f.fsm = if f.holding_down { FighterFsm::Crouch } else { FighterFsm::IdleWalk };
                }
            }
            FighterFsm::Hitstun => {
                if f.y_fp < (GROUND_Y << 8) || f.vy_fp > 0 {
                    f.x_fp += f.vx_fp;
                    f.y_fp -= f.vy_fp;
                    f.vy_fp -= 84;
                    if f.y_fp >= (GROUND_Y << 8) {
                        f.y_fp = GROUND_Y << 8;
                        f.vx_fp = 0;
                        f.vy_fp = 0;
                        f.fsm = FighterFsm::Knockdown;
                        f.knockdown_timer = 26;
                        return;
                    }
                }
                if f.hitstun_timer > 0 {
                    f.hitstun_timer -= 1;
                } else if f.y_fp >= (GROUND_Y << 8) {
                    f.fsm = FighterFsm::IdleWalk;
                }
            }
            FighterFsm::Knockdown => {
                if f.y_fp < (GROUND_Y << 8) || f.vy_fp > 0 {
                    f.x_fp += f.vx_fp;
                    f.y_fp -= f.vy_fp;
                    f.vy_fp -= 84;
                    if f.y_fp >= (GROUND_Y << 8) {
                        f.y_fp = GROUND_Y << 8;
                        f.vx_fp = 0;
                        f.vy_fp = 0;
                    }
                } else if f.knockdown_timer > 0 {
                    f.knockdown_timer -= 1;
                } else {
                    // Wakeup: if dizzy pending (dizzy_timer > 0), enter Dizzy; else Idle with wakeup throw invuln!
                    if f.dizzy_timer > 0 {
                        f.fsm = FighterFsm::Dizzy;
                    } else {
                        f.fsm = FighterFsm::IdleWalk;
                        f.wakeup_throw_inv = 12; // ROM $07:913D 1..29f wakeup throw invuln
                    }
                }
            }
            FighterFsm::Dizzy => {
                if f.dizzy_timer > 0 {
                    f.dizzy_timer -= 1;
                } else {
                    f.fsm = FighterFsm::IdleWalk;
                }
            }
            FighterFsm::Normal | FighterFsm::Special => {
                let mv = f.move_id;
                let ms = &MOVE_SPECS[mv as usize];
                f.move_frame = f.move_frame.saturating_add(1);

                // Multi-hit reset (Tatsumaki / Electricity / Psycho Crusher / Scissor Kick)
                if ms.multi_hit_period > 0
                    && f.move_frame >= ms.startup
                    && ((f.move_frame - ms.startup) % ms.multi_hit_period) == 0
                {
                    f.move_has_hit = false;
                }

                // Special movement physics (Shoryuken, Tatsumaki, Dash, Ball, Crusher, etc.)
                if mv.is_special() {
                    // Spawn projectile at exact startup frame!
                    if f.move_frame == ms.startup
                        && matches!(
                            mv,
                            MoveId::HadoukenLp
                                | MoveId::HadoukenMp
                                | MoveId::HadoukenHp
                                | MoveId::OppSonicBoom
                                | MoveId::OppTigerHigh
                                | MoveId::OppTigerLow
                        )
                    {
                        let p_kind = match mv {
                            MoveId::OppSonicBoom => 1,
                            MoveId::OppTigerHigh => 3,
                            MoveId::OppTigerLow => 4,
                            _ => 0,
                        };
                        let spawn_x = f.x() + (f.facing as i32) * ms.hb_dx;
                        let spawn_y = f.y() - ms.hb_dy;
                        let facing = f.facing;
                        let vx = (facing as i32) * ms.move_vx_fp;
                        let dmg = ms.dmg;
                        self.projs[idx] = ProjectileState {
                            active: true,
                            live: true,
                            owner: idx as u8,
                            x_fp: spawn_x << 8,
                            y: spawn_y,
                            vx_fp: vx,
                            facing,
                            dmg,
                            kind: p_kind,
                            dissipate_timer: 0,
                        };
                        return;
                    }

                    // Move-specific active trajectory
                    let in_active = f.move_frame >= ms.startup && f.move_frame < ms.startup + ms.active;
                    if matches!(mv, MoveId::TatsuLk | MoveId::TatsuHk) {
                        if f.move_frame <= ms.startup {
                            f.y_fp -= f.vy_fp;
                            f.vy_fp -= f.ay_fp;
                        } else if in_active {
                            f.x_fp += f.vx_fp; // Constant-altitude spin ($02:8B24)!
                        } else if f.y_fp < (GROUND_Y << 8) {
                            f.y_fp += 512;
                            if f.y_fp > (GROUND_Y << 8) { f.y_fp = GROUND_Y << 8; }
                        }
                    } else if ms.move_vy_fp > 0 {
                        if f.move_frame >= 4 {
                            f.x_fp += f.vx_fp;
                            f.y_fp -= f.vy_fp;
                            f.vy_fp -= f.ay_fp;
                            // Horizontal friction on Shoryuken ($01:C067 ax = -0.289)
                            if matches!(mv, MoveId::ShoryukenLp | MoveId::ShoryukenHp) {
                                if f.vx_fp > 0 { f.vx_fp = (f.vx_fp - 74).max(0); }
                                else if f.vx_fp < 0 { f.vx_fp = (f.vx_fp + 74).min(0); }
                            }
                            if f.y_fp >= (GROUND_Y << 8) {
                                f.y_fp = GROUND_Y << 8;
                                f.vy_fp = 0;
                                f.vx_fp = 0;
                            }
                        }
                    } else if in_active && ms.move_vx_fp != 0 {
                        f.x_fp += f.vx_fp;
                    }
                }

                if f.move_frame >= ms.total_frames() {
                    f.y_fp = GROUND_Y << 8;
                    f.vx_fp = 0;
                    f.vy_fp = 0;
                    f.ay_fp = 0;
                    f.move_id = MoveId::None;
                    f.move_frame = 0;
                    f.move_has_hit = false;
                    f.fsm = FighterFsm::IdleWalk;
                }
            }
        }
    }

    fn advance_projectiles(&mut self) {
        for p in &mut self.projs {
            if !p.active {
                continue;
            }
            if !p.live {
                if p.dissipate_timer > 0 {
                    p.dissipate_timer -= 1;
                } else {
                    p.active = false;
                }
                continue;
            }
            p.x_fp += p.vx_fp;
            // Despawn off-viewport ($02:899E: (x + 16 - cam_x) >= 288 or < -16)
            let rel = p.x() - self.cam_x;
            if rel < -20 || rel > 276 {
                p.active = false;
                p.live = false;
            }
        }
    }

    fn resolve_stage_camera_and_pushboxes(&mut self) {
        // 1. Clamp fighters to camera+wall bounds first, update camera toward midpoint ($19E7 in [32, 224])
        let mid_x = (self.f[0].x() + self.f[1].x()) / 2;
        let target_cam = (mid_x - 128).clamp(CAM_MIN_X, CAM_MAX_X);
        let delta_cam = (target_cam - self.cam_x).clamp(-5, 5);
        self.cam_x = (self.cam_x + delta_cam).clamp(CAM_MIN_X, CAM_MAX_X);

        for i in 0..2 {
            let margin = self.f[i].spec().wall_margin;
            let min_x = self.cam_x + margin;
            let max_x = self.cam_x + SCREEN_W - margin;
            let cur_x = self.f[i].x();
            if cur_x <= min_x {
                self.f[i].x_fp = min_x << 8;
                self.f[i].wall_contact = 1;
            } else if cur_x >= max_x {
                self.f[i].x_fp = max_x << 8;
                self.f[i].wall_contact = 2;
            } else {
                self.f[i].wall_contact = 0;
            }
        }

        // 2. Pushbox separation ($00:E60C)
        let pb0 = self.f[0].pushbox();
        let pb1 = self.f[1].pushbox();
        if pb0.overlaps(&pb1) {
            let overlap = (pb0.x1.min(pb1.x1) - pb0.x0.max(pb1.x0)).min(12);
            if overlap > 0 {
                let p0_left = self.f[0].x() < self.f[1].x()
                    || (self.f[0].x() == self.f[1].x() && self.f[0].facing >= 0);
                let half = (overlap + 1) / 2;
                let dir0 = if p0_left { -1 } else { 1 };
                if self.f[0].wall_contact != 0 && self.f[1].wall_contact == 0 {
                    self.f[1].x_fp -= dir0 * (overlap << 8);
                } else if self.f[1].wall_contact != 0 && self.f[0].wall_contact == 0 {
                    self.f[0].x_fp += dir0 * (overlap << 8);
                } else {
                    self.f[0].x_fp += dir0 * (half << 8);
                    self.f[1].x_fp -= dir0 * (half << 8);
                }
                // Re-clamp after push
                for i in 0..2 {
                    let margin = self.f[i].spec().wall_margin;
                    let min_x = (self.cam_x + margin) << 8;
                    let max_x = (self.cam_x + SCREEN_W - margin) << 8;
                    self.f[i].x_fp = self.f[i].x_fp.clamp(min_x, max_x);
                }
            }
        }
    }

    fn resolve_projectile_collisions(&mut self, ev: &mut FrameEvents) {
        // Mutual projectile clash ($00:E289 -> +0x2B = 0xFF)
        if self.projs[0].active && self.projs[0].live && self.projs[1].active && self.projs[1].live {
            if self.projs[0].hitbox().overlaps(&self.projs[1].hitbox()) {
                for p in &mut self.projs {
                    p.live = false;
                    p.dissipate_timer = 10;
                }
                return;
            }
        }

        // Projectile vs opponent fighter
        for atk_idx in 0..2 {
            let def_idx = 1 - atk_idx;
            if !self.projs[atk_idx].active || !self.projs[atk_idx].live {
                continue;
            }
            if self.f[def_idx].is_invuln() {
                continue;
            }
            // Check upper-body projectile invuln (Zangief Lariat, Psycho Crusher, Barcelona)
            if self.f[def_idx].is_attacking() && MOVE_SPECS[self.f[def_idx].move_id as usize].proj_invuln {
                continue;
            }
            let phb = self.projs[atk_idx].hitbox();
            let dhb = self.f[def_idx].hurtbox();
            if phb.overlaps(&dhb) {
                let dmg = self.projs[atk_idx].dmg;
                self.projs[atk_idx].live = false;
                self.projs[atk_idx].dissipate_timer = 10;
                self.apply_hit(atk_idx, def_idx, dmg, AtkHeight::Special, HitStrength::Special, false, true, ev);
            }
        }
    }

    fn resolve_melee_collision(&mut self, atk_idx: usize, def_idx: usize, ev: &mut FrameEvents) {
        if self.f[atk_idx].move_has_hit {
            return;
        }
        let Some(ahb) = self.f[atk_idx].active_hitbox() else {
            return;
        };
        let mv = self.f[atk_idx].move_id;
        let ms = &MOVE_SPECS[mv as usize];

        if self.f[def_idx].is_invuln() {
            return;
        }
        // Throws cannot hit airborne or wakeup-throw-invuln defenders
        if ms.height == AtkHeight::Unblockable
            && (self.f[def_idx].is_airborne() || self.f[def_idx].wakeup_throw_inv > 0)
        {
            return;
        }
        let dhb = self.f[def_idx].hurtbox();
        if !ahb.overlaps(&dhb) {
            return;
        }
        self.f[atk_idx].move_has_hit = true;
        if atk_idx == 0 && ms.height == AtkHeight::Unblockable {
            ev.p1_throw_landed = true;
        }
        if atk_idx == 0 && self.f[def_idx].is_airborne() {
            ev.p1_anti_air_hit = true;
        }
        // Back throw side-switches defender behind attacker!
        if mv == MoveId::ThrowBack {
            let new_x = self.f[atk_idx].x() - (self.f[atk_idx].facing as i32) * 75;
            let margin = self.f[def_idx].spec().wall_margin;
            self.f[def_idx].x_fp = new_x.clamp(self.cam_x + margin, self.cam_x + SCREEN_W - margin) << 8;
        } else if mv == MoveId::ThrowFwd {
            let new_x = self.f[atk_idx].x() + (self.f[atk_idx].facing as i32) * 85;
            let margin = self.f[def_idx].spec().wall_margin;
            self.f[def_idx].x_fp = new_x.clamp(self.cam_x + margin, self.cam_x + SCREEN_W - margin) << 8;
        }
        self.apply_hit(atk_idx, def_idx, ms.dmg, ms.height, ms.strength, ms.knockdown, false, ev);
    }

    fn apply_hit(
        &mut self,
        atk_idx: usize,
        def_idx: usize,
        base_dmg: i32,
        height: AtkHeight,
        strength: HitStrength,
        knockdown: bool,
        is_proj: bool,
        ev: &mut FrameEvents,
    ) {
        let def_air = self.f[def_idx].is_airborne();
        let def_can_block = !def_air
            && matches!(self.f[def_idx].fsm, FighterFsm::IdleWalk | FighterFsm::Crouch | FighterFsm::Guard)
            && self.f[def_idx].holding_back;
        let blocked = def_can_block
            && match height {
                AtkHeight::Unblockable => false,
                AtkHeight::Low => self.f[def_idx].holding_down,
                AtkHeight::Overhead => !self.f[def_idx].holding_down,
                AtkHeight::High | AtkHeight::Special => true,
            };

        let s_idx = strength as usize;
        let push_px = PUSHBACK_PX[s_idx];
        let stun_f = HITSTUN_FRAMES[s_idx];
        let push_dir = if self.f[def_idx].x() >= self.f[atk_idx].x() { 1 } else { -1 };

        // ROM Corner Pushback Transfer ($00:CD95): if defender is walled & non-projectile, push attacker back!
        if !is_proj && self.f[def_idx].wall_contact != 0 {
            self.f[atk_idx].pushback_rem = push_px;
            self.f[atk_idx].pushback_dir = -push_dir;
        } else {
            self.f[def_idx].pushback_rem = push_px;
            self.f[def_idx].pushback_dir = push_dir;
        }

        // Hitstop (ROM: 14f strike, 12f throw)
        self.hitstop = if height == AtkHeight::Unblockable { HITSTOP_THROW } else { HITSTOP_STRIKE };

        // Blanka Ball rebounds back on block (authentic punish window!)
        if blocked && self.f[atk_idx].move_id == MoveId::OppBlankaBall {
            self.f[atk_idx].vx_fp = -(self.f[atk_idx].facing as i32) * 650;
        }

        if blocked {
            self.f[def_idx].fsm = FighterFsm::Guard;
            self.f[def_idx].blockstun_timer = stun_f;
            if def_idx == 0 { ev.p1_blocked_hit = true; } else { ev.p2_blocked_hit = true; }
            if height == AtkHeight::Special {
                let chip = chip_damage(apply_guts_damage(base_dmg, self.f[def_idx].hp));
                let applied = chip.min(self.f[def_idx].hp);
                self.f[def_idx].hp -= applied;
                if atk_idx == 0 { ev.p1_chip_dealt += applied; ev.p1_dmg_dealt += applied; }
                else { ev.p1_chip_taken += applied; ev.p1_dmg_taken += applied; }
            }
            return;
        }

        // Unblocked hit: apply ROM Guts damage (+ Level-15 CPU $0E5D=0x0F damage bonus ~+15%)
        let scaled_base = if atk_idx == 1 { (base_dmg * 115) / 100 } else { base_dmg };
        let dmg = apply_guts_damage(scaled_base, self.f[def_idx].hp);
        let applied = dmg.min(self.f[def_idx].hp);
        self.f[def_idx].hp -= applied;
        if atk_idx == 0 { ev.p1_dmg_dealt += applied; } else { ev.p1_dmg_taken += applied; }

        // Abort defender move
        self.f[def_idx].move_id = MoveId::None;
        self.f[def_idx].move_frame = 0;

        // Accumulate Stun / Dizzy (ROM $01:945F: threshold 30, ±3 RNG)
        let rng_jitter = ((self.rng.next_u8() % 7) as i32) - 3;
        let add_stun = (STUN_ADD[s_idx] + rng_jitter).max(1);
        self.f[def_idx].stun_meter += add_stun;
        self.f[def_idx].stun_decay_timer = STUN_DECAY_FRAMES[s_idx];

        let mut triggered_dizzy = false;
        if self.f[def_idx].stun_meter >= STUN_THRESHOLD && self.f[def_idx].hp > 0 {
            self.f[def_idx].stun_meter = 0;
            self.f[def_idx].stun_decay_timer = 0;
            self.f[def_idx].dizzy_timer = 75 + (self.rng.next_u8() % 110); // 75..184f
            triggered_dizzy = true;
            if atk_idx == 0 { ev.p1_inflicted_dizzy = true; } else { ev.p1_suffered_dizzy = true; }
        }

        if knockdown || def_air || triggered_dizzy || self.f[def_idx].hp <= 0 {
            self.f[def_idx].fsm = FighterFsm::Knockdown;
            self.f[def_idx].knockdown_timer = 26;
            self.f[def_idx].vy_fp = 1100;
            self.f[def_idx].vx_fp = (push_dir as i32) * 520;
        } else {
            self.f[def_idx].fsm = FighterFsm::Hitstun;
            self.f[def_idx].hitstun_timer = stun_f;
        }
    }

    fn update_auto_facing(&mut self) {
        let dx = self.f[1].x() - self.f[0].x();
        if dx.abs() >= 14 {
            let f0_want = if dx > 0 { 1 } else { -1 };
            let f1_want = -f0_want;
            if matches!(self.f[0].fsm, FighterFsm::IdleWalk | FighterFsm::Crouch) {
                self.f[0].facing = f0_want;
            }
            if matches!(self.f[1].fsm, FighterFsm::IdleWalk | FighterFsm::Crouch) {
                self.f[1].facing = f1_want;
            }
        }
    }

    fn check_round_end(&mut self, ev: &mut FrameEvents) {
        let p1_ko = self.f[0].hp <= 0;
        let p2_ko = self.f[1].hp <= 0;
        let time_over = self.round_frames >= ROUND_MAX_FRAMES;

        if !p1_ko && !p2_ko && !time_over {
            return;
        }
        ev.round_ended = true;
        self.round_num = self.round_num.saturating_add(1);

        let rw = if p1_ko && p2_ko {
            0 // Double-KO
        } else if p2_ko {
            1
        } else if p1_ko {
            -1
        } else {
            // Time-Over: higher remaining HP wins
            if self.f[0].hp > self.f[1].hp { 1 }
            else if self.f[1].hp > self.f[0].hp { -1 }
            else { 0 }
        };
        ev.round_winner = rw;

        if rw > 0 {
            self.f[0].rounds_won += 1;
        } else if rw < 0 {
            self.f[1].rounds_won += 1;
        }

        // Exact ROM Best-of-3 + 4-Round Cap (`bank_00.asm:6896-7012`)
        if self.f[0].rounds_won >= 2 {
            self.match_over = true;
            self.match_winner = 1;
            ev.match_ended = true;
            ev.match_winner = 1;
        } else if self.f[1].rounds_won >= 2 {
            self.match_over = true;
            self.match_winner = -1;
            ev.match_ended = true;
            ev.match_winner = -1;
        } else if self.round_num >= 4 {
            // Round 4 draw in 1P Arcade -> human loses!
            self.match_over = true;
            self.match_winner = -1;
            ev.match_ended = true;
            ev.match_winner = -1;
        } else {
            if self.round_num == 3 {
                // ROM forces 1-1 sudden death before Round 4!
                self.f[0].rounds_won = 1;
                self.f[1].rounds_won = 1;
            }
            self.reset_round();
        }
    }

    /// Runtime invariant check (Section 7 mandatory simulator integrity).
    pub fn verify_invariants(&self) -> Result<(), &'static str> {
        if self.cam_x < CAM_MIN_X || self.cam_x > CAM_MAX_X {
            return Err("cam_x out of [32, 224]");
        }
        if self.round_frames < 0 || self.round_frames > ROUND_MAX_FRAMES + 1 {
            return Err("round_frames out of bounds");
        }
        for i in 0..2 {
            let fi = &self.f[i];
            if fi.hp < 0 || fi.hp > MAX_HP {
                return Err("fighter HP out of [0, 176]");
            }
            if fi.y() > GROUND_Y || fi.y() < -64 {
                return Err("fighter Y out of valid range");
            }
            let margin = fi.spec().wall_margin;
            if fi.x() < CAM_MIN_X + margin - 2 || fi.x() > CAM_MAX_X + SCREEN_W - margin + 2 {
                return Err("fighter X out of stage bounds");
            }
            if fi.facing != 1 && fi.facing != -1 {
                return Err("invalid facing");
            }
        }
        Ok(())
    }

    /// Deterministic 64-bit state fingerprint for cross-arch / parallel determinism tests.
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01B3);
        };
        mix(&mut h, self.cam_x as u64);
        mix(&mut h, self.round_frames as u64);
        mix(&mut h, self.hitstop as u64);
        mix(&mut h, self.rng.state);
        for fi in &self.f {
            mix(&mut h, fi.x_fp as u64);
            mix(&mut h, fi.y_fp as u64);
            mix(&mut h, fi.hp as u64);
            mix(&mut h, fi.stun_meter as u64);
            mix(&mut h, fi.fsm as u64);
            mix(&mut h, fi.move_id as u64);
            mix(&mut h, fi.move_frame as u64);
            mix(&mut h, fi.rounds_won as u64);
        }
        for p in &self.projs {
            mix(&mut h, p.active as u64);
            mix(&mut h, p.x_fp as u64);
            mix(&mut h, p.y as u64);
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_step_ticks_equals_single_ticks() {
        let mut a = SimState::new(CharId::Blanka as u8, 12345, DomainRandCfg::default());
        let mut b = SimState::new(CharId::Blanka as u8, 12345, DomainRandCfg::default());
        a.step_ticks(120, JOY_RIGHT, None);
        for _ in 0..120 {
            b.step_single_tick(JOY_RIGHT, None);
        }
        assert_eq!(a.state_hash(), b.state_hash());
        assert!(a.verify_invariants().is_ok());
    }

    #[test]
    fn test_hadouken_shoryuken_tatsu_reachable_via_legal_actions() {
        // Hadouken HP (action 25)
        let mut s = SimState::new(CharId::Ken as u8, 7, DomainRandCfg::default());
        let mut fired_hado = false;
        let mut saw_proj = false;
        for _ in 0..12 {
            let ev = s.step_action(25, 2);
            fired_hado |= ev.p1_special_fired;
            saw_proj |= s.projs[0].active;
            if saw_proj { break; }
        }
        assert!(fired_hado, "Hadouken did not fire via legal 6f action");
        assert!(saw_proj, "Hadouken projectile did not spawn");

        // Shoryuken HP (action 27)
        let mut s2 = SimState::new(CharId::Ken as u8, 7, DomainRandCfg::default());
        let mut fired_srk = false;
        for _ in 0..4 {
            let ev = s2.step_action(27, 2);
            fired_srk |= ev.p1_special_fired;
        }
        assert!(fired_srk && s2.f[0].move_id == MoveId::ShoryukenHp);

        // Tatsumaki LK (action 28)
        let mut s3 = SimState::new(CharId::Ken as u8, 7, DomainRandCfg::default());
        let mut fired_tatsu = false;
        for _ in 0..4 {
            let ev = s3.step_action(28, 2);
            fired_tatsu |= ev.p1_special_fired;
        }
        assert!(fired_tatsu && s3.f[0].move_id == MoveId::TatsuLk);
    }

    #[test]
    fn test_all_12_opponents_fuzz_invariants() {
        for cid in 0..12u8 {
            let mut s = SimState::new(cid, 100 + cid as u64, DomainRandCfg::default());
            let mut rng = Rng::new(999 + cid as u64);
            for _ in 0..400 {
                let act = (rng.next_u8() % (NUM_ACTIONS as u8)) as u8;
                s.step_action(act, 2);
                assert!(s.verify_invariants().is_ok(), "invariant failed vs cid={cid}");
                if s.match_over { break; }
            }
        }
    }
}
