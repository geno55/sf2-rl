//! `sf2-defs`: Baked Data-Oriented Design tables extracted from
//! `Street Fighter II (USA).sfc` (LoROM 65c816 ROM Bank `$07` / `$03` / `$04` / `$08` / `$09`
//! and verified against `snes9x_libretro.dll`).
//!
//! All tables are `const` POD arrays indexed by dense `u8`/`usize` IDs — zero heap allocation,
//! zero runtime `HashMap` lookups.

#![allow(dead_code)]

pub const MAX_HP: i32 = 176; // 0xB0
pub const GROUND_Y: i32 = 192; // 0x00C0
pub const START_P1_X: i32 = 208;
pub const START_P2_X: i32 = 304;
pub const CAM_MIN_X: i32 = 32;
pub const CAM_MAX_X: i32 = 224;
pub const SCREEN_W: i32 = 256;
pub const ROUND_TIMER_INIT_FRAMES: i32 = 40; // $1AC7 = 0x28 on round start
pub const ROUND_TIMER_TICK_FRAMES: i32 = 30; // $1AC7 = 0x1E reload per BCD second
pub const ROUND_MAX_FRAMES: i32 = 3040; // 40 + 100 * 30 = 3040 frames (50.67s @ 60Hz)
pub const HITSTOP_STRIKE: u8 = 14; // 0x0E
pub const HITSTOP_THROW: u8 = 12; // 0x0C
pub const STUN_THRESHOLD: i32 = 30; // 0x1E triggers dizzy knockdown
pub const GUARD_PROXIMITY_PX: i32 = 129; // $0081
pub const CANCEL_WINDOW_FRAMES: u8 = 6; // +0x154
pub const MOTION_MIN_WINDOW_FRAMES: u8 = 8; // $07:9843 min guaranteed step window
pub const NUM_CHARS: usize = 12;
pub const NUM_ACTIONS: usize = 29;
pub const OBS_DIM: usize = 80;

/// Canonical SF2:WW USA ROM character IDs (`0x7E0CD1` / `0x7E0ED1`, `$07:8450`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CharId {
    Ryu = 0,
    EHonda = 1,
    Blanka = 2,
    Guile = 3,
    Ken = 4,
    ChunLi = 5,
    Zangief = 6,
    Dhalsim = 7,
    MBison = 8,  // Boss #4 (Final Boss)
    Sagat = 9,   // Boss #3
    Balrog = 10, // Boss #1
    Vega = 11,   // Boss #2
}

impl CharId {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => CharId::Ryu,
            1 => CharId::EHonda,
            2 => CharId::Blanka,
            3 => CharId::Guile,
            4 => CharId::Ken,
            5 => CharId::ChunLi,
            6 => CharId::Zangief,
            7 => CharId::Dhalsim,
            8 => CharId::MBison,
            9 => CharId::Sagat,
            10 => CharId::Balrog,
            _ => CharId::Vega,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        CHAR_SPECS[self as usize].name
    }
}

/// Exact 4 ROM Arcade Ladder permutations for Ryu (`$07:E751`, 11 opponents each:
/// 7 other World Warriors + Balrog(10) -> Vega(11) -> Sagat(9) -> M.Bison(8)).
pub const RYU_ARCADE_LADDERS: [[u8; 11]; 4] = [
    [2, 3, 1, 4, 6, 5, 7, 10, 11, 9, 8],
    [7, 5, 6, 4, 1, 3, 2, 10, 11, 9, 8],
    [4, 1, 7, 3, 6, 2, 5, 10, 11, 9, 8],
    [5, 2, 6, 3, 7, 1, 4, 10, 11, 9, 8],
];

/// Fixed-point 8.8 helper: convert f32 px/f to i32 (1.0 px = 256 units).
#[inline]
pub const fn fp(val: i32) -> i32 {
    val << 8
}

/// Per-character mobility, geometry, and Level-15 CPU AI profile (ROM Bank `$07`, `$03`, `$04`).
#[derive(Copy, Clone, Debug)]
pub struct CharSpec {
    pub id: u8,
    pub name: &'static str,
    pub wall_margin: i32,     // $07:EA0D (+0xFA)
    pub throwable_rx: i32,    // $07:EA25 (+0x6A); Sagat=0, Bison=0!
    pub walk_fwd_fp: i32,     // 8.8 fixed px/f
    pub walk_back_fp: i32,    // 8.8 fixed px/f
    pub jump_vx_fp: i32,      // 8.8 fixed px/f
    pub jump_vy_fp: i32,      // 8.8 fixed upward px/f
    pub jump_g_fp: i32,       // 8.8 fixed gravity px/f^2
    pub push_rx: i32,         // standing pushbox half-width
    pub hurt_rx: i32,         // standing hurtbox half-width
    pub hurt_stand_h: i32,    // standing hurtbox height
    pub hurt_crouch_h: i32,   // crouching hurtbox height
    pub cpu_dizzy_mash: u8,   // $07:917D
    // Decoded Level-15 AI Reaction Weights out of 16 (Banks $03/$04)
    pub ai_th00_jump_fb: u8,       // Jump over incoming fireball
    pub ai_th00_counter_proj: u8,  // Counter-fireball / special vs fireball
    pub ai_th00_slide_or_stomp: u8,// Dhalsim slide / Bison head-stomp / Ken SRK vs fireball
    pub ai_th06_antiair_spec: u8,  // Instant Frame-1 special/fierce anti-air vs jump-in
    pub ai_th06_antiair_air: u8,   // Air-to-air intercept vs jump-in
    pub ai_th06_land_throw: u8,    // Wait-for-landing Frame-1 throw vs jump-in
    pub ai_proj_react_range: i32,  // $7E:5FC0[0] fireball reaction radius (px)
    pub ai_has_proj: bool,
    pub ai_proj_speed_fp: i32,     // Fast projectile speed (8.8 fp)
    pub ai_proj_high_y: i32,       // Standing projectile Y (144 standard, 125 Sagat high)
    pub ai_has_low_proj: bool,     // Sagat Low Tiger Shot (Y=160)
}

pub const CHAR_SPECS: [CharSpec; NUM_CHARS] = [
    // 0: Ryu
    CharSpec {
        id: 0, name: "RYU", wall_margin: 23, throwable_rx: 16,
        walk_fwd_fp: 445, walk_back_fp: 297, // 1.74 / 1.16
        jump_vx_fp: 594, jump_vy_fp: 1613, jump_g_fp: 62, // 2.32, 6.30, 0.242
        push_rx: 10, hurt_rx: 18, hurt_stand_h: 78, hurt_crouch_h: 50,
        cpu_dizzy_mash: 2,
        ai_th00_jump_fb: 4, ai_th00_counter_proj: 4, ai_th00_slide_or_stomp: 2,
        ai_th06_antiair_spec: 2, ai_th06_antiair_air: 2, ai_th06_land_throw: 7,
        ai_proj_react_range: 74, ai_has_proj: true, ai_proj_speed_fp: 742, ai_proj_high_y: 144, ai_has_low_proj: false,
    },
    // 1: E.Honda
    CharSpec {
        id: 1, name: "E.HONDA", wall_margin: 32, throwable_rx: 26,
        walk_fwd_fp: 353, walk_back_fp: 241, // 1.38 / 0.94
        jump_vx_fp: 502, jump_vy_fp: 1475, jump_g_fp: 66, // 1.96, 5.76, 0.258
        push_rx: 16, hurt_rx: 25, hurt_stand_h: 82, hurt_crouch_h: 56,
        cpu_dizzy_mash: 2,
        ai_th00_jump_fb: 9, ai_th00_counter_proj: 3, ai_th00_slide_or_stomp: 0,
        ai_th06_antiair_spec: 4, ai_th06_antiair_air: 0, ai_th06_land_throw: 10,
        ai_proj_react_range: 68, ai_has_proj: false, ai_proj_speed_fp: 0, ai_proj_high_y: 144, ai_has_low_proj: false,
    },
    // 2: Blanka
    CharSpec {
        id: 2, name: "BLANKA", wall_margin: 31, throwable_rx: 23,
        walk_fwd_fp: 333, walk_back_fp: 279, // 1.30 / 1.09
        jump_vx_fp: 525, jump_vy_fp: 2506, jump_g_fp: 125, // 2.05, 9.79, 0.488
        push_rx: 15, hurt_rx: 24, hurt_stand_h: 72, hurt_crouch_h: 50,
        cpu_dizzy_mash: 1,
        ai_th00_jump_fb: 12, ai_th00_counter_proj: 2, ai_th00_slide_or_stomp: 0,
        ai_th06_antiair_spec: 4, ai_th06_antiair_air: 3, ai_th06_land_throw: 4,
        ai_proj_react_range: 72, ai_has_proj: false, ai_proj_speed_fp: 0, ai_proj_high_y: 144, ai_has_low_proj: false,
    },
    // 3: Guile
    CharSpec {
        id: 3, name: "GUILE", wall_margin: 23, throwable_rx: 19,
        walk_fwd_fp: 502, walk_back_fp: 371, // 1.96 / 1.45
        jump_vx_fp: 594, jump_vy_fp: 1559, jump_g_fp: 62, // 2.32, 6.09, 0.242
        push_rx: 11, hurt_rx: 19, hurt_stand_h: 80, hurt_crouch_h: 52,
        cpu_dizzy_mash: 2,
        ai_th00_jump_fb: 8, ai_th00_counter_proj: 6, ai_th00_slide_or_stomp: 0,
        ai_th06_antiair_spec: 6, ai_th06_antiair_air: 0, ai_th06_land_throw: 6,
        ai_proj_react_range: 76, ai_has_proj: true, ai_proj_speed_fp: 690, ai_proj_high_y: 144, ai_has_low_proj: false,
    },
    // 4: Ken
    CharSpec {
        id: 4, name: "KEN", wall_margin: 23, throwable_rx: 16,
        walk_fwd_fp: 476, walk_back_fp: 297, // 1.86 / 1.16
        jump_vx_fp: 594, jump_vy_fp: 1613, jump_g_fp: 62, // 2.32, 6.30, 0.242
        push_rx: 10, hurt_rx: 18, hurt_stand_h: 78, hurt_crouch_h: 50,
        cpu_dizzy_mash: 2,
        ai_th00_jump_fb: 7, ai_th00_counter_proj: 5, ai_th00_slide_or_stomp: 3,
        ai_th06_antiair_spec: 3, ai_th06_antiair_air: 1, ai_th06_land_throw: 8,
        ai_proj_react_range: 74, ai_has_proj: true, ai_proj_speed_fp: 742, ai_proj_high_y: 144, ai_has_low_proj: false,
    },
    // 5: Chun-Li
    CharSpec {
        id: 5, name: "CHUN-LI", wall_margin: 21, throwable_rx: 14,
        walk_fwd_fp: 594, walk_back_fp: 445, // 2.32 / 1.74
        jump_vx_fp: 630, jump_vy_fp: 2519, jump_g_fp: 97, // 2.46, 9.84, 0.379
        push_rx: 10, hurt_rx: 17, hurt_stand_h: 76, hurt_crouch_h: 48,
        cpu_dizzy_mash: 1,
        ai_th00_jump_fb: 14, ai_th00_counter_proj: 0, ai_th00_slide_or_stomp: 0,
        ai_th06_antiair_spec: 2, ai_th06_antiair_air: 6, ai_th06_land_throw: 4,
        ai_proj_react_range: 78, ai_has_proj: false, ai_proj_speed_fp: 0, ai_proj_high_y: 144, ai_has_low_proj: false,
    },
    // 6: Zangief
    CharSpec {
        id: 6, name: "ZANGIEF", wall_margin: 27, throwable_rx: 26,
        walk_fwd_fp: 371, walk_back_fp: 223, // 1.45 / 0.87
        jump_vx_fp: 407, jump_vy_fp: 1669, jump_g_fp: 76, // 1.59, 6.52, 0.297
        push_rx: 16, hurt_rx: 25, hurt_stand_h: 88, hurt_crouch_h: 58,
        cpu_dizzy_mash: 3,
        ai_th00_jump_fb: 14, ai_th00_counter_proj: 2, ai_th00_slide_or_stomp: 0,
        ai_th06_antiair_spec: 3, ai_th06_antiair_air: 1, ai_th06_land_throw: 10,
        ai_proj_react_range: 66, ai_has_proj: false, ai_proj_speed_fp: 0, ai_proj_high_y: 144, ai_has_low_proj: false,
    },
    // 7: Dhalsim
    CharSpec {
        id: 7, name: "DHALSIM", wall_margin: 23, throwable_rx: 19,
        walk_fwd_fp: 297, walk_back_fp: 205, // 1.16 / 0.80
        jump_vx_fp: 353, jump_vy_fp: 1364, jump_g_fp: 41, // 1.38, 5.33, 0.160
        push_rx: 11, hurt_rx: 18, hurt_stand_h: 80, hurt_crouch_h: 50,
        cpu_dizzy_mash: 1,
        ai_th00_jump_fb: 6, ai_th00_counter_proj: 4, ai_th00_slide_or_stomp: 4,
        ai_th06_antiair_spec: 3, ai_th06_antiair_air: 3, ai_th06_land_throw: 2,
        ai_proj_react_range: 80, ai_has_proj: true, ai_proj_speed_fp: 460, ai_proj_high_y: 144, ai_has_low_proj: false,
    },
    // 8: M. Bison (Boss #4 - Final Boss)
    CharSpec {
        id: 8, name: "M.BISON", wall_margin: 23, throwable_rx: 0,
        walk_fwd_fp: 594, walk_back_fp: 445, // 2.32 / 1.74
        jump_vx_fp: 742, jump_vy_fp: 2089, jump_g_fp: 83, // 2.90, 8.16, 0.324
        push_rx: 13, hurt_rx: 20, hurt_stand_h: 82, hurt_crouch_h: 52,
        cpu_dizzy_mash: 3,
        ai_th00_jump_fb: 8, ai_th00_counter_proj: 2, ai_th00_slide_or_stomp: 3, // Psycho Crusher / Head Stomp!
        ai_th06_antiair_spec: 7, ai_th06_antiair_air: 4, ai_th06_land_throw: 0,
        ai_proj_react_range: 82, ai_has_proj: false, ai_proj_speed_fp: 0, ai_proj_high_y: 144, ai_has_low_proj: false,
    },
    // 9: Sagat (Boss #3)
    CharSpec {
        id: 9, name: "SAGAT", wall_margin: 26, throwable_rx: 0,
        walk_fwd_fp: 371, walk_back_fp: 297, // 1.45 / 1.16
        jump_vx_fp: 407, jump_vy_fp: 1669, jump_g_fp: 76, // 1.59, 6.52, 0.297
        push_rx: 14, hurt_rx: 21, hurt_stand_h: 92, hurt_crouch_h: 60,
        cpu_dizzy_mash: 2,
        ai_th00_jump_fb: 6, ai_th00_counter_proj: 6, ai_th00_slide_or_stomp: 0,
        ai_th06_antiair_spec: 9, ai_th06_antiair_air: 0, ai_th06_land_throw: 0,
        ai_proj_react_range: 78, ai_has_proj: true, ai_proj_speed_fp: 1039, ai_proj_high_y: 125, ai_has_low_proj: true, // $07:9BC2 4.06 px/f!
    },
    // 10: Balrog (Boss #1)
    CharSpec {
        id: 10, name: "BALROG", wall_margin: 23, throwable_rx: 20,
        walk_fwd_fp: 520, walk_back_fp: 445, // 2.03 / 1.74
        jump_vx_fp: 520, jump_vy_fp: 1613, jump_g_fp: 69, // 2.03, 6.30, 0.270
        push_rx: 14, hurt_rx: 22, hurt_stand_h: 82, hurt_crouch_h: 54,
        cpu_dizzy_mash: 1,
        ai_th00_jump_fb: 11, ai_th00_counter_proj: 2, ai_th00_slide_or_stomp: 0,
        ai_th06_antiair_spec: 16, ai_th06_antiair_air: 0, ai_th06_land_throw: 0,
        ai_proj_react_range: 74, ai_has_proj: false, ai_proj_speed_fp: 0, ai_proj_high_y: 144, ai_has_low_proj: false,
    },
    // 11: Vega (Boss #2)
    CharSpec {
        id: 11, name: "VEGA", wall_margin: 23, throwable_rx: 13,
        walk_fwd_fp: 668, walk_back_fp: 520, // 2.61 / 2.03
        jump_vx_fp: 817, jump_vy_fp: 2729, jump_g_fp: 153, // 3.19, 10.66, 0.598 (35f!)
        push_rx: 11, hurt_rx: 18, hurt_stand_h: 82, hurt_crouch_h: 50,
        cpu_dizzy_mash: 1,
        ai_th00_jump_fb: 16, ai_th00_counter_proj: 0, ai_th00_slide_or_stomp: 0,
        ai_th06_antiair_spec: 0, ai_th06_antiair_air: 16, ai_th06_land_throw: 0,
        ai_proj_react_range: 84, ai_has_proj: false, ai_proj_speed_fp: 0, ai_proj_high_y: 144, ai_has_low_proj: false,
    },
];

/// Attack blockability type (`$07:905B`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AtkHeight {
    High = 0,     // Blocked by both stand & crouch
    Low = 1,      // Hits stand-guard; blocked ONLY by crouch-guard (cr.LK/MK/HK, slides)
    Overhead = 2, // Hits crouch-guard; blocked ONLY by stand-guard (jumping attacks, Head Press)
    Special = 3,  // Blocked by both stand & crouch, deals 25% chip (min 2)
    Unblockable = 4, // Throws / SPD
}

/// Strength tier (`$07:9105`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HitStrength {
    Light = 0,  // 11f stun, 16px push, +6 stun (40f decay)
    Medium = 1, // 16f stun, 26px push, +11 stun (55f decay)
    Heavy = 2,  // 20f stun, 40px push, +14 stun (80f decay)
    Special = 3,// 20f stun, 40px push, +15 stun (120f decay)
}

pub const HITSTUN_FRAMES: [u8; 4] = [11, 16, 20, 20];
pub const PUSHBACK_PX: [i32; 4] = [16, 26, 40, 40];
pub const STUN_ADD: [i32; 4] = [6, 11, 14, 15];
pub const STUN_DECAY_FRAMES: [u8; 4] = [40, 55, 80, 120];

/// Guts reduction numerator out of 32 for defender HP < 38 (`$07:D7C7`).
#[inline]
pub const fn guts_scale_32(defender_hp: i32) -> i32 {
    if defender_hp >= 38 {
        0
    } else if defender_hp >= 30 {
        4 // -12.5%
    } else if defender_hp >= 24 {
        8 // -25%
    } else if defender_hp >= 18 {
        12 // -37.5%
    } else if defender_hp >= 12 {
        16 // -50%
    } else if defender_hp >= 6 {
        20 // -62.5%
    } else {
        24 // -75%
    }
}

/// Compute net hit damage with ROM Guts scaling (`$00:DB9C-$00:DCB9`, min 2).
#[inline]
pub const fn apply_guts_damage(base_net_dmg: i32, defender_hp: i32) -> i32 {
    let g = guts_scale_32(defender_hp);
    let reduced = base_net_dmg - ((base_net_dmg * g) >> 5);
    if reduced < 2 { 2 } else { reduced }
}

/// Compute chip damage on blocked special (`max(2, dmg >> 2)`, `$00:DAC8`).
#[inline]
pub const fn chip_damage(net_dmg: i32) -> i32 {
    let c = net_dmg >> 2;
    if c < 2 { 2 } else { c }
}

/// Canonical move IDs used inside `sf2-sim`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MoveId {
    None = 0,
    // Standing normals (close & far merged via proximity check in sim)
    StandLp = 1,
    StandMp = 2,
    StandHp = 3,
    StandLk = 4,
    StandMk = 5,
    StandHk = 6,
    // Crouching normals
    CrouchLp = 7,
    CrouchMp = 8,
    CrouchHp = 9,
    CrouchLk = 10,
    CrouchMk = 11,
    CrouchHk = 12, // Sweep KD
    // Jumping normals
    JumpLp = 13,
    JumpMp = 14,
    JumpHp = 15,
    JumpLk = 16,
    JumpMk = 17, // Cross-up
    JumpHk = 18,
    // Throws
    ThrowFwd = 19,
    ThrowBack = 20,
    // Ryu / Ken Specials
    HadoukenLp = 21,
    HadoukenMp = 22,
    HadoukenHp = 23,
    ShoryukenLp = 24,
    ShoryukenHp = 25,
    TatsuLk = 26,
    TatsuHk = 27,
    // Opponent Signature Specials (faithful Level-7 ROM bosses & World Warriors)
    OppSonicBoom = 28,    // Guile fast projectile (10f startup, 26f recov)
    OppFlashKick = 29,    // Guile invuln anti-air KD
    OppHeadbutt = 30,     // Honda fast horizontal charge torpedo
    OppBlankaBall = 31,   // Blanka fast roll + block rebound
    OppElectricity = 32,  // Blanka/Honda/Chun multi-hit close trap
    OppSpd = 33,          // Zangief 1-frame extended grab (58 dmg!)
    OppLariat = 34,       // Zangief fireball-invuln spin (low-sweepable)
    OppDhalsimPoke = 35,  // Dhalsim extended limb (120px reach + extended hurtbox!)
    OppSlide = 36,        // Dhalsim/Vega low slide under highs
    OppDashPunch = 37,    // Balrog Dash Straight / Upper
    OppBarcelona = 38,    // Vega wall-dive homing slash/drop
    OppTigerHigh = 39,    // Sagat High Tiger Shot (duckable!)
    OppTigerLow = 40,     // Sagat Low Tiger Shot (Tatsu clears!)
    OppTigerUpper = 41,   // Sagat Frame-1 Tiger Uppercut (48 dmg!)
    OppTigerKnee = 42,    // Sagat advancing knee
    OppPsychoCrusher = 43,// Bison full-screen flaming torpedo (beats fireballs!)
    OppScissorKick = 44,  // Bison Double Knee Press advancing low/chip
    OppHeadStomp = 45,    // Bison homing stomp onto P1 head
}

impl MoveId {
    #[inline]
    pub const fn is_special(self) -> bool {
        (self as u8) >= 21
    }

    #[inline]
    pub const fn is_crouch(self) -> bool {
        let v = self as u8;
        v >= 7 && v <= 12
    }

    #[inline]
    pub const fn is_air(self) -> bool {
        let v = self as u8;
        v >= 13 && v <= 18
    }
}

/// Complete baked move specification (exact ROM startup/active/recov, hitboxes, physics, invuln).
#[derive(Copy, Clone, Debug)]
pub struct MoveSpec {
    pub id: MoveId,
    pub startup: u8,       // Frames before first active frame (1-indexed -> hit on frame == startup)
    pub active: u8,        // Active hitbox duration
    pub recovery: u8,      // Recovery frames after active
    pub dmg: i32,          // Net damage at default scale=4
    pub height: AtkHeight,
    pub strength: HitStrength,
    pub knockdown: bool,   // Forces knockdown on grounded hit
    pub cancelable: bool,  // Grounded 2-in-1 special-cancelable
    pub invuln_frames: u8, // Full hurtbox invulnerability frames from startup
    pub proj_invuln: bool, // Upper-body projectile invuln (Zangief Lariat / Psycho Crusher)
    pub multi_hit_period: u8, // 0 = single hit; >0 = re-hit every N frames
    // Hitbox offset relative to fighter (x, y): center = (x + facing*dx, y - dy), half-extents (rx, ry)
    pub hb_dx: i32,
    pub hb_dy: i32,
    pub hb_rx: i32,
    pub hb_ry: i32,
    // Optional special movement velocity (8.8 fp)
    pub move_vx_fp: i32,
    pub move_vy_fp: i32,
    pub move_ay_fp: i32,
}

impl MoveSpec {
    #[inline]
    pub const fn total_frames(&self) -> u8 {
        self.startup.saturating_add(self.active).saturating_add(self.recovery)
    }
}

/// Lookup table indexed by `MoveId as usize` (46 entries).
pub const MOVE_SPECS: [MoveSpec; 46] = [
    // 0: None
    MoveSpec { id: MoveId::None, startup: 0, active: 0, recovery: 0, dmg: 0, height: AtkHeight::High, strength: HitStrength::Light, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 0, hb_dy: 0, hb_rx: 0, hb_ry: 0, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    // 1..6: Ryu Standing Normals (exact live-verified SNES durations from wram_complete.json / lab_2p.json)
    MoveSpec { id: MoveId::StandLp, startup: 4, active: 4, recovery: 6, dmg: 15, height: AtkHeight::High, strength: HitStrength::Light, knockdown: false, cancelable: true, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 24, hb_dy: 65, hb_rx: 16, hb_ry: 10, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::StandMp, startup: 5, active: 4, recovery: 13, dmg: 23, height: AtkHeight::High, strength: HitStrength::Medium, knockdown: false, cancelable: true, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 30, hb_dy: 66, hb_rx: 20, hb_ry: 10, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::StandHp, startup: 7, active: 6, recovery: 22, dmg: 31, height: AtkHeight::High, strength: HitStrength::Heavy, knockdown: false, cancelable: true, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 32, hb_dy: 66, hb_rx: 22, hb_ry: 14, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::StandLk, startup: 7, active: 6, recovery: 8, dmg: 17, height: AtkHeight::High, strength: HitStrength::Light, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 26, hb_dy: 55, hb_rx: 19, hb_ry: 14, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::StandMk, startup: 10, active: 8, recovery: 14, dmg: 23, height: AtkHeight::High, strength: HitStrength::Medium, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 30, hb_dy: 68, hb_rx: 23, hb_ry: 14, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::StandHk, startup: 6, active: 10, recovery: 17, dmg: 31, height: AtkHeight::High, strength: HitStrength::Heavy, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 32, hb_dy: 72, hb_rx: 20, hb_ry: 14, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    // 7..12: Ryu Crouching Normals (exact live SNES durations: cr.LP 22, cr.MP 30, cr.HP 41, cr.LK 27, cr.MK 34, cr.HK 50)
    MoveSpec { id: MoveId::CrouchLp, startup: 4, active: 4, recovery: 14, dmg: 15, height: AtkHeight::High, strength: HitStrength::Light, knockdown: false, cancelable: true, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 24, hb_dy: 36, hb_rx: 17, hb_ry: 10, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::CrouchMp, startup: 5, active: 4, recovery: 21, dmg: 23, height: AtkHeight::High, strength: HitStrength::Medium, knockdown: false, cancelable: true, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 28, hb_dy: 36, hb_rx: 21, hb_ry: 10, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::CrouchHp, startup: 5, active: 10, recovery: 26, dmg: 30, height: AtkHeight::High, strength: HitStrength::Heavy, knockdown: false, cancelable: true, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 22, hb_dy: 72, hb_rx: 18, hb_ry: 28, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::CrouchLk, startup: 4, active: 4, recovery: 19, dmg: 15, height: AtkHeight::Low, strength: HitStrength::Light, knockdown: false, cancelable: true, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 32, hb_dy: 10, hb_rx: 23, hb_ry: 10, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::CrouchMk, startup: 5, active: 6, recovery: 23, dmg: 23, height: AtkHeight::Low, strength: HitStrength::Medium, knockdown: false, cancelable: true, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 34, hb_dy: 10, hb_rx: 24, hb_ry: 10, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::CrouchHk, startup: 5, active: 6, recovery: 39, dmg: 30, height: AtkHeight::Low, strength: HitStrength::Heavy, knockdown: true, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 36, hb_dy: 10, hb_rx: 26, hb_ry: 11, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    // 13..18: Jumping Normals (Overhead)
    MoveSpec { id: MoveId::JumpLp, startup: 4, active: 24, recovery: 4, dmg: 16, height: AtkHeight::Overhead, strength: HitStrength::Light, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 18, hb_dy: 44, hb_rx: 18, hb_ry: 15, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::JumpMp, startup: 6, active: 18, recovery: 4, dmg: 24, height: AtkHeight::Overhead, strength: HitStrength::Medium, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 18, hb_dy: 44, hb_rx: 20, hb_ry: 15, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::JumpHp, startup: 6, active: 10, recovery: 4, dmg: 32, height: AtkHeight::Overhead, strength: HitStrength::Heavy, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 20, hb_dy: 42, hb_rx: 24, hb_ry: 18, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::JumpLk, startup: 5, active: 24, recovery: 4, dmg: 16, height: AtkHeight::Overhead, strength: HitStrength::Light, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 18, hb_dy: 42, hb_rx: 22, hb_ry: 14, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::JumpMk, startup: 7, active: 13, recovery: 4, dmg: 23, height: AtkHeight::Overhead, strength: HitStrength::Medium, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 4, hb_dy: 38, hb_rx: 32, hb_ry: 16, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::JumpHk, startup: 7, active: 10, recovery: 4, dmg: 31, height: AtkHeight::Overhead, strength: HitStrength::Heavy, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 20, hb_dy: 38, hb_rx: 32, hb_ry: 16, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    // 19..20: Throws (0f grab, 46 dmg unblockable KD)
    MoveSpec { id: MoveId::ThrowFwd, startup: 1, active: 1, recovery: 44, dmg: 46, height: AtkHeight::Unblockable, strength: HitStrength::Special, knockdown: true, cancelable: false, invuln_frames: 24, proj_invuln: false, multi_hit_period: 0, hb_dx: 24, hb_dy: 46, hb_rx: 22, hb_ry: 24, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::ThrowBack, startup: 1, active: 1, recovery: 44, dmg: 46, height: AtkHeight::Unblockable, strength: HitStrength::Special, knockdown: true, cancelable: false, invuln_frames: 24, proj_invuln: false, multi_hit_period: 0, hb_dx: 24, hb_dy: 46, hb_rx: 22, hb_ry: 24, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    // 21..23: Hadouken (12f startup -> spawns projectile, 40f recovery)
    MoveSpec { id: MoveId::HadoukenLp, startup: 12, active: 1, recovery: 39, dmg: 33, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 46, hb_dy: 48, hb_rx: 0, hb_ry: 0, move_vx_fp: 445, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::HadoukenMp, startup: 12, active: 1, recovery: 39, dmg: 33, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 46, hb_dy: 48, hb_rx: 0, hb_ry: 0, move_vx_fp: 594, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::HadoukenHp, startup: 12, active: 1, recovery: 39, dmg: 33, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 46, hb_dy: 48, hb_rx: 0, hb_ry: 0, move_vx_fp: 742, move_vy_fp: 0, move_ay_fp: 0 },
    // 24..25: Shoryuken (5f startup, 22f/34f full invuln, ROM physics)
    MoveSpec { id: MoveId::ShoryukenLp, startup: 5, active: 18, recovery: 23, dmg: 43, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: false, cancelable: false, invuln_frames: 22, proj_invuln: false, multi_hit_period: 0, hb_dx: 20, hb_dy: 62, hb_rx: 18, hb_ry: 32, move_vx_fp: 594, move_vy_fp: 1114, move_ay_fp: 84 },
    MoveSpec { id: MoveId::ShoryukenHp, startup: 5, active: 30, recovery: 26, dmg: 45, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: false, cancelable: false, invuln_frames: 34, proj_invuln: false, multi_hit_period: 16, hb_dx: 22, hb_dy: 66, hb_rx: 19, hb_ry: 34, move_vx_fp: 1188, move_vy_fp: 2005, move_ay_fp: 84 },
    // 26..27: Tatsumaki (11f rise + 36f/60f spin, multi-hit 24 dmg, clears low proj)
    MoveSpec { id: MoveId::TatsuLk, startup: 11, active: 36, recovery: 10, dmg: 24, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 12, hb_dx: 20, hb_dy: 58, hb_rx: 22, hb_ry: 15, move_vx_fp: 371, move_vy_fp: 891, move_ay_fp: 83 },
    MoveSpec { id: MoveId::TatsuHk, startup: 11, active: 60, recovery: 12, dmg: 24, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 12, hb_dx: 20, hb_dy: 58, hb_rx: 22, hb_ry: 15, move_vx_fp: 520, move_vy_fp: 891, move_ay_fp: 83 },
    // 28..45: Opponent Signature Specials (Level-7 CPU AI faithful)
    MoveSpec { id: MoveId::OppSonicBoom, startup: 10, active: 1, recovery: 26, dmg: 29, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 44, hb_dy: 48, hb_rx: 0, hb_ry: 0, move_vx_fp: 690, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppFlashKick, startup: 4, active: 16, recovery: 34, dmg: 44, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: true, cancelable: false, invuln_frames: 18, proj_invuln: false, multi_hit_period: 0, hb_dx: 28, hb_dy: 68, hb_rx: 32, hb_ry: 34, move_vx_fp: 600, move_vy_fp: 1750, move_ay_fp: 88 },
    MoveSpec { id: MoveId::OppHeadbutt, startup: 7, active: 26, recovery: 24, dmg: 42, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: true, cancelable: false, invuln_frames: 6, proj_invuln: false, multi_hit_period: 0, hb_dx: 24, hb_dy: 48, hb_rx: 26, hb_ry: 18, move_vx_fp: 1380, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppBlankaBall, startup: 6, active: 26, recovery: 28, dmg: 38, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: true, cancelable: false, invuln_frames: 4, proj_invuln: false, multi_hit_period: 0, hb_dx: 16, hb_dy: 44, hb_rx: 24, hb_ry: 22, move_vx_fp: 1450, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppElectricity, startup: 6, active: 36, recovery: 16, dmg: 18, height: AtkHeight::Special, strength: HitStrength::Medium, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 12, hb_dx: 16, hb_dy: 42, hb_rx: 30, hb_ry: 26, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppSpd, startup: 1, active: 2, recovery: 34, dmg: 64, height: AtkHeight::Unblockable, strength: HitStrength::Special, knockdown: true, cancelable: false, invuln_frames: 26, proj_invuln: false, multi_hit_period: 0, hb_dx: 32, hb_dy: 46, hb_rx: 42, hb_ry: 36, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppLariat, startup: 4, active: 36, recovery: 14, dmg: 38, height: AtkHeight::Special, strength: HitStrength::Heavy, knockdown: true, cancelable: false, invuln_frames: 6, proj_invuln: true, multi_hit_period: 12, hb_dx: 12, hb_dy: 48, hb_rx: 42, hb_ry: 32, move_vx_fp: 480, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppDhalsimPoke, startup: 7, active: 10, recovery: 16, dmg: 28, height: AtkHeight::High, strength: HitStrength::Medium, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 68, hb_dy: 50, hb_rx: 60, hb_ry: 16, move_vx_fp: 0, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppSlide, startup: 5, active: 18, recovery: 18, dmg: 28, height: AtkHeight::Low, strength: HitStrength::Medium, knockdown: true, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 28, hb_dy: 14, hb_rx: 32, hb_ry: 14, move_vx_fp: 1120, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppDashPunch, startup: 5, active: 22, recovery: 18, dmg: 42, height: AtkHeight::Special, strength: HitStrength::Heavy, knockdown: false, cancelable: false, invuln_frames: 4, proj_invuln: false, multi_hit_period: 0, hb_dx: 26, hb_dy: 52, hb_rx: 30, hb_ry: 22, move_vx_fp: 1580, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppBarcelona, startup: 14, active: 28, recovery: 14, dmg: 46, height: AtkHeight::Overhead, strength: HitStrength::Special, knockdown: true, cancelable: false, invuln_frames: 14, proj_invuln: true, multi_hit_period: 0, hb_dx: 8, hb_dy: 16, hb_rx: 32, hb_ry: 34, move_vx_fp: 1200, move_vy_fp: 1850, move_ay_fp: 118 },
    MoveSpec { id: MoveId::OppTigerHigh, startup: 10, active: 1, recovery: 28, dmg: 34, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 48, hb_dy: 67, hb_rx: 0, hb_ry: 0, move_vx_fp: 1039, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppTigerLow, startup: 10, active: 1, recovery: 28, dmg: 34, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: false, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 48, hb_dy: 32, hb_rx: 0, hb_ry: 0, move_vx_fp: 1039, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppTigerUpper, startup: 4, active: 22, recovery: 32, dmg: 48, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: true, cancelable: false, invuln_frames: 22, proj_invuln: false, multi_hit_period: 0, hb_dx: 24, hb_dy: 72, hb_rx: 22, hb_ry: 36, move_vx_fp: 900, move_vy_fp: 1950, move_ay_fp: 86 },
    MoveSpec { id: MoveId::OppTigerKnee, startup: 7, active: 18, recovery: 22, dmg: 38, height: AtkHeight::Special, strength: HitStrength::Heavy, knockdown: true, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 0, hb_dx: 22, hb_dy: 46, hb_rx: 24, hb_ry: 24, move_vx_fp: 1150, move_vy_fp: 750, move_ay_fp: 68 },
    MoveSpec { id: MoveId::OppPsychoCrusher, startup: 8, active: 30, recovery: 22, dmg: 46, height: AtkHeight::Special, strength: HitStrength::Special, knockdown: true, cancelable: false, invuln_frames: 6, proj_invuln: true, multi_hit_period: 12, hb_dx: 16, hb_dy: 50, hb_rx: 32, hb_ry: 18, move_vx_fp: 1580, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppScissorKick, startup: 7, active: 20, recovery: 18, dmg: 34, height: AtkHeight::Special, strength: HitStrength::Heavy, knockdown: true, cancelable: false, invuln_frames: 0, proj_invuln: false, multi_hit_period: 10, hb_dx: 26, hb_dy: 32, hb_rx: 28, hb_ry: 18, move_vx_fp: 1280, move_vy_fp: 0, move_ay_fp: 0 },
    MoveSpec { id: MoveId::OppHeadStomp, startup: 14, active: 28, recovery: 16, dmg: 44, height: AtkHeight::Overhead, strength: HitStrength::Special, knockdown: true, cancelable: false, invuln_frames: 12, proj_invuln: true, multi_hit_period: 0, hb_dx: 4, hb_dy: 14, hb_rx: 28, hb_ry: 32, move_vx_fp: 1100, move_vy_fp: 1900, move_ay_fp: 110 },
];

/// SNES RetroPad bitmask constants (100% identical to `reference/snes_oracle.py` & `toolkit/libretro.py`).
pub const JOY_LK: u16 = 1 << 0;     // B
pub const JOY_LP: u16 = 1 << 1;     // Y
pub const JOY_SELECT: u16 = 1 << 2; // MASKED
pub const JOY_START: u16 = 1 << 3;  // MASKED
pub const JOY_UP: u16 = 1 << 4;
pub const JOY_DOWN: u16 = 1 << 5;
pub const JOY_LEFT: u16 = 1 << 6;
pub const JOY_RIGHT: u16 = 1 << 7;
pub const JOY_MK: u16 = 1 << 8;     // A
pub const JOY_MP: u16 = 1 << 9;     // X
pub const JOY_HP: u16 = 1 << 10;    // L
pub const JOY_HK: u16 = 1 << 11;    // R
pub const JOY_LEGAL_COMBAT_MASK: u16 = !(JOY_START | JOY_SELECT);

/// Compile-time schema hash locked across Rust `sf2-py` and Python `ObsAdapter`.
pub const OBS_SCHEMA_HASH: u64 = 0x5F20_0080_0029_0002;
