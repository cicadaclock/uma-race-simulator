//! A race's skills for the GPU: the skill program (static for the race: parsed conditions, abilities, lookup tables
//! and where each piece of state lives) and the skill state (timers, latches, lists, modifier handles). Formats in
//! `skill_spec.rs`.
//!
//! What the CPU keeps only for speed is left out: a condition's wake thresholds and the per-horse skill walk. A term
//! whose `is_activated` nothing reads later (a pure term outside a group with `random_lot_other_activate`; only
//! `change_order` reads its own) is written as 0, because the CPU skips updating pure terms of a failed group. The
//! targets an ability picked are not kept either: only the activation itself uses them.

include!(concat!(env!("OUT_DIR"), "/skill_gen.rs"));

use crate::sim::race::Race;
use crate::sim::skill::ability::SkillAbilityAdditionalActivate;
use crate::sim::skill::trigger::kind::SkillTriggerKind as K;
use crate::sim::skill::trigger::window::{DistanceInit, calc_corner_distance, calc_final_corner_distance};
use crate::sim::skill::trigger::{NO_SENTINEL, SkillTrigger, SkillTriggerCollection, corner_from, final_corner_from, fixed_truth};
use crate::sim::skill::{SkillDetailRef, tag_ids, value};

pub use crate::sim::skill::ability::ModifierHandle;

/// `PS_OBSERVATION` bits.
pub const OBS_OBSERVED: u32 = 1;
pub const OBS_SILENT: u32 = 2;
pub const OBS_MUTED: u32 = 4;

/// `PS_OWN_RNG` of a skill without a generator of its own.
pub const NO_OWN_RNG: u32 = u32::MAX;

/// Set on a program offset that is a word of the lane's skill state instead (`skill_state.glsl` P): where a live
/// skill's records are kept.
pub const LIVE_TAG: u32 = 1 << 31;

/// `PH_LIVE_SKILL` of a horse without a live skill.
pub const NO_LIVE_SKILL: u32 = u32::MAX;

/// `PR_FLAGS` bit of a race with a live skill: its skills' `PS_OBSERVATION` are state offsets. Its lanes need kernels
/// built with live slots ([`crate::gpu::run::Runner::with_options`]).
pub const PR_FLAG_LIVE: u32 = 2;

/// State words of a live skill's slot: its records and state. Every lane with a live skill on the same horse then has
/// the same skill state size, so the races of a skill trial share one program. The general skills of a team trial
/// survey use 181 to 370.
pub const LIVE_SLOT_WORDS: usize = 512;

const PSF_GENERAL: u32 = 1 << 8;
const PSF_TIME_MINUS_ONE: u32 = 1 << 9;
const PSF_SPECIFIC: u32 = 1 << 10;
const PSF_ACTIVATE_LOT: u32 = 1 << 11;

/// Opcodes for the `PR_INIT` construct tape (interpreted by `stage_init_construct.comp`).
pub const INIT_OP_END: u32 = 0;
pub const INIT_OP_STREAM_BEGIN: u32 = 1;
pub const INIT_OP_STREAM_END: u32 = 2;
pub const INIT_OP_RANDOM_LOT: u32 = 3;
pub const INIT_OP_ACCUM_TIME_RANDOM: u32 = 4;
pub const INIT_OP_WINDOW: u32 = 5;
pub const INIT_OP_PICK_WINDOW: u32 = 6;
pub const INIT_OP_PICK_SPAN: u32 = 7;
pub const INIT_OP_ALL_CORNER: u32 = 8;
pub const INIT_OP_FORCE_IN_MOVE: u32 = 9;
const PDF_TIME_INFINITE: u32 = 1 << 16;
const PDF_STATIC_INFINITE: u32 = 1 << 17;
const PDF_NOT_ACTIVATE_SKILL: u32 = 1 << 18;
const PDF_OWN_COOL_DOWN: u32 = 1 << 19;
const PDF_EMPTY_ABILITY: u32 = 1 << 20;
const PAF_FIXED: u32 = 1 << 24;
const PAF_DEBUFF: u32 = 1 << 25;
const PAF_AA_TYPE: u32 = 1 << 28;

fn field(x: i32, bits: u32, what: &str) -> u32 {
    assert!(x >= 0 && (x as u32) < 1 << bits, "{what} {x} does not fit the GPU's {bits} bits");
    x as u32
}

/// A race's skill program and skill state, and a name for each state word (empty from
/// [`pack_skills_unlabeled`]).
pub struct SkillPack {
    pub program: Vec<u32>,
    pub state: Vec<u32>,
    pub labels: Vec<String>,
}

struct B {
    p: Vec<u32>,
    s: Vec<u32>,
    labels: Option<Vec<String>>,
    /// Program records go in the state, at offsets tagged with LIVE_TAG (a live skill's).
    live: bool,
    /// The race has a live skill (PR_FLAG_LIVE): observation words go in the state.
    live_layout: bool,
    zero_pd: u32,
    /// When `Some`, records `race::init` RNG draw opcodes in exact creation order for GPU init.
    init_ops: Option<Vec<u32>>,
}

impl B {
    fn prog(&mut self, n: u32) -> u32 {
        if self.live {
            let at = self.s.len() as u32;
            self.s.resize(self.s.len() + n as usize, 0);
            if let Some(l) = &mut self.labels {
                l.extend((0..n).map(|k| format!("live record word {k}")));
            }
            return at | LIVE_TAG;
        }
        let at = self.p.len() as u32;
        self.p.resize(self.p.len() + n as usize, 0);
        at
    }
    /// Writes program word `at` (in the state if it is tagged).
    fn pw(&mut self, at: u32, v: u32) {
        if at & LIVE_TAG != 0 {
            self.s[(at & !LIVE_TAG) as usize] = v;
        } else {
            self.p[at as usize] = v;
        }
    }
    /// A label, formatted only when labels are kept.
    fn lab(&self, a: std::fmt::Arguments) -> String {
        if self.labels.is_some() { a.to_string() } else { String::new() }
    }

    fn state(&mut self, label: &str, fields: &[&str]) -> u32 {
        let at = self.s.len() as u32;
        for f in fields {
            self.s.push(0);
            if let Some(l) = &mut self.labels {
                l.push(format!("{label} {f}"));
            }
        }
        at
    }
    fn list(&mut self, label: &str, cap: usize) -> u32 {
        let at = self.s.len() as u32;
        self.s.push(0);
        if let Some(l) = &mut self.labels {
            l.push(format!("{label} count"));
            l.extend((0..cap).map(|k| format!("{label}[{k}]")));
        }
        self.s.resize(self.s.len() + cap, 0);
        at
    }
    fn set_list(&mut self, at: u32, v: impl IntoIterator<Item = u32>) {
        let mut n = 0;
        for x in v {
            self.s[(at + 1 + n) as usize] = x;
            n += 1;
        }
        self.s[at as usize] = n;
    }
    fn table(&mut self, pairs: &[(f32, f32)]) -> (u32, u32) {
        let at = self.prog(2 * pairs.len() as u32);
        for (k, &(t, v)) in pairs.iter().enumerate() {
            self.pw(at + 2 * k as u32, t.to_bits());
            self.pw(at + 2 * k as u32 + 1, v.to_bits());
        }
        (at, pairs.len() as u32)
    }
}

fn f(x: f32) -> u32 {
    x.to_bits()
}

/// A detail as the state's lists hold it: skill * 2 + detail.
fn detail_code(r: &SkillDetailRef) -> u32 {
    (r.skill * 2 + r.detail) as u32
}

/// The race master row's (grade, id, is_dirtgrade).
fn race_master(race: &Race) -> (i32, i32, i32) {
    let m = race.data.master.race_instance.get(&race.input.race_instance_id).and_then(|i| race.data.master.race.get(&i.race_id));
    m.map_or((0, 0, 0), |m| (m.grade, m.id, m.is_dirtgrade))
}

fn asc<T>(arr: &[T], key: impl Fn(&T) -> (f32, f32)) -> Vec<(f32, f32)> {
    arr.iter().map(key).collect()
}

/// Kind code, static payload (p0) and state words after `is_activated`.
fn kind_words(race: &Race, b: &mut B, kind: &K) -> (u32, u32, Vec<u32>) {
    let n = 0u32;
    let b32 = |x: bool| x as u32;
    let (code, p, state): (u32, u32, Vec<u32>) = match kind {
        K::Null => (K_NULL, n, vec![]),
        K::CourseCornerCount => (K_COURSE_CORNER_COUNT, n, vec![]),
        K::Grade => (K_GRADE, n, vec![]),
        K::RaceId => (K_RACE_ID, n, vec![]),
        K::Time => (K_TIME, n, vec![]),
        K::CourseDistance => (K_COURSE_DISTANCE, n, vec![]),
        K::IsDirtGrade => (K_IS_DIRT_GRADE, n, vec![]),
        K::RaceAccumulateTime => (K_RACE_ACCUMULATE_TIME, n, vec![]),
        K::Slope => (K_SLOPE, n, vec![]),
        K::Corner => (K_CORNER, n, vec![]),
        K::Furlong => (K_FURLONG, n, vec![]),
        K::Order => (K_ORDER, n, vec![]),
        K::OrderLastSpurt => (K_ORDER_LAST_SPURT, n, vec![]),
        K::OrderFinalCornerEnd => (K_ORDER_FINAL_CORNER_END, n, vec![]),
        K::GateNumber => (K_GATE_NUMBER, n, vec![]),
        K::PostNumber => (K_POST_NUMBER, n, vec![]),
        K::HorseDistanceRate => (K_HORSE_DISTANCE_RATE, n, vec![]),
        K::HorseRemainDistance => (K_HORSE_REMAIN_DISTANCE, n, vec![]),
        K::HorseDistanceDiffRate => (K_HORSE_DISTANCE_DIFF_RATE, n, vec![]),
        K::OtherHorseBehind => (K_OTHER_HORSE_BEHIND, n, vec![]),
        K::BeBlocked => (K_BE_BLOCKED, n, vec![]),
        K::BeBlockedFront => (K_BE_BLOCKED_FRONT, n, vec![]),
        K::BeBlockedSide => (K_BE_BLOCKED_SIDE, n, vec![]),
        K::BeBlockedAllContinueTime => (K_BE_BLOCKED_ALL_CONTINUE_TIME, n, vec![]),
        K::BeBlockedFrontContinueTime => (K_BE_BLOCKED_FRONT_CONTINUE_TIME, n, vec![]),
        K::BeBlockedSideContinueTime => (K_BE_BLOCKED_SIDE_CONTINUE_TIME, n, vec![]),
        K::BeBlockedFrontHpEmpty => (K_BE_BLOCKED_FRONT_HP_EMPTY, n, vec![]),
        K::BeBlockedFrontHpEmptyContinueTime => (K_BE_BLOCKED_FRONT_HP_EMPTY_CONTINUE_TIME, n, vec![]),
        K::TemptationCount => (K_TEMPTATION_COUNT, n, vec![]),
        K::CompeteFightCount => (K_COMPETE_FIGHT_COUNT, n, vec![]),
        K::GoodStart => (K_GOOD_START, n, vec![]),
        K::BadStart => (K_BAD_START, n, vec![]),
        K::BaseSpeed => (K_BASE_SPEED, n, vec![]),
        K::BaseStamina => (K_BASE_STAMINA, n, vec![]),
        K::BasePower => (K_BASE_POWER, n, vec![]),
        K::BaseGuts => (K_BASE_GUTS, n, vec![]),
        K::BaseWiz => (K_BASE_WIZ, n, vec![]),
        K::HpPer => (K_HP_PER, n, vec![]),
        K::HpEmpty => (K_HP_EMPTY, n, vec![]),
        K::CurrentSpeed => (K_CURRENT_SPEED, n, vec![]),
        K::SpeedOrder => (K_SPEED_ORDER, n, vec![]),
        K::VisibleHorse => (K_VISIBLE_HORSE, n, vec![]),
        K::ChangeOrder => (K_CHANGE_ORDER, n, vec![]),
        K::ChangeOrderOneTime => (K_CHANGE_ORDER_ONE_TIME, n, vec![]),
        K::LaneType => (K_LANE_TYPE, n, vec![]),
        K::LanePer => (K_LANE_PER, n, vec![]),
        K::MoveLane => (K_MOVE_LANE, n, vec![]),
        K::Overtake => (K_OVERTAKE, n, vec![]),
        K::OvertakeTargetContinueTime => (K_OVERTAKE_TARGET_CONTINUE_TIME, n, vec![]),
        K::OvertakeTargetHaveNoOrderUpContinueTime => (K_OVERTAKE_TARGET_NO_ORDER_UP_TIME, n, vec![]),
        K::OvertakeTargetHaveNoOrderDownContinueTime => (K_OVERTAKE_TARGET_NO_ORDER_DOWN_TIME, n, vec![]),
        K::Surrounded => (K_SURROUNDED, n, vec![]),
        K::NearHorseCount => (K_NEAR_HORSE_COUNT, n, vec![]),
        K::NearAroundAccumulateTime => (K_NEAR_AROUND_ACCUMULATE_TIME, n, vec![]),
        K::DistanceDiffTop => (K_DISTANCE_DIFF_TOP, n, vec![]),
        K::DistanceDiffInfront => (K_DISTANCE_DIFF_INFRONT, n, vec![]),
        K::DistanceDiffBehind => (K_DISTANCE_DIFF_BEHIND, n, vec![]),
        K::NearFrontHorseCount => (K_NEAR_FRONT_HORSE_COUNT, n, vec![]),
        K::NearBehindHorseCount => (K_NEAR_BEHIND_HORSE_COUNT, n, vec![]),
        K::HorseBehindIn => (K_HORSE_BEHIND_IN, n, vec![]),
        K::HorseBehindOut => (K_HORSE_BEHIND_OUT, n, vec![]),
        K::HorseInfrontNearTime => (K_HORSE_INFRONT_NEAR_TIME, n, vec![]),
        K::HorseBehindNearTime => (K_HORSE_BEHIND_NEAR_TIME, n, vec![]),
        K::HorseInfrontNearLaneTime => (K_HORSE_INFRONT_NEAR_LANE_TIME, n, vec![]),
        K::HorseBehindNearLaneTime => (K_HORSE_BEHIND_NEAR_LANE_TIME, n, vec![]),
        K::ActivateHealSkillCount => (K_ACTIVATE_HEAL_SKILL_COUNT, n, vec![]),
        K::ActivateCount => (K_ACTIVATE_COUNT, n, vec![]),
        K::ActivateCountLaterHalf => (K_ACTIVATE_COUNT_LATER_HALF, n, vec![]),
        K::ActivateCountAllTeam => (K_ACTIVATE_COUNT_ALL_TEAM, n, vec![]),
        K::ChangeOrderUpPhaseMiddle => (K_CHANGE_ORDER_UP_PHASE_MIDDLE, n, vec![]),
        K::ChangeOrderUpPhaseEndAfter => (K_CHANGE_ORDER_UP_PHASE_END_AFTER, n, vec![]),
        K::ChangeOrderUpCorner => (K_CHANGE_ORDER_UP_CORNER, n, vec![]),
        K::ChangeOrderUpLastSpurt => (K_CHANGE_ORDER_UP_LAST_SPURT, n, vec![]),
        K::ChangeOrderUpFinalCornerAfter => (K_CHANGE_ORDER_UP_FINAL_CORNER_AFTER, n, vec![]),
        K::ChangeOrderDownPhaseMiddle => (K_CHANGE_ORDER_DOWN_PHASE_MIDDLE, n, vec![]),
        K::ChangeOrderDownPhaseEndAfter => (K_CHANGE_ORDER_DOWN_PHASE_END_AFTER, n, vec![]),
        K::ChangeOrderDownCorner => (K_CHANGE_ORDER_DOWN_CORNER, n, vec![]),
        K::ChangeOrderDownLastSpurt => (K_CHANGE_ORDER_DOWN_LAST_SPURT, n, vec![]),
        K::ChangeOrderDownFinalCornerAfter => (K_CHANGE_ORDER_DOWN_FINAL_CORNER_AFTER, n, vec![]),
        K::GroundType => (K_GROUND_TYPE, n, vec![]),
        K::GroundCondition => (K_GROUND_CONDITION, n, vec![]),
        K::CourseRotation => (K_COURSE_ROTATION, n, vec![]),
        K::CourseDistanceType => (K_COURSE_DISTANCE_TYPE, n, vec![]),
        K::Weather => (K_WEATHER, n, vec![]),
        K::Season => (K_SEASON, n, vec![]),
        K::RaceTrackId => (K_RACE_TRACK_ID, n, vec![]),
        K::StraightFrontType => (K_STRAIGHT_FRONT_TYPE, n, vec![]),
        K::FinalCorner => (K_FINAL_CORNER, n, vec![]),
        K::RunningStyle => (K_RUNNING_STYLE, n, vec![]),
        K::Motivation => (K_MOTIVATION, n, vec![]),
        K::Popularity => (K_POPULARITY, n, vec![]),
        K::Phase => (K_PHASE, n, vec![]),
        K::Temptation => (K_TEMPTATION, n, vec![]),
        K::IsLastSpurt => (K_IS_LAST_SPURT, n, vec![]),
        K::LastSpurt => (K_LAST_SPURT, n, vec![]),
        K::Always => (K_ALWAYS, n, vec![]),
        K::Latched(v) => (K_LATCHED, *v as u32, vec![]),
        K::ExistCharaId(e) => (K_EXIST_CHARA_ID, b32(*e), vec![]),
        K::Hp => (K_HP, n, vec![]),
        K::BashinDiffInfront => (K_BASHIN_DIFF_INFRONT, n, vec![]),
        K::BashinDiffBehind => (K_BASHIN_DIFF_BEHIND, n, vec![]),
        K::DistanceDiffTopFloat(x) => (K_DISTANCE_DIFF_TOP_FLOAT, f(*x), vec![]),
        K::RandomLot(ok) => (K_RANDOM_LOT, n, vec![b32(*ok)]),
        K::RandomLotOtherActivate { is_lot_ok, lot_interval, lot_interval_max } => {
            (K_RANDOM_LOT_OTHER_ACTIVATE, f(*lot_interval_max), vec![b32(*is_lot_ok), f(*lot_interval)])
        }
        K::RaceAccumulateTimeRandom(s) => (K_RACE_ACCUMULATE_TIME_RANDOM, n, vec![*s as u32]),
        K::OrderRateInContinue(t) => (K_ORDER_RATE_IN_CONTINUE, *t as u32, vec![]),
        K::OrderRateOutContinue(t) => (K_ORDER_RATE_OUT_CONTINUE, *t as u32, vec![]),
        K::RunningStyleTemptationCount { style, is_check_only_opponent } => {
            (K_RUNNING_STYLE_TEMPTATION_COUNT, field(*style, 8, "temptation style") | b32(*is_check_only_opponent) << 8, vec![])
        }
        K::TemptationBehind { is_check_only_opponent } => (K_TEMPTATION_BEHIND, b32(*is_check_only_opponent), vec![]),
        K::TemptationInfront { is_check_only_opponent } => (K_TEMPTATION_INFRONT, b32(*is_check_only_opponent), vec![]),
        K::HpEmptyOneTime { prev_hp, is_initialized } => (K_HP_EMPTY_ONE_TIME, n, vec![f(*prev_hp), b32(*is_initialized)]),
        K::HorseViewerIdRemainDistance(hs) => (K_HORSE_VIEWER_ID_REMAIN_DISTANCE, hs.iter().fold(0u32, |m, &h| m | 1 << h), vec![]),
        K::HorseBehindNearLaneTimeParamSet(p) => (K_HORSE_BEHIND_NEAR_LANE_TIME_PARAM_SET, *p as u32, vec![]),
        K::SameSkillHorseCount { same_skill_horse_count, is_initialized } => {
            (K_SAME_SKILL_HORSE_COUNT, n, vec![*same_skill_horse_count as u32, b32(*is_initialized)])
        }
        K::UsedParticularSkillId(id) => (K_USED_PARTICULAR_SKILL_ID, *id as u32, vec![]),
        K::OtherCharacterActivateAdvantageSkill(t) => (K_OTHER_CHARACTER_ACTIVATE_ADVANTAGE_SKILL, *t as u32, vec![]),
        K::ActivateOtherSkillDetail(e) => (K_ACTIVATE_OTHER_SKILL_DETAIL, n, vec![b32(*e)]),
        K::ActivateCountPhase(ps) => (K_ACTIVATE_COUNT_PHASE, ps.iter().fold(0u32, |m, &p| m | 1 << p), vec![]),
        K::IsActivateAnySkill { prev_activate_skill_count, activate_this_skill_count } => {
            (K_IS_ACTIVATE_ANY_SKILL, n, vec![*prev_activate_skill_count as u32, *activate_this_skill_count as u32])
        }
        K::ActivateSkillTagGroup(tags) => {
            let at = b.prog(tags.len() as u32 + 1);
            b.pw(at, tags.len() as u32);
            for (k, &t) in tags.iter().enumerate() {
                b.pw(at + 1 + k as u32, t as u32);
            }
            (K_ACTIVATE_SKILL_TAG_GROUP, at, vec![])
        }
        K::LastStraightOneTime(prev) => (K_LAST_STRAIGHT_ONE_TIME, n, vec![b32(*prev)]),
        K::FinalCornerLaterHalf { is_initialized, is_exist_final_corner, distance_min, distance_max } => (
            K_FINAL_CORNER_LATER_HALF,
            b32(calc_final_corner_distance(race).is_some()),
            vec![b32(*is_initialized), b32(*is_exist_final_corner), f(*distance_min), f(*distance_max)],
        ),
        K::Distance(init, w) => {
            use DistanceInit::*;
            let retries = matches!(init, StraightRandom | WhileInStraightRandom | LastStraightRandom | CornerRandom | FinalCornerRandom);
            (K_DISTANCE, b32(retries), vec![f(w.distance_min), f(w.distance_max), b32(w.is_initialized), b32(w.has_distance)])
        }
        K::AllCornerRandom { distance_set_list, is_initialized } => {
            assert!(distance_set_list.len() <= 4);
            let mut s = vec![distance_set_list.len() as u32, b32(*is_initialized)];
            for k in 0..4 {
                let (lo, hi) = distance_set_list.get(k).copied().unwrap_or((0.0, 0.0));
                s.push(f(lo));
                s.push(f(hi));
            }
            (K_ALL_CORNER_RANDOM, n, s)
        }
    };
    (code, p, state)
}

const KIND_STATE_NAMES: &[&str] = &["s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9"];

/// `PT_STATE` / `PD_STATE` when a term or unused detail needs no mutable state words.
pub const NO_STATE: u32 = 0xffff_fffe;

/// The terms of a collection: program records and state. Returns (first term, count, flags).
fn pack_collection(race: &Race, owner: usize, b: &mut B, arena: &[SkillTrigger], c: &SkillTriggerCollection, label: &str) -> (u32, u32, u32) {
    let SkillTriggerCollection::Collection { start, len, any_empty_group, has_lot_other, .. } = *c else { return (0, 0, 0) };
    let first = b.prog(len * PT_WORDS);
    for k in 0..len {
        let t = &arena[(start + k) as usize];
        let (code, p, kind_state) = kind_words(race, b, &t.kind);
        let keeps_activated = has_lot_other || matches!(t.kind, K::ChangeOrder | K::Null);
        let st = if !keeps_activated && kind_state.is_empty() {
            NO_STATE
        } else {
            let mut names = vec!["is_activated"];
            names.extend(&KIND_STATE_NAMES[..kind_state.len()]);
            let st = b.state(&b.lab(format_args!("{label} t{k}")), &names);
            b.s[st as usize] = (keeps_activated && t.is_activated) as u32;
            for (j, &w) in kind_state.iter().enumerate() {
                b.s[st as usize + 1 + j] = w;
            }
            st
        };
        let r = first + k * PT_WORDS;
        let fixed = fixed_truth(race, owner, t).map_or(0, |v| if v { 1 } else { 2 });
        b.pw(r + PT_META, field(code as i32, 8, "kind") | (t.op as u32) << 8 | fixed << 12 | (t.group as u32) << 16);
        b.pw(r + PT_RH, t.value_rh as u32);
        b.pw(r + PT_STATE, st);
        b.pw(r + PT_P0, p);
        if let Some(ops) = &mut b.init_ops {
            emit_init_term(race, t, st, ops);
        }
    }
    (first, len, 1 | (any_empty_group as u32) << 1 | (has_lot_other as u32) << 2)
}

fn phase_window_bounds(race: &Race, phase: i32) -> (f32, f32) {
    let pc = &race.info.phase_distances;
    match phase {
        0 => (0.0, pc.phase_middle_start_distance),
        1 => (pc.phase_middle_start_distance, pc.phase_end_start_distance),
        2 => (pc.phase_end_start_distance, pc.phase_last_start_distance),
        3 => (pc.phase_last_start_distance, pc.course_distance),
        4 => (pc.course_distance, f32::MAX),
        _ => (0.0, 0.0),
    }
}

fn clamp_window_hi(lo: f32, max: f32) -> f32 {
    let hi = max - 10.0;
    if lo > hi { lo } else { hi }
}

/// Appends the exact `race::init` RNG draw opcode for trigger `t` (writing into `st`) to `ops`.
fn emit_init_term(race: &Race, t: &SkillTrigger, st: u32, ops: &mut Vec<u32>) {
    match &t.kind {
        K::RandomLot(_) => {
            ops.extend([INIT_OP_RANDOM_LOT, st, t.value_rh as u32]);
        }
        K::RaceAccumulateTimeRandom(_) => {
            ops.extend([INIT_OP_ACCUM_TIME_RANDOM, st, t.value_rh as u32]);
        }
        K::Distance(init, _) => {
            use DistanceInit::*;
            let rh = t.value_rh;
            match *init {
                UpSlopeRandom | DownSlopeRandom => {
                    let want = if *init == UpSlopeRandom {
                        crate::sim::defs::SlopeType::Up
                    } else {
                        crate::sim::defs::SlopeType::Down
                    };
                    let arr: Vec<(f32, f32)> = race
                        .course
                        .slopes
                        .iter()
                        .filter(|s| s.slope_type == want)
                        .map(|s| (s.start_distance, clamp_window_hi(s.start_distance, s.end_distance)))
                        .collect();
                    if !arr.is_empty() {
                        ops.extend([INIT_OP_PICK_WINDOW, st, arr.len() as u32]);
                        for (lo, hi) in arr {
                            ops.extend([f(lo), f(hi)]);
                        }
                    }
                }
                FurlongRandom => {
                    let lo = rh as f32 * 200.0;
                    let hi = clamp_window_hi(lo, (rh + 1) as f32 * 200.0);
                    ops.extend([INIT_OP_WINDOW, st, f(lo), f(hi)]);
                }
                AllPhaseRandom => {
                    ops.extend([INIT_OP_PICK_WINDOW, st, 3]);
                    for ph in 0..3 {
                        let (lo, hi) = phase_window_bounds(race, ph);
                        ops.extend([f(lo), f(clamp_window_hi(lo, hi))]);
                    }
                }
                DistanceRateAfterRandom => {
                    let d = race.info.race_course_set.distance as f32;
                    let lo = rh as f32 / 100.0 * d;
                    let hi = clamp_window_hi(lo, d);
                    ops.extend([INIT_OP_WINDOW, st, f(lo), f(hi)]);
                }
                StraightRandom => {
                    if !race.course.straights.is_empty() {
                        ops.extend([INIT_OP_PICK_WINDOW, st, race.course.straights.len() as u32]);
                        for s in &race.course.straights {
                            ops.extend([f(s.start_distance), f(clamp_window_hi(s.start_distance, s.end_distance))]);
                        }
                    }
                }
                WhileInStraightRandom => {
                    if !race.course.straights.is_empty() {
                        ops.extend([INIT_OP_PICK_SPAN, st, race.course.straights.len() as u32]);
                        for s in &race.course.straights {
                            ops.extend([f(s.start_distance), f(s.end_distance)]);
                        }
                    }
                }
                LastStraightRandom => {
                    if let Some((fc_start, _)) = calc_final_corner_distance(race) {
                        if let Some(s) = race.course.straights.iter().rev().find(|s| s.start_distance >= fc_start) {
                            ops.extend([INIT_OP_WINDOW, st, f(s.start_distance), f(clamp_window_hi(s.start_distance, s.end_distance))]);
                        }
                    }
                }
                CornerRandom => {
                    if let Some((s, e)) = calc_corner_distance(race, rh) {
                        ops.extend([INIT_OP_WINDOW, st, f(s), f(clamp_window_hi(s, e))]);
                    }
                }
                FinalCornerRandom => {
                    if let Some((s, e)) = calc_final_corner_distance(race) {
                        ops.extend([INIT_OP_WINDOW, st, f(s), f(clamp_window_hi(s, e))]);
                    }
                }
                PhaseRandom => {
                    let (lo, hi) = phase_window_bounds(race, rh);
                    ops.extend([INIT_OP_WINDOW, st, f(lo), f(clamp_window_hi(lo, hi))]);
                }
                PhaseLaterHalfRandom => {
                    let (lo, hi) = phase_window_bounds(race, rh);
                    let mid = (hi - lo) * 0.5 + lo;
                    let max_start = hi - 10.0;
                    let hi_c = if mid > max_start { mid } else { max_start };
                    ops.extend([INIT_OP_WINDOW, st, f(mid), f(hi_c)]);
                }
                PhaseFirstHalfRandom => {
                    let (lo, hi) = phase_window_bounds(race, rh);
                    let max_start = ((hi - lo) * 0.5 + lo) - 10.0;
                    let hi_c = if lo > max_start { lo } else { max_start };
                    ops.extend([INIT_OP_WINDOW, st, f(lo), f(hi_c)]);
                }
            }
        }
        K::AllCornerRandom { .. } => {
            ops.extend([INIT_OP_ALL_CORNER, st, race.course.corners.len() as u32]);
            for c in &race.course.corners {
                ops.extend([f(c.start_distance), f(c.end_distance)]);
            }
        }
        _ => {}
    }
}

/// Builds the program and the state of the race as it stands.
pub fn pack_skills(race: &Race) -> SkillPack {
    build(race, true, true, false)
}

/// [`pack_skills`] without the labels (faster).
pub fn pack_skills_unlabeled(race: &Race) -> SkillPack {
    build(race, false, true, false)
}

/// [`pack_skills`] with explicit control over labels and live-slot layout (`allow_live`).
/// Disabling `allow_live` when no two lobbies share a base program avoids `LIVE_SLOT_WORDS` state bloat
/// and keeps `UMA_LIVE_SLOTS = false` (scalarized program reads).
pub fn pack_skills_opts(race: &Race, labels: bool, allow_live: bool) -> SkillPack {
    build(race, labels, allow_live, false)
}

/// Builds a pre-`tick::start` template `SkillPack` with the `PR_INIT` construct tape appended (`allow_live = false`).
pub fn pack_skills_for_init(race: &Race, labels: bool) -> SkillPack {
    build(race, labels, false, true)
}

fn build(race: &Race, labels: bool, allow_live: bool, emit_init: bool) -> SkillPack {
    let live_layout = allow_live && !emit_init && (0..race.horses.len()).any(|i| live_skill(race, i).is_some());
    let mut b = B {
        p: Vec::new(),
        s: Vec::new(),
        labels: labels.then(Vec::new),
        live: false,
        live_layout,
        zero_pd: 0,
        init_ops: emit_init.then(Vec::new),
    };
    let n = race.horses.len();
    let sp = &race.data.param.Skill;
    b.prog(PR_WORDS);
    b.zero_pd = b.prog(PD_WORDS);
    b.p[(b.zero_pd + PD_STATE) as usize] = NO_STATE;
    let (grade, race_id, dirt) = race_master(race);
    let cs = &race.info.race_course_set;
    let hooked = race.input.horses.iter().any(|h| !h.observed_skills.is_empty() || !h.muted_skills.is_empty());
    let (fc_mid, fc_end) = calc_final_corner_distance(race).map_or((0.0, 0.0), |(s, e)| ((e - s) * 0.5 + s, e));
    // Every skill's counters first, so that one read of the leading words of the state finds them in every lane.
    let mut counters = Vec::with_capacity(n);
    for i in 0..n {
        let mut at = Vec::with_capacity(race.horses[i].skill_manager.skills.len());
        for count in skill_counts(race, i) {
            let label = b.lab(format_args!("h{i} ({}) counters", count.skill_id));
            let c = b.state(&label, &["events", "spans"]);
            b.s[(c + SC_EVENTS) as usize] = count.events;
            b.s[(c + SC_SPANS) as usize] = count.spans;
            at.push(c);
        }
        counters.push(at);
    }
    for (k, v) in [
        (PR_HORSE_COUNT, n as u32),
        (PR_FLAGS, hooked as u32 | if live_layout { PR_FLAG_LIVE } else { 0 }),
        (PR_COUNTER_WORDS, b.s.len() as u32),
        (PR_CORNER_COUNT, race.course.corners.len() as u32),
        (PR_GRADE, grade as u32),
        (PR_RACE_ID, race_id as u32),
        (PR_TIME, race.info.time as u32),
        (PR_IS_DIRT_GRADE, dirt as u32),
        (PR_GROUND, cs.ground as u32),
        (PR_GROUND_CONDITION, race.info.ground_condition as u32),
        (PR_TURN, cs.turn as u32),
        (PR_WEATHER, race.info.weather as u32),
        (PR_SEASON, race.info.season as u32),
        (PR_TRACK_ID, cs.race_track_id as u32),
        (PR_FIELD_HORSE_NUM, race.field.horse_num as u32),
        (PR_CORNER_FROM, f(corner_from(race))),
        (PR_FINAL_CORNER_FROM, f(final_corner_from(race))),
        (PR_FINAL_CORNER_MID, f(fc_mid)),
        (PR_FINAL_CORNER_END, f(fc_end)),
    ] {
        b.p[k as usize] = v;
    }
    let (at, c) = b.table(&asc(&sp.AbiiltyValueUsageRandom1Array, |e| (e.AbilityValueCoef, e.Per as f32)));
    b.p[PR_RANDOM1 as usize] = at;
    b.p[PR_RANDOM1_COUNT as usize] = c;
    let (at, c) = b.table(&asc(&sp.AbiiltyValueUsageRandom2Array, |e| (e.AbilityValueCoef, e.Per as f32)));
    b.p[PR_RANDOM2 as usize] = at;
    b.p[PR_RANDOM2_COUNT as usize] = c;
    let heal = b.list("field heal_skill_horses", crate::gpu::layout::MAX_HORSES as usize);
    b.set_list(heal, race.field.heal_skill_horses.iter().map(|&h| h as u32));
    b.p[PR_HEAL_LIST as usize] = heal;
    let horses = b.prog(n as u32 * PH_WORDS);
    b.p[PR_HORSES as usize] = horses;
    let mut deferred = Vec::new();
    for i in 0..n {
        let h = &race.horses[i];
        let sm = &h.skill_manager;
        let ph = (horses + i as u32 * PH_WORDS) as usize;
        let ns = sm.skills.len();
        let hl = b.lab(format_args!("h{i}"));
        let used = b.list(&b.lab(format_args!("{hl} used_skill_ids")), ns);
        b.set_list(used, sm.used_skill_ids.iter().map(|&x| x as u32));
        let cached_list = race.field.prev_activated_skills.iter().find(|(j, _)| *j == i).map_or(&[][..], |(_, d)| &d[..]);
        let prev = b.list(&b.lab(format_args!("{hl} prev_activated_details")), (2 * ns).min(16).max(sm.prev_activated_details.len()));
        b.set_list(prev, sm.prev_activated_details.iter().map(|r| detail_code(r)));
        let act = b.list(&b.lab(format_args!("{hl} activate_skills")), (2 * ns).min(24).max(sm.activate_skills.len()));
        b.set_list(act, sm.activate_skills.iter().map(|r| detail_code(r)));
        let res = b.list(&b.lab(format_args!("{hl} reserved_skill_ids")), ns.min(8).max(sm.reserved_skill_ids.len()));
        b.set_list(res, sm.reserved_skill_ids.iter().map(|&x| x as u32));
        let cached = b.list(&b.lab(format_args!("{hl} field prev_activated_skills")), (2 * ns).min(16).max(cached_list.len()));
        for r in cached_list {
            assert_eq!(r.horse, i);
        }
        b.set_list(cached, cached_list.iter().map(detail_code));
        for r in sm.prev_activated_details.iter().chain(&sm.activate_skills) {
            assert_eq!(r.horse, i);
        }
        let hd = &h.horse_data;
        let rp = &hd.race_param;
        let team = race.field.teams.iter().find(|t| t.team_id == hd.team_id && hd.team_id != 0).map_or(&[][..], |t| &t.members[..]);
        let team_at = b.prog(team.len() as u32);
        for (k, &m) in team.iter().enumerate() {
            b.p[team_at as usize + k] = m as u32;
        }
        let skills = b.prog(ns as u32 * PS_WORDS);
        for (k, v) in [
            (PH_SKILL_COUNT, ns as u32),
            (PH_SKILLS, skills),
            (PH_USED_IDS, used),
            (PH_PREV_DETAILS, prev),
            (PH_ACTIVATE_DETAILS, act),
            (PH_RESERVED_IDS, res),
            (PH_CACHED_DETAILS, cached),
            (PH_TEAM_ID, hd.team_id as u32),
            (PH_CHARA_ID, hd.chara_id as u32),
            (PH_POST_NUMBER, hd.post_number as u32),
            (PH_POPULARITY, hd.popularity as u32),
            (PH_BASE_SPEED, f(rp.base_speed)),
            (PH_BASE_STAMINA, f(rp.base_stamina)),
            (PH_BASE_POW, f(rp.base_pow)),
            (PH_BASE_GUTS, f(rp.base_guts)),
            (PH_BASE_WIZ_SKILLS, f(crate::sim::physics::stats::base_wiz_for(h, crate::api::wiz_mechanic::SKILLS))),
            (PH_MOTIVATION, rp.motivation as u32),
            (PH_TEAM, team_at),
            (PH_TEAM_COUNT, team.len() as u32),
        ] {
            b.p[ph + k as usize] = v;
        }
        // Each skill's sleep word, in its priority list's block (the walk reads a block's words together).
        let mut sleep_at = vec![0u32; ns];
        for (priority, at_field, count_field, sleep_field) in
            [(1, PH_PRIO1, PH_PRIO1_COUNT, PH_PRIO1_SLEEP), (0, PH_PRIO0, PH_PRIO0_COUNT, PH_PRIO0_SLEEP)]
        {
            let list: Vec<u32> = (0..ns as u32).filter(|&s| sm.skills[s as usize].priority == priority).collect();
            let at = b.prog(list.len() as u32);
            b.p[at as usize..at as usize + list.len()].copy_from_slice(&list);
            b.p[ph + at_field as usize] = at;
            b.p[ph + count_field as usize] = list.len() as u32;
            let names: Vec<String> = if b.labels.is_some() {
                list.iter().map(|&s| format!("s{s} ({}) sleep_distance", sm.skills[s as usize].id)).chain([format!("prio{priority} min_sleep_distance")]).collect()
            } else {
                vec![String::new(); list.len() + 1]
            };
            let block = b.state(&hl, &names.iter().map(String::as_str).collect::<Vec<_>>());
            let mut min = f32::INFINITY;
            for (k, &s) in list.iter().enumerate() {
                let v = sleep_distance(race, &sm.skills[s as usize]);
                sleep_at[s as usize] = block + k as u32;
                b.s[(block + k as u32) as usize] = f(v);
                if v < min {
                    min = v;
                }
            }
            b.s[block as usize + list.len()] = f(min);
            b.p[ph + sleep_field as usize] = block;
        }
        let live = if b.live_layout { live_skill(race, i) } else { None };
        b.p[ph + PH_LIVE_SKILL as usize] = NO_LIVE_SKILL;
        for s in (0..ns).filter(|&s| Some(s) != live) {
            pack_skill(race, &mut b, i, s, skills + s as u32 * PS_WORDS, sleep_at[s], counters[i][s]);
        }
        if let Some(s) = live {
            deferred.push((i, s, ph, skills + s as u32 * PS_WORDS, sleep_at[s], counters[i][s]));
        }
    }
    // The live skills' records and state, each in a slot of LIVE_SLOT_WORDS after everything else, so that the
    // program and the state offsets it holds are the same whichever skill is live. A skill too large for its slot is
    // packed into the program like the others.
    for (i, s, ph, shared_ps, sleep, counter) in deferred {
        let (state_len, label_len) = (b.s.len(), b.labels.as_ref().map_or(0, Vec::len));
        b.live = true;
        let record = b.prog(PS_WORDS);
        pack_skill(race, &mut b, i, s, record, sleep, counter);
        b.live = false;
        if b.s.len() - state_len <= LIVE_SLOT_WORDS {
            b.s.resize(state_len + LIVE_SLOT_WORDS, 0);
            if let Some(l) = &mut b.labels {
                l.resize(state_len + LIVE_SLOT_WORDS, format!("h{i} live slot padding"));
            }
            b.p[ph + PH_LIVE_SKILL as usize] = s as u32;
            b.p[ph + PH_LIVE_PS as usize] = record;
        } else {
            b.s.truncate(state_len);
            if let Some(l) = &mut b.labels {
                l.truncate(label_len);
            }
            pack_skill(race, &mut b, i, s, shared_ps, sleep, counter);
        }
    }
    if let Some(mut ops) = b.init_ops.take() {
        // ai::create_ai -> TargetSpeed::new draws, in horse order after skill::create_skill.
        let p = &race.data.param;
        for (i, h) in race.horses.iter().enumerate() {
            let a = match h.horse_data.running_style {
                crate::sim::defs::RunningStyle::Nige => p.forceInMoveTargetSpeedAddRunningOut,
                crate::sim::defs::RunningStyle::Senko => p.forceInMoveTargetSpeedAddProceding,
                crate::sim::defs::RunningStyle::Sashi => p.forceInMoveTargetSpeedAddInsertion,
                crate::sim::defs::RunningStyle::Oikomi => p.forceInMoveTargetSpeedAddChasing,
                crate::sim::defs::RunningStyle::None => 0.0,
            };
            if !crate::sim::util::approximately(a, 0.0) {
                let lo = if a > 0.0 { 0.0 } else { -p.forceInMoveTargetSpeedAddRandomRange };
                let hi = if a > 0.0 { p.forceInMoveTargetSpeedAddRandomRange } else { 0.0 };
                ops.extend([INIT_OP_FORCE_IN_MOVE, i as u32, f(lo), f(hi), f(a)]);
            }
        }
        ops.push(INIT_OP_END);
        let init_at = b.prog(ops.len() as u32);
        b.p[init_at as usize..init_at as usize + ops.len()].copy_from_slice(&ops);
        b.p[PR_INIT as usize] = init_at;
    }
    b.p[PR_STATE_WORDS as usize] = b.s.len() as u32;
    SkillPack { program: b.p, state: b.s, labels: b.labels.unwrap_or_default() }
}

/// Packs skill `s` of horse `i`: its record at program offset `ps` (tagged with [`LIVE_TAG`] when the records go in
/// the lane's state), its details, terms, abilities and tables, and their state. `sleep` and `counter` are the state
/// offsets of its sleep distance and counters, laid out by the horse pass.
fn pack_skill(race: &Race, b: &mut B, i: usize, s: usize, ps: u32, sleep: u32, counter: u32) {
    let sm = &race.horses[i].skill_manager;
    let entry = &race.input.horses[i];
    let base = &sm.skills[s];
    let sp = &race.data.param.Skill;
    let tag_group1 = &sp.AbilityValueUsageTagGroup1Array;
    let hl = b.lab(format_args!("h{i}"));
    let m = &base.skill_master;
    let sl = b.lab(format_args!("{hl} s{s} ({})", base.id));
    let st = b.state(&sl, &["cd_wake_step", "is_activate_enable"]);
    let wake_step = if base.cd_wake_step != 0 {
        base.cd_wake_step
    } else if base.cool_down_time > 0.0 {
        race.step_count.saturating_add(crate::sim::race::cd_steps(base.cool_down_time))
    } else {
        0
    };
    b.s[st as usize] = wake_step;
    b.s[st as usize + 1] = base.is_activate_enable as u32;
    let own = sm.observed.as_ref().and_then(|o| o.own_rngs.get(s)).and_then(|r| r.as_ref());
    let own_rng = match own {
        Some(rng) => {
            let names: Vec<String> = if b.labels.is_some() {
                (0..crate::gpu::layout::RNG_WORDS).map(|k| format!("own_rng{k}")).collect()
            } else {
                vec![String::new(); crate::gpu::layout::RNG_WORDS as usize]
            };
            let at = b.state(&sl, &names.iter().map(String::as_str).collect::<Vec<_>>());
            b.s[at as usize..at as usize + names.len()].copy_from_slice(&rng.random.words());
            at
        }
        None => NO_OWN_RNG,
    };
    if own_rng != NO_OWN_RNG {
        if let Some(ops) = &mut b.init_ops {
            ops.extend([INIT_OP_STREAM_BEGIN, base.id as u32, own_rng]);
        }
    }
    let observation = (own.is_some() as u32 * OBS_OBSERVED)
        | (sm.is_silent(s) as u32 * OBS_SILENT)
        | (entry.muted_skills.contains(&base.id) as u32 * OBS_MUTED);
    let observation_word = if b.live_layout {
        let at = b.state(&sl, &["observation"]);
        b.s[at as usize] = observation;
        at
    } else {
        observation
    };
    let tags = tag_ids(m);
    let tags_at = b.prog(tags.len() as u32);
    for (k, &t) in tags.iter().enumerate() {
        b.pw(tags_at + k as u32, t as u32);
    }
    let specific = !tag_group1.is_empty() && tags.iter().any(|t| tag_group1.contains(t));
    let mut det_at = [0u32; 2];
    for (d, det) in base.details.iter().enumerate() {
        let has_pre = matches!(det.pre_trigger, SkillTriggerCollection::Collection { .. });
        let has_main = matches!(det.trigger, SkillTriggerCollection::Collection { .. });
        if d != 0 && !det.is_use_skill_detail_cool_down_time && !has_pre && !has_main {
            det_at[d] = b.zero_pd;
            continue;
        }
        let pd = b.prog(PD_WORDS);
        det_at[d] = pd;
        let dl = b.lab(format_args!("{sl} d{d}"));
        let need_full_ad = has_pre || det.is_use_skill_detail_cool_down_time || det.time.usage == 4;
        // The CPU's wakes, the sentinel as an index in the collection (NOW for an empty collection).
        let wake = |c: &SkillTriggerCollection| match *c {
            SkillTriggerCollection::Collection { start, wake, .. } => {
                (wake.phase, wake.distance, if wake.sentinel == NO_SENTINEL { NO_SENTINEL } else { wake.sentinel - start })
            }
            SkillTriggerCollection::Null => (i32::MIN, f32::NEG_INFINITY, NO_SENTINEL),
        };
        let (pre_wake, main_wake) = (wake(&det.pre_trigger), wake(&det.trigger));
        let ad = if need_full_ad {
            let ad = b.state(
                &dl,
                &[
                    "is_activated",
                    "left_time",
                    "main_wake_phase",
                    "main_wake_distance",
                    "main_wake_sentinel",
                    "need_pre",
                    "pre_wake_phase",
                    "pre_wake_distance",
                    "pre_wake_sentinel",
                    "cool_down_time",
                    "increment_count",
                    "additional_time",
                ],
            );
            for (k, v) in [
                (AD_IS_ACTIVATED, det.is_activated as u32),
                (AD_LEFT_TIME, f(det.left_time)),
                (AD_MAIN_WAKE_PHASE, main_wake.0 as u32),
                (AD_MAIN_WAKE_DISTANCE, f(main_wake.1)),
                (AD_MAIN_WAKE_SENTINEL, main_wake.2),
                (AD_NEED_PRE, det.is_need_pre_trigger_check as u32),
                (AD_PRE_WAKE_PHASE, pre_wake.0 as u32),
                (AD_PRE_WAKE_DISTANCE, f(pre_wake.1)),
                (AD_PRE_WAKE_SENTINEL, pre_wake.2),
                (AD_COOL_DOWN_TIME, if det.is_use_skill_detail_cool_down_time { f(det.cool_down_time) } else { 0 }),
                (AD_INCREMENT_COUNT, det.time.increment_count as u32),
                (AD_ADDITIONAL_TIME, f(det.time.additional_ability_time)),
            ] {
                b.s[(ad + k) as usize] = v;
            }
            ad
        } else {
            let ad = b.state(
                &dl,
                &["is_activated", "left_time", "main_wake_phase", "main_wake_distance", "main_wake_sentinel"],
            );
            for (k, v) in [
                (AD_IS_ACTIVATED, det.is_activated as u32),
                (AD_LEFT_TIME, f(det.left_time)),
                (AD_MAIN_WAKE_PHASE, main_wake.0 as u32),
                (AD_MAIN_WAKE_DISTANCE, f(main_wake.1)),
                (AD_MAIN_WAKE_SENTINEL, main_wake.2),
            ] {
                b.s[(ad + k) as usize] = v;
            }
            ad
        };
        let (pre_l, cond_l) = (b.lab(format_args!("{dl} pre")), b.lab(format_args!("{dl} cond")));
        let (pre, pre_n, pre_f) = pack_collection(race, i, b, &sm.triggers, &det.pre_trigger, &pre_l);
        let (main, main_n, main_f) = pack_collection(race, i, b, &sm.triggers, &det.trigger, &cond_l);
        let t = &det.time;
        let time_table: Vec<(f32, f32)> = match t.usage {
            2 => vec![
                (sp.AbilityTimeDiffDistanceTopCoefPerDistance, sp.AbilityTimeDiffDistanceTopCoefMin),
                (sp.AbilityTimeDiffDistanceTopCoefMax, 0.0),
            ],
            3 => asc(&sp.TimeRemainHpCoefAscArray, |e| (e.HpThreshold, e.Multiply)),
            7 => asc(&sp.TimeRemainHpCoefAscArray2, |e| (e.HpThreshold, e.Multiply)),
            5 => asc(&sp.BlockedSideMaxContinueTimePhaseMiddleRunAbilityTimeCoefAscArray1, |e| {
                (e.BlockedSideMaxContinueTimeThreshold as f32, e.Multiply)
            }),
            6 => asc(&sp.BlockedSideMaxContinueTimePhaseMiddleRunAbilityTimeCoefAscArray2, |e| {
                (e.BlockedSideMaxContinueTimeThreshold as f32, e.Multiply)
            }),
            4 => vec![(sp.OrderUpAddAbilityTimeMaxCount as f32, sp.OrderUpAddAbilityTime * t.ability_time_by_distance_rate)],
            _ => vec![],
        };
        let (tt, ttn) = b.table(&time_table);
        let ability_count = det.abilities.iter().flatten().count() as u32;
        let abilities = b.prog(ability_count * PA_WORDS);
        for (k, (a, ab)) in det.abilities.iter().enumerate().filter_map(|(a, slot)| slot.as_ref().map(|ab| (a, ab))).enumerate() {
            let pa = abilities + k as u32 * PA_WORDS;
            let al = b.lab(format_args!("{dl} a{a}"));
            let (aa_kind, aa_max, aa_count) = match ab.ability_additional_activate {
                SkillAbilityAdditionalActivate::Null => (0u32, 0, 0),
                SkillAbilityAdditionalActivate::OrderUp { additional_activate_max_count, additional_activate_count } => {
                    (1, additional_activate_max_count, additional_activate_count)
                }
                SkillAbilityAdditionalActivate::ActivateAnySkill { additional_activate_max_count, additional_activate_count } => {
                    (2, additional_activate_max_count, additional_activate_count)
                }
            };
            let need_full_aa = t.usage == 4 || aa_kind != 0;
            let aa = if need_full_aa {
                let aa = b.state(&al, &["value_on_activate", "additional_activate_count", "aa_count", "run_count"]);
                let run_names: Vec<String> = if b.labels.is_some() {
                    (0..MAX_RUNS).flat_map(|k| [format!("run{k} first"), format!("run{k} last")]).collect()
                } else {
                    vec![String::new(); 2 * MAX_RUNS as usize]
                };
                let runs = b.state(&al, &run_names.iter().map(String::as_str).collect::<Vec<_>>());
                assert_eq!(runs, aa + AA_RUNS);
                let id_runs = modifier_runs(&ab.modifiers);
                assert!(id_runs.len() <= MAX_RUNS as usize, "more modifier id runs than the GPU keeps");
                for (k, v) in [
                    (AA_VALUE_ON_ACTIVATE, f(ab.ability_value_on_activate)),
                    (AA_ADDITIONAL_ACTIVATE_COUNT, ab.additional_activate_count as u32),
                    (AA_AA_COUNT, aa_count as u32),
                    (AA_RUN_COUNT, id_runs.len() as u32),
                ] {
                    b.s[(aa + k) as usize] = v;
                }
                for (k, &(lo, hi)) in id_runs.iter().enumerate() {
                    b.s[(aa + AA_RUNS) as usize + 2 * k] = lo;
                    b.s[(aa + AA_RUNS) as usize + 2 * k + 1] = hi;
                }
                aa
            } else {
                let aa = b.state(&al, &["value_on_activate"]);
                b.s[(aa + AA_VALUE_ON_ACTIVATE) as usize] = f(ab.ability_value_on_activate);
                aa
            };
            let c = &ab.ability_value_with_usage;
            let (fixed, is_fixed, table) = value_tables(race, i, c);
            let (vt, vtn) = b.table(&table);
            let meta = field(ab.ability_type, 8, "ability type")
                | field(c.usage, 8, "ability value usage") << 8
                | field(ab.target.target_type, 8, "target type") << 16
                | PAF_FIXED * is_fixed as u32
                | PAF_DEBUFF * ab.target.is_debuff as u32
                | aa_kind << 26
                | PAF_AA_TYPE * (ab.additional_activate_type != 0) as u32;
            for (k, v) in [
                (PA_META, meta),
                (PA_BASE, f(c.ability_value_base)),
                (PA_FIXED_VALUE, f(fixed)),
                (PA_TABLE, vt),
                (PA_COUNTS, field(vtn as i32, 16, "ability value table size") | field(aa_max, 16, "additional activations") << 16),
                (PA_TARGET_VALUE, ab.target.value_rh as u32),
                (PA_STATE, aa),
            ] {
                b.pw(pa + k, v);
            }
            assert_eq!(ab.target.owner, i);
        }
        let flags = pre_f
            | main_f << 3
            | field(t.usage, 8, "ability time usage") << 8
            | PDF_TIME_INFINITE * det.is_time_infinite as u32
            | PDF_STATIC_INFINITE * det.is_static_infinite as u32
            | PDF_NOT_ACTIVATE_SKILL * det.is_not_activate_skill as u32
            | PDF_OWN_COOL_DOWN * det.is_use_skill_detail_cool_down_time as u32
            | PDF_EMPTY_ABILITY * (ability_count as usize != det.abilities.len()) as u32;
        let counts = field(pre_n as i32, 8, "precondition terms")
            | field(main_n as i32, 8, "condition terms") << 8
            | field(ability_count as i32, 8, "abilities") << 16
            | field(ttn as i32, 8, "ability time table size") << 24;
        for (k, v) in [
            (PD_FLAGS, flags),
            (PD_COUNTS, counts),
            (PD_DEFAULT_COOL_DOWN_TIME, f(det.default_cool_down_time)),
            (PD_DEFAULT_CD_STEPS, det.default_cd_steps),
            (PD_TIME_BASE, f(t.ability_time_base)),
            (PD_PRE, pre),
            (PD_MAIN, main),
            (PD_ABILITIES, abilities),
            (PD_TIME_TABLE, tt),
            (PD_STATE, ad),
        ] {
            b.pw(pd + k, v);
        }
    }
    if own_rng != NO_OWN_RNG {
        if let Some(ops) = &mut b.init_ops {
            ops.push(INIT_OP_STREAM_END);
        }
    }
    let ps_meta = field(m.rarity, 8, "rarity")
        | PSF_GENERAL * (m.is_general_skill == 1) as u32
        | PSF_TIME_MINUS_ONE * (m.details[0].float_ability_time == -1) as u32
        | PSF_SPECIFIC * specific as u32
        | PSF_ACTIVATE_LOT * (m.activate_lot == 1) as u32
        | field(tags.len() as i32, 16, "tags") << 16;
    for (k, v) in [
        (PS_ID, base.id as u32),
        (PS_META, ps_meta),
        (PS_TAGS, tags_at),
        (PS_DETAIL0, det_at[0]),
        (PS_DETAIL1, det_at[1]),
        (PS_STATE, st),
        (PS_SLEEP, sleep),
        (PS_OBSERVATION, observation_word),
        (PS_OWN_RNG, own_rng),
        (PS_COUNTERS, counter),
    ] {
        b.pw(ps + k, v);
    }
}

/// The skill of horse `i` whose records go in the lane's state (`PH_LIVE_SKILL`): its last observed skill that is not
/// silent, the one a skill trial adds. None when it has none.
fn live_skill(race: &Race, i: usize) -> Option<usize> {
    let sm = &race.horses[i].skill_manager;
    let observed = |s: usize| sm.observed.as_ref().and_then(|o| o.own_rngs.get(s)).is_some_and(Option::is_some);
    (0..sm.skills.len()).rev().find(|&s| observed(s) && !sm.is_silent(s))
}

/// Each skill of horse `i`, in its order, with its skill events and effect spans from the race's recording.
pub fn skill_counts(race: &Race, i: usize) -> Vec<crate::gpu::simulate::SkillCount> {
    let horse_index = race.horses[i].horse_data.horse_index as usize;
    let rec = &race.recorder;
    let skills = &race.horses[i].skill_manager.skills;
    skills
        .iter()
        .map(|base| {
            let is_event = |e: &&crate::api::Event| {
                e.kind == crate::api::event_kind::SKILL && e.params[0] as usize == horse_index && e.params[1] == base.id
            };
            crate::gpu::simulate::SkillCount {
                skill_id: base.id,
                events: rec.events.iter().filter(is_event).count() as u32,
                spans: rec.skill_spans.iter().filter(|p| p.horse == horse_index && p.skill_id == base.id).count() as u32,
            }
        })
        .collect()
}

/// The distance below which the skill is dormant (`skill_state.glsl` skill_sleep_distance, which this must match
/// bit for bit): the GPU's dormancy test on the skill without the sentinels, with each wake (phase p, distance d) as
/// one distance, max(the start of phase p, d). A horse's phase is that of its distance before its last move, so a
/// distance below the start of phase p means a phase below p. -inf: not dormant (a cooldown running, an active
/// detail, a detail with its own cooldown); +inf: not enabled.
pub fn sleep_distance(race: &Race, base: &crate::sim::skill::SkillBase) -> f32 {
    let pd = &race.info.phase_distances;
    let phase_start = |p: i32| -> f32 {
        if p <= 0 {
            return f32::NEG_INFINITY;
        }
        if p > 4 {
            return f32::INFINITY;
        }
        let mut t = pd.phase_middle_start_distance;
        for (from, x) in [(2, pd.phase_end_start_distance), (3, pd.phase_last_start_distance), (4, pd.course_distance)] {
            if p >= from && x > t {
                t = x;
            }
        }
        t
    };
    let is_coll = |c: &SkillTriggerCollection| matches!(c, SkillTriggerCollection::Collection { .. });
    let [d0, d1] = &base.details;
    let live1 = d1.is_use_skill_detail_cool_down_time || is_coll(&d1.pre_trigger) || is_coll(&d1.trigger);
    let own0 = d0.is_use_skill_detail_cool_down_time;
    let own1 = live1 && d1.is_use_skill_detail_cool_down_time;
    if own0 || own1 {
        return f32::NEG_INFINITY;
    }
    let act0 = d0.is_activated;
    let act1 = live1 && d1.is_activated;
    if act0 || act1 {
        let needs0 = act0 && !d0.is_static_infinite;
        let needs1 = act1 && !d1.is_static_infinite;
        return if needs0 || needs1 { f32::NEG_INFINITY } else { f32::INFINITY };
    }
    let wake_step = if base.cd_wake_step != 0 {
        base.cd_wake_step
    } else if base.cool_down_time > 0.0 {
        race.step_count.saturating_add(crate::sim::race::cd_steps(base.cool_down_time))
    } else {
        0
    };
    if wake_step == u32::MAX {
        return f32::INFINITY;
    }
    if wake_step != 0 && race.step_count < wake_step {
        return f32::NEG_INFINITY;
    }
    if !base.is_activate_enable {
        return f32::INFINITY;
    }
    let mut sleep = f32::INFINITY;
    for (d, det) in [d0, d1].into_iter().enumerate() {
        if d == 1 && !live1 {
            continue;
        }
        let next = if is_coll(&det.pre_trigger) && det.is_need_pre_trigger_check { &det.pre_trigger } else { &det.trigger };
        let SkillTriggerCollection::Collection { wake, .. } = next else { continue };
        let s = phase_start(wake.phase);
        let t = if s > wake.distance { s } else { wake.distance };
        let t = if t > f32::NEG_INFINITY { t } else { f32::NEG_INFINITY };
        if t < sleep {
            sleep = t;
        }
    }
    sleep
}

/// An ability's modifier handles as runs of consecutive ids (lo words).
fn modifier_runs(handles: &[ModifierHandle]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for m in handles {
        assert!(m.id < 1 << 32, "modifier ids past 2^32");
        let id = m.id as u32;
        match runs.last_mut() {
            Some((_, hi)) if *hi + 1 == id => *hi = id,
            _ => runs.push((id, id)),
        }
    }
    runs
}

/// (value fixed at construction, whether it is, threshold table of the usage read per activation).
fn value_tables(race: &Race, owner: usize, c: &value::AbilityValue) -> (f32, bool, Vec<(f32, f32)>) {
    let p = &race.data.param.Skill;
    let h = &race.horses[owner];
    let base = c.ability_value_base;
    let lookup = |arr: &[(f32, f32)], x: f32| arr.iter().find(|e| x < e.0).map_or(1.0, |e| e.1);
    let members = |team: i32| race.field.teams.iter().find(|t| t.team_id == team).map_or(&[][..], |t| &t.members[..]);
    match c.usage {
        2 => {
            let sm = &h.skill_manager;
            let mut n = (0..sm.skills.len()).filter(|&s| !sm.is_silent(s)).count() as i32 - 1;
            if n <= 0 {
                n = 0;
            }
            let m = n as f32 * 0.01 + 1.0;
            (if 1.2 > m { m } else { 1.2 } * base, true, vec![])
        }
        3..=7 => {
            let team = h.horse_data.team_id;
            let own = [owner];
            let ms = if team == 0 { &own[..] } else { members(team) };
            let mut sum = 0.0f32;
            for &m in ms {
                let rp = &race.horses[m].horse_data.race_param;
                sum = sum + match c.usage {
                    3 => rp.base_speed,
                    4 => rp.base_stamina,
                    5 => rp.base_pow,
                    6 => rp.base_guts,
                    _ => rp.base_wiz,
                };
            }
            (lookup(&asc(&p.TeamTotalStatusCoefAscArray, |e| (e.StatusThreshold, e.Multiply)), sum) * base, true, vec![])
        }
        13 => {
            let t = asc(&p.MaximumRawStatusCoefAscArray, |e| (e.BaseStatusThreshold, e.Multiply));
            (lookup(&t, c.maximum_raw_status as f32) * base, true, vec![])
        }
        17 => {
            let team = h.horse_data.team_id;
            let m = if team == 0 {
                1.0
            } else {
                let n = members(team).len() as i32;
                if n < 1 { 1.0 } else { 1.0 / n as f32 }
            };
            (m * base, true, vec![])
        }
        18 => {
            let t = asc(&p.BaseWizCoefAscArray, |e| (e.BaseStatusThreshold, e.Multiply));
            (lookup(&t, crate::sim::physics::stats::base_wiz_for(h, crate::api::wiz_mechanic::SKILLS)) * base, true, vec![])
        }
        8 | 9 | 15 | 16 => (0.0, false, vec![]),
        11 => (0.0, false, asc(&p.OrderUpCornerPhaseEndAfterCoefAscArray, |e| (e.OrderChangeCountThreshold as f32, e.Multiply))),
        14 => (
            0.0,
            false,
            asc(&p.ActivateSpecificTagGroupSkillCountCoefAscArray, |e| (e.ActivateSpecificTagGroupSkillCountThreshold as f32, e.Multiply)),
        ),
        // The add values, level-scaled; fixed_value: the add when no threshold matches.
        19 => {
            let lv = |add: f32| value::apply_level_to_value(race.data, c.level, c.ability_type, add, c.level_usage);
            let t = p.DistanceDiffTopCoefAscArray.iter().map(|e| (e.DistanceDiffTopThreshold as f32, lv(e.AddValue as f32 * 0.0001))).collect();
            (lv(0.0), false, t)
        }
        20 => (0.0, false, asc(&p.BlockedSideMaxContinueTimePhaseMiddleRunAbilityValueCoefAscArray1, |e| (e.BlockedSideMaxContinueTimeThreshold as f32, e.Multiply))),
        21 => (0.0, false, asc(&p.BlockedSideMaxContinueTimePhaseMiddleRunAbilityValueCoefAscArray2, |e| (e.BlockedSideMaxContinueTimeThreshold as f32, e.Multiply))),
        22 => (0.0, false, asc(&p.SpeedAbilityValueCoefAscArray1, |e| (e.SpeedThreshold as f32, e.Multiply))),
        23 => (0.0, false, asc(&p.SpeedAbilityValueCoefAscArray2, |e| (e.SpeedThreshold as f32, e.Multiply))),
        // Direct, career win count, fan count, unknown.
        _ => (c.ability_value, true, vec![]),
    }
}
