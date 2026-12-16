// The GPU race state: every field a ported stage reads or writes. Plain data only, because build.rs `include!`s this
// file to generate shaders' race_state.glsl and the plane constants in `gpu::layout` from the same list.
//
// Storage:
// * Scope::Race / Scope::Horse: mutable per-lane u32 planes (`lanes` words long, lane fastest), ordered HOT-FIRST so
//   the active per-tick working set stays packed at the front of the buffer inside L3 Infinity Cache.
// * Scope::HorseFlag: mutable per-horse booleans automatically bit-packed into 32-bit flag planes at the very front
//   of the hot horse section (saves ~600 planes and coalesces ~36 boolean loads into 1-2 u32 loads per horse).
// * Scope::LobbyRace / Scope::LobbyHorse: immutable per-lobby constants in a shared read-only LobbyData buffer
//   (binding 5, ~6.2 KB per lobby, deduplicated across all seeds of a lobby and broadcast via SGPRs on RDNA3).
// * Scope::Param: era-global race_paramdefine constants (binding 1, read with p_<name>([k])).
//
// To add a field: append it here, write it in gpu::pack, then use it in GLSL. LaneState::missing catches gaps.

#[allow(dead_code)]
pub const MAX_HORSES: u32 = 18;

/// Per-lane working memory after the state planes (GLSL `scr_get` / `scr_set`): arrays a kernel would otherwise keep
/// in registers. Never packed, read back or compared; a kernel leaves nothing there for another.
#[allow(dead_code)]
pub const SCRATCH_PLANES: u32 = 512;

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    I32,
    U32,
    Bool,
    F64,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Race,
    Horse,
    HorseFlag,
    LobbyRace,
    LobbyHorse,
    Param,
}

#[allow(dead_code)]
pub struct FieldSpec {
    pub scope: Scope,
    pub name: &'static str,
    pub kind: Kind,
    pub len: u32,
}

const fn race(name: &'static str, kind: Kind, len: u32) -> FieldSpec {
    FieldSpec { scope: Scope::Race, name, kind, len }
}
const fn horse(name: &'static str, kind: Kind, len: u32) -> FieldSpec {
    FieldSpec { scope: Scope::Horse, name, kind, len }
}
const fn horse_flag(name: &'static str) -> FieldSpec {
    FieldSpec { scope: Scope::HorseFlag, name, kind: Kind::Bool, len: 1 }
}
const fn lobby_race(name: &'static str, kind: Kind, len: u32) -> FieldSpec {
    FieldSpec { scope: Scope::LobbyRace, name, kind, len }
}
const fn lobby_horse(name: &'static str, kind: Kind, len: u32) -> FieldSpec {
    FieldSpec { scope: Scope::LobbyHorse, name, kind, len }
}
const fn param(name: &'static str, kind: Kind, len: u32) -> FieldSpec {
    FieldSpec { scope: Scope::Param, name, kind, len }
}

/// Capacity of Skill.BehindNearParamArray (1 entry in the current data).
#[allow(dead_code)]
pub const MAX_BEHIND_NEAR_PARAMS: u32 = 4;
/// Capacity of a horse's modifier pool (active skill modifiers; 14 at most in 963 replays). A kernel that would
/// exceed it sets gpu_fault.
#[allow(dead_code)]
pub const MAX_MODIFIERS: u32 = 24;
/// Capacity of the one-time modifier list (CurrentSpeedWithNaturalDeceleration only).
#[allow(dead_code)]
pub const MAX_ONE_TIME_MODIFIERS: u32 = 8;
/// The race RNG (rng::NetRandom): seed array 0..56, inext, inextp, draw count low / high word.
#[allow(dead_code)]
pub const RNG_WORDS: u32 = 60;
/// Sections of a horse's base target speed table (speed::BaseTargetSpeeds).
#[allow(dead_code)]
pub const BTS_SECTIONS: u32 = 24;
/// Position-keep strategies, indexed by PositionKeepMode (0 Null .. 5 PaceUpEx).
#[allow(dead_code)]
pub const PK_STRATEGIES: u32 = 6;
/// Order-in / order-out condition types (10% ..= 90%).
#[allow(dead_code)]
pub const ORDER_IN_OUT_TYPES: u32 = 9;

#[allow(dead_code)]
#[rustfmt::skip]
pub const FIELDS: &[FieldSpec] = &[
    // =========================================================================
    // HOT RACE STATE (touched every tick — packed at planes 0..~220 for L3!)
    // =========================================================================
    race("race_done", Kind::Bool, 1),
    race("gpu_fault", Kind::U32, 1),
    race("lobby_base", Kind::U32, 1),
    race("course_base", Kind::U32, 1),
    race("skill_base", Kind::U32, 1),
    race("step_count", Kind::U32, 1),
    race("accumulate_time", Kind::F32, 1),
    race("frame_all_finished", Kind::Bool, 1),
    race("distance_diff_max", Kind::F32, 1),
    race("sv_straight_last", Kind::U32, 1),
    // field.standings & scan_view
    race("order_horse", Kind::I32, MAX_HORSES),
    race("order_distance", Kind::F32, MAX_HORSES),
    race("sv_distance", Kind::F32, MAX_HORSES),
    race("sv_lane", Kind::F32, MAX_HORSES),
    race("sv_last_speed", Kind::F32, MAX_HORSES),
    // Running style & pacemaker (updated every frame in EndOfFrame / Field)
    race("style_len", Kind::I32, 5),
    race("style_top_horse", Kind::I32, 5),
    race("style_last_horse", Kind::I32, 5),
    race("style_horse", Kind::I32, 5 * MAX_HORSES),
    race("rushed_len", Kind::I32, 1),
    race("style_rushed_len", Kind::I32, 5),
    race("pm_horse", Kind::I32, 1),
    race("pm_section", Kind::I32, 1),
    race("pm_section_pick", Kind::I32, 1),
    race("pm_not_most_forward_count", Kind::I32, 1),
    race("pm_overriding", Kind::Bool, 1),
    race("compete_top_start_count", Kind::I32, 2),

    // =========================================================================
    // BIT-PACKED PER-HORSE BOOLEANS (2 u32 planes per horse = 36 planes total!)
    // =========================================================================
    // Hot flags (word 0, bits 0..31)
    horse_flag("is_finished"),
    horse_flag("is_straight"),
    horse_flag("is_final_corner"),
    horse_flag("is_start_dash"),
    horse_flag("is_temptation"),
    horse_flag("is_hp_empty_on_race"),
    horse_flag("is_around_horse_initialized"),
    horse_flag("is_surround_out"),
    horse_flag("is_surround_ahead"),
    horse_flag("is_surround_behind"),
    horse_flag("is_compete_top"),
    horse_flag("is_compete_fight"),
    horse_flag("ocu_changed"),
    horse_flag("ocd_changed"),
    horse_flag("lp_force_check"),
    horse_flag("agl_force_check"),
    horse_flag("is_empty_in_move"),
    horse_flag("is_last_spurt_prev"),
    horse_flag("down_slope_mode"),
    horse_flag("req_calc_ls"),
    horse_flag("ls_by_distance_requested"),
    horse_flag("force_in_move"),
    horse_flag("bts_initialized"),
    horse_flag("pk_force_speed_up"),
    horse_flag("pk_temptation_prev"),
    horse_flag("tm_skill_end_enable"),
    horse_flag("tm_start_enable"),
    horse_flag("lp_extra_checked"),
    horse_flag("lp_use_extra"),
    horse_flag("cp_active"),
    horse_flag("cp_temptation_prev"),
    horse_flag("cp_released"),
    // Warm/cold flags (word 1, bits 0..4)
    horse_flag("positioning_ahead"),
    horse_flag("rushed_open"),
    horse_flag("is_good_start"),
    horse_flag("is_bad_start"),
    horse_flag("is_complete_first_update"),

    // =========================================================================
    // HOT HORSE STATE (touched every tick by pre_update / skills / update_horses / field / post / order)
    // =========================================================================
    horse("distance", Kind::F32, 1),
    horse("prev_distance", Kind::F32, 1),
    horse("lane_distance", Kind::F32, 1),
    horse("prev_lane_distance", Kind::F32, 1),
    horse("lane_distance_max", Kind::F32, 1),
    horse("lane_distance_min", Kind::F32, 1),
    horse("lane_distance_per_in_all_horses", Kind::F32, 1),
    horse("last_speed", Kind::F32, 1),
    horse("last_self_speed", Kind::F32, 1),
    horse("target_speed", Kind::F32, 1),
    horse("calc_target_speed", Kind::F32, 1),
    horse("min_speed", Kind::F32, 1),
    horse("move_distance", Kind::F32, 1),
    horse("lane_move_speed", Kind::F32, 1),
    horse("last_lane_move_speed", Kind::F32, 1),
    horse("move_lane_continue_time", Kind::F32, 1),
    horse("move_lane_dir", Kind::I32, 1),
    horse("target_lane", Kind::F32, 1),
    horse("lp_target_lane", Kind::F32, 1),
    horse("hp", Kind::F32, 1),
    horse("cur_order", Kind::I32, 1),
    horse("prev_order", Kind::I32, 1),
    horse("phase", Kind::I32, 1),
    horse("cur_corner", Kind::I32, 1),
    horse("corner_end_distance", Kind::F32, 1),
    horse("slope_type", Kind::I32, 1),
    horse("slope_per", Kind::F32, 1),
    horse("slope_end_distance", Kind::F32, 1),
    horse("last_event", Kind::I32, 1),
    horse("prev_elapsed_time", Kind::F32, 1),
    horse("delay_time", Kind::F32, 1),
    horse("running_style_ex", Kind::I32, 1),
    horse("position", Kind::F32, 3),
    // Around / visibility / blocks (bitmasks replace 648 planes!)
    horse("near_mask", Kind::U32, 1),
    horse("visible_mask", Kind::U32, 1),
    horse("ar_back", Kind::U32, 1),
    horse("ar_others", Kind::U32, 1),
    horse("block_horse", Kind::I32, 1),
    horse("block_horse_in", Kind::I32, 1),
    horse("block_horse_out", Kind::I32, 1),
    horse("in_lane_space", Kind::F32, 1),
    horse("out_lane_space", Kind::F32, 1),
    horse("cf_near_len", Kind::I32, 1),
    // Modifier fast-skip headers
    horse("mod_count", Kind::I32, 1),
    horse("mod_mask", Kind::U32, 1),
    horse("timed_mod_mask", Kind::U32, 1),
    horse("timed_mod_count", Kind::I32, 1),
    horse("otm_count", Kind::I32, 1),
    // Position-keep / conserve-power / overtake / timers touched per tick
    horse("pk_cur", Kind::I32, 1),
    horse("pk_style", Kind::I32, 1),
    horse("pk_cool_down", Kind::F32, 1),
    horse("pk_check_interval", Kind::F32, 1),
    horse("conserved_power", Kind::F32, 1),
    horse("conserve_activity_coef", Kind::F32, 1),
    horse("cp_cool_down", Kind::F32, 1),
    horse("cp_bank_timer", Kind::F32, 1),
    horse("ot_count", Kind::I32, 1),
    horse("ot_mask", Kind::U32, 1),
    horse("ot_cool_down", Kind::F32, 1),
    horse("in_front_near_time", Kind::F32, 1),
    horse("in_front_near_lane_time", Kind::F32, 1),
    horse("behind_near_time", Kind::F32, 1),
    horse("behind_near_lane_time", Kind::F32, 1),
    horse("behind_near_lane_times", Kind::F32, MAX_BEHIND_NEAR_PARAMS),
    horse("block_front_continue_time", Kind::F32, 1),
    horse("block_front_accumulate_time", Kind::F32, 1),
    horse("block_side_continue_time", Kind::F32, 1),
    horse("block_front_hp_empty_time", Kind::F32, 1),
    horse("block_side_max_by_phase", Kind::F32, 4),
    horse("near_around_time", Kind::F32, 1),
    horse("overtake_target_time", Kind::F32, 1),
    horse("no_order_up_time", Kind::F32, 1),
    horse("no_order_down_time", Kind::F32, 1),
    horse("last_order_time", Kind::F32, 1),
    horse("order_in_out_mask", Kind::U32, 1),
    horse("down_slope_check_sec", Kind::F32, 1),
    horse("tm_start_section", Kind::I32, 1),
    horse("active_lane_planner", Kind::I32, 1),
    horse("force_in_move_add", Kind::F32, 1),
    horse("ls_start_distance", Kind::F32, 1),
    horse("ls_calc_result", Kind::I32, 1),
    horse("ls_calc_count", Kind::I32, 1),
    horse("ls_target_speed", Kind::F32, 1),
    horse("compete_top_count", Kind::I32, 1),
    horse("compete_top_group", Kind::I32, 1),
    horse("compete_top_remain_time", Kind::F32, 1),
    horse("compete_fight_count", Kind::I32, 1),
    horse("compete_fight_group", Kind::I32, 1),
    horse("cur_straight_front_type", Kind::I32, 1),
    horse("ground_type", Kind::I32, 1),
    horse("cur_straight_type_number", Kind::I32, 1),

    // =========================================================================
    // COLD RACE & HORSE STATE (rarely touched: RNG, modifiers, finish, rushed, counters, HxH tables)
    // =========================================================================
    race("rng", Kind::U32, RNG_WORDS),
    race("next_modifier_id", Kind::U32, 2),
    race("is_finish_order_calculated", Kind::Bool, 1),
    race("is_defeat_checked", Kind::Bool, 1),
    race("finish_order_horse", Kind::I32, MAX_HORSES),
    race("finish_time_clamp_low", Kind::F32, 1),
    race("finish_time_clamp_high", Kind::F32, 1),
    race("rushed_horse", Kind::I32, MAX_HORSES),
    race("style_rushed_horse", Kind::I32, 5 * MAX_HORSES),

    // Cold horse scalars
    horse("positioning_entered", Kind::I32, 1),
    horse("positioning_bits", Kind::U32, 1),
    horse("rushed_start", Kind::F32, 1),
    horse("rushed_seconds", Kind::F32, 1),
    horse("after_goal_time", Kind::F32, 1),
    horse("finish_time_raw", Kind::F32, 1),
    horse("finish_time_scaled", Kind::F32, 1),
    horse("finish_time_for_order", Kind::F64, 1),
    horse("finish_order", Kind::I32, 1),
    horse("finish_time_diff_from_prev", Kind::F32, 1),
    horse("defeat", Kind::I32, 1),
    horse("guts_order", Kind::I32, 1),
    horse("temptation_count", Kind::I32, 1),
    horse("last_spurt_order", Kind::I32, 1),
    horse("final_corner_end_order", Kind::I32, 1),
    horse("last_straight_order", Kind::I32, 1),
    horse("position_keep_count", Kind::I32, 1),
    horse("lp_last_move_out_start", Kind::F32, 1),
    horse("lp_extra_lane", Kind::F32, 1),
    horse("cp_accel", Kind::F32, 1),
    horse("cp_remain_time", Kind::F32, 1),
    horse("tm_end_check_sec", Kind::F32, 1),
    horse("tm_force_end_sec", Kind::F32, 1),
    horse("tm_skill_end_time", Kind::F32, 1),
    horse("tm_mode", Kind::I32, 1),
    horse("act_count_by_phase", Kind::I32, 4),
    horse("act_count_by_distance", Kind::I32, 2),
    horse("act_heal_count", Kind::I32, 1),
    horse("act_tag_group_count", Kind::I32, 1),
    horse("ocu_phase_start", Kind::I32, 1),
    horse("ocu_phase_middle", Kind::I32, 1),
    horse("ocu_phase_end_after", Kind::I32, 1),
    horse("ocu_corner", Kind::I32, 1),
    horse("ocu_corner_phase_end_after", Kind::I32, 1),
    horse("ocu_last_spurt", Kind::I32, 1),
    horse("ocu_distance1", Kind::I32, 1),
    horse("ocu_final_corner_after", Kind::I32, 1),
    horse("ocd_phase_start", Kind::I32, 1),
    horse("ocd_phase_middle", Kind::I32, 1),
    horse("ocd_phase_end_after", Kind::I32, 1),
    horse("ocd_corner", Kind::I32, 1),
    horse("ocd_corner_phase_end_after", Kind::I32, 1),
    horse("ocd_last_spurt", Kind::I32, 1),
    horse("ocd_distance1", Kind::I32, 1),
    horse("ocd_final_corner_after", Kind::I32, 1),
    horse("pk_end_distance", Kind::F32, PK_STRATEGIES),
    horse("pk_mult", Kind::F32, PK_STRATEGIES),
    horse("pk_ps_min", Kind::F32, 3),
    horse("pk_ps_max", Kind::F32, 3),
    horse("pk_ps_target", Kind::F32, 3),

    // Cold large per-horse arrays (never touched unless active/section change/final straight)
    horse("bts_random", Kind::F32, BTS_SECTIONS),
    // Packed u16 pair: low 16 = ocu_expire_step, high 16 = ocd_expire_step.
    horse("oc_expire_step", Kind::U32, MAX_HORSES),
    horse("ot_targets", Kind::I32, MAX_HORSES),
    horse("cf_near", Kind::I32, MAX_HORSES),
    horse("ar_cf_time", Kind::F32, MAX_HORSES),
    // Modifier pool: mod_pf = (param & 0xff) | (flags << 8). mod_id_hi / otm_id_* dropped (always 0 / unread).
    horse("mod_pf", Kind::U32, MAX_MODIFIERS),
    horse("mod_time", Kind::F32, MAX_MODIFIERS),
    horse("mod_value", Kind::F32, MAX_MODIFIERS),
    horse("mod_id_lo", Kind::U32, MAX_MODIFIERS),
    horse("otm_flags", Kind::U32, MAX_ONE_TIME_MODIFIERS),
    horse("otm_time", Kind::F32, MAX_ONE_TIME_MODIFIERS),
    horse("otm_value", Kind::F32, MAX_ONE_TIME_MODIFIERS),

    // =========================================================================
    // SHARED READ-ONLY LOBBY DATA (binding 5, ~6.2 KB/lobby, SGPR-scalarized!)
    // =========================================================================
    lobby_race("num_horses", Kind::I32, 1),
    lobby_race("num_race_horses", Kind::I32, 1),
    lobby_race("last_order", Kind::I32, 1),
    lobby_race("finish_time_min", Kind::F32, 1),
    lobby_race("finish_time_max", Kind::F32, 1),
    lobby_race("style_count", Kind::I32, 5),
    lobby_race("most_forward_running_style", Kind::I32, 1),
    lobby_race("course_section_distance", Kind::F32, 1),
    lobby_race("occ_cd_steps", Kind::U32, 1),
    lobby_race("sec_thresh", Kind::F32, BTS_SECTIONS),
    lobby_race("world_per_metre", Kind::F32, 1),
    lobby_race("base_speed", Kind::F32, 1),
    lobby_race("phase_middle_start", Kind::F32, 1),
    lobby_race("phase_end_start", Kind::F32, 1),
    lobby_race("phase_last_start", Kind::F32, 1),
    lobby_race("phase_course_distance", Kind::F32, 1),
    lobby_race("course_distance", Kind::I32, 1),
    lobby_race("course_distance_type", Kind::I32, 1),
    lobby_race("info_lane_distance_max", Kind::F32, 1),
    lobby_race("first_move_lane_point", Kind::F32, 1),
    lobby_race("pre_2026_07", Kind::Bool, 1),
    lobby_race("is_story", Kind::Bool, 1),

    lobby_horse("track_positioning", Kind::Bool, 1),
    lobby_horse("running_style", Kind::I32, 1),
    lobby_horse("motivation", Kind::I32, 1),
    lobby_horse("active_proper_distance", Kind::I32, 1),
    lobby_horse("active_proper_ground_type", Kind::I32, 1),
    lobby_horse("skill_count", Kind::I32, 1),
    lobby_horse("base_visible_distance", Kind::F32, 1),
    lobby_horse("max_hp", Kind::F32, 1),
    lobby_horse("base_guts_adjusted", Kind::F32, 1),
    lobby_horse("proper_running_style_coef", Kind::F32, 1),
    lobby_horse("race_default_min_speed", Kind::F32, 1),
    lobby_horse("base_speed_adjusted", Kind::F32, 1),
    lobby_horse("base_pow_adjusted", Kind::F32, 1),
    lobby_horse("base_wiz_adjusted", Kind::F32, 1),
    lobby_horse("base_wiz_adjusted_alt", Kind::F32, 1),
    lobby_horse("wiz_alt_mechanics", Kind::U32, 1),
    lobby_horse("multi_hp_sub", Kind::F32, 1),
    lobby_horse("proper_distance_coef_speed", Kind::F32, 1),
    lobby_horse("proper_distance_coef_pow", Kind::F32, 1),
    lobby_horse("proper_ground_type_coef", Kind::F32, 1),
    lobby_horse("precomp_min_speed", Kind::F32, 1),
    lobby_horse("precomp_hp_guts", Kind::F32, 1),
    lobby_horse("precomp_pow_sqrt", Kind::F32, 1),
    lobby_horse("precomp_up_slope_inv_pow", Kind::F64, 1),
    lobby_horse("precomp_ct_add", Kind::F32, 1),
    lobby_horse("precomp_cf_add_speed", Kind::F32, 1),
    lobby_horse("precomp_cf_add_accel", Kind::F32, 1),
    lobby_horse("precomp_lane_move_add", Kind::F32, 1),
    lobby_horse("precomp_ls_guts_add", Kind::F32, 1),
    lobby_horse("precomp_pk_wiz_log", Kind::F32, 1),
    lobby_horse("phase_accel_coef", Kind::F32, 4),
    lobby_horse("bts_speed", Kind::F32, BTS_SECTIONS),
    lobby_horse("bts_phase", Kind::I32, BTS_SECTIONS),
    lobby_horse("pk_check_start", Kind::F32, 1),
    lobby_horse("pk_check_end", Kind::F32, 1),
    lobby_horse("pk_continue_distance", Kind::F32, 1),
    lobby_horse("cp_power_stat", Kind::F32, 1),
    lobby_horse("lp_is_race", Kind::Bool, 1),
    lobby_horse("is_param_initialized", Kind::Bool, 1),
    lobby_horse("is_skill_initialized", Kind::Bool, 1),

    // =========================================================================
    // ERA-GLOBAL PARAMS (binding 1)
    // =========================================================================
    param("infront_near_distance", Kind::F32, 1),
    param("infront_near_lane_distance", Kind::F32, 1),
    param("behind_near_distance", Kind::F32, 1),
    param("behind_near_lane_distance", Kind::F32, 1),
    param("behind_near_param_count", Kind::I32, 1),
    param("behind_near_param_distance", Kind::F32, MAX_BEHIND_NEAR_PARAMS),
    param("behind_near_param_lane_distance", Kind::F32, MAX_BEHIND_NEAR_PARAMS),
    param("defeat_same_running_style_per", Kind::I32, 1),
    param("defeat_guts_order_per", Kind::I32, 1),
    param("defeat_temptation_count", Kind::I32, 1),
    param("defeat_front_block_accumulate_time", Kind::F32, 1),
    param("defeat_lose_finish_order", Kind::I32, 1),
    param("defeat_lose_bashin_diff", Kind::I32, 1),
    param("defeat_proper_distance", Kind::I32, 1),
    param("defeat_proper_ground", Kind::I32, 1),
    param("defeat_motivation", Kind::I32, 1),
    param("surround_side_distance", Kind::F32, 1),
    param("surround_side_lane", Kind::F32, 1),
    param("surround_distance", Kind::F32, 1),
    param("surround_lane", Kind::F32, 1),
    param("near_distance", Kind::F32, 1),
    param("near_lane", Kind::F32, 1),
    param("compete_fight_lane_gap", Kind::F32, 1),
    param("compete_fight_distance_gap", Kind::F32, 1),
    param("side_block_distance_gap", Kind::F32, 1),
    param("side_block_lane_gap", Kind::F32, 1),
    param("front_block_distance_gap", Kind::F32, 1),
    param("front_block_lane_gap", Kind::F32, 1),
    param("ct_check_start_distance", Kind::F32, 1),
    param("ct_check_end_section", Kind::I32, 1),
    param("ct_end_section", Kind::I32, 1),
    param("ct_nige_count", Kind::I32, 1),
    param("ct_oonige_count", Kind::I32, 1),
    param("ct_distance_gap1", Kind::F32, 1),
    param("ct_lane_gap1", Kind::F32, 1),
    param("ct_distance_gap2", Kind::F32, 1),
    param("ct_lane_gap2", Kind::F32, 1),
    param("ct_time_coef1", Kind::F32, 1),
    param("ct_time_coef2", Kind::F32, 1),
    param("ct_time_coef3", Kind::F32, 1),
    param("cp_decrease_coef_compete_top", Kind::F32, 1),
    param("cp_decrease_accel_coef_compete_top", Kind::F32, 1),
    param("cf_target_continue_time", Kind::F32, 1),
    param("cf_speed_gap", Kind::F32, 1),
    param("cf_target_order_per", Kind::I32, 1),
    param("cf_target_continue_distance", Kind::F32, 1),
    param("cf_hp_per", Kind::I32, 1),
    param("cf_hp_per2", Kind::I32, 1),
    param("pk_end_section", Kind::I32, 1),
    param("pk_pacemaker_change_forward_range", Kind::F32, 1),
    param("pk_pacemaker_change_not_most_forward_count", Kind::F32, 1),
    param("start_speed", Kind::F32, 1),
    param("min_speed_guts_coef_sqrt", Kind::F32, 1),
    param("min_speed_guts_coef", Kind::F32, 1),
    param("target_speed_min", Kind::F32, 1),
    param("accel_pow_coef", Kind::F32, 1),
    param("accel_pow_coef_up_slope", Kind::F32, 1),
    param("accel_pow_coef_sqrt", Kind::F32, 1),
    param("start_accel_add", Kind::F32, 1),
    param("decl_rate_start", Kind::F32, 1),
    param("decl_rate_middle", Kind::F32, 1),
    param("decl_rate_end", Kind::F32, 1),
    param("decl_rate_pace_down", Kind::F32, 1),
    param("decl_rate_hp_zero", Kind::F32, 1),
    param("decl_base", Kind::F32, 1),
    param("front_block_max_speed_rate_min", Kind::F32, 1),
    param("front_block_max_speed_rate_max", Kind::F32, 1),
    param("up_slope_add_speed_val1", Kind::F32, 1),
    param("down_slope_add_speed_val1", Kind::F32, 1),
    param("down_slope_add_speed_val2", Kind::F32, 1),
    param("down_slope_start_wiz_rate", Kind::F32, 1),
    param("down_slope_end_per", Kind::F32, 1),
    param("lane_move_add_param1", Kind::F32, 1),
    param("lane_move_add_param2", Kind::F32, 1),
    param("ct_add_param1_coef1", Kind::F32, 1),
    param("ct_add_param1_coef2", Kind::F32, 1),
    param("ct_add_param1_coef3", Kind::F32, 1),
    param("cf_add_param1_coef1", Kind::F32, 1),
    param("cf_add_param1_coef2", Kind::F32, 1),
    param("cf_add_param1_coef3", Kind::F32, 1),
    param("cf_add_param2_coef1", Kind::F32, 1),
    param("cf_add_param2_coef2", Kind::F32, 1),
    param("cf_add_param2_coef3", Kind::F32, 1),
    param("hp_speed_gap_param1", Kind::F32, 1),
    param("hp_speed_gap_param1_pow", Kind::F32, 1),
    param("hp_dec_base", Kind::F32, 1),
    param("hp_guts_coef", Kind::F32, 1),
    param("hp_guts_coef_sqrt", Kind::F32, 1),
    param("hp_rate_normal", Kind::F32, 1),
    param("hp_rate_tempt_ct_oonige", Kind::F32, 1),
    param("hp_rate_tempt_ct_nige", Kind::F32, 1),
    param("hp_rate_ct_oonige", Kind::F32, 1),
    param("hp_rate_ct_nige", Kind::F32, 1),
    param("hp_rate_temptation", Kind::F32, 1),
    param("hp_rate_pace_down", Kind::F32, 1),
    param("hp_rate_down_slope_multiply", Kind::F32, 1),
    param("ls_base_target_speed_add_coef", Kind::F32, 1),
    param("ls_distance_goal_buffer", Kind::I32, 1),
    param("ls_speed_delta", Kind::F32, 1),
    param("ls_step2_speed_delta", Kind::F32, 1),
    param("ls_step2_per_val1", Kind::F32, 1),
    param("ls_step2_per_val2", Kind::F32, 1),
    param("ls_guts_coef1", Kind::F32, 1),
    param("ls_guts_pow", Kind::F32, 1),
    param("ls_guts_coef2", Kind::F32, 1),
    param("ls_coef_sqrt", Kind::F32, 1),
    param("add_speed_param_coef", Kind::F32, 1),
    param("base_target_speed_coef", Kind::F32, 1),
    param("ls_distance_max_from_goal", Kind::F32, 1),
    param("force_in_move_lane_threshold", Kind::F32, 1),
    param("lane_move_speed_base", Kind::F32, 1),
    param("lane_move_speed_add", Kind::F32, 1),
    param("lane_move_speed_pow_coef", Kind::F32, 1),
    param("lane_move_speed_out_coef", Kind::F32, 1),
    param("lane_move_accel_coef", Kind::F32, 1),
    param("last_move_out_lane_normalize", Kind::F32, 1),
    param("last_move_out_lane_coef", Kind::F32, 1),
    param("last_move_out_lane_add_random", Kind::F32, 1),
    param("overtake_out_lane_coef_end", Kind::F32, 1),
    param("overtake_in_lane_coef_end", Kind::F32, 1),
    param("overtake_cool_down_time", Kind::F32, 1),
    param("overtake_dist_per_speed", Kind::F32, 1),
    param("pk_cool_down_sec", Kind::I32, 1),
    param("pk_check_interval_sec", Kind::I32, 1),
    param("pk_pace_base_distance", Kind::I32, 1),
    param("pk_pace_base_distance_coef", Kind::F32, 1),
    param("pk_diff_min", Kind::F32, 5),
    param("pk_diff_max", Kind::F32, 5),
    param("pk_diff_max_coef", Kind::F32, 1),
    param("pk_pace_down_target_lane", Kind::F32, 1),
    param("pk_pace_down_mult", Kind::F32, 1),
    param("pk_pace_down_mult_middle", Kind::F32, 1),
    param("pk_speed_up_per_val1", Kind::F32, 1),
    param("pk_speed_up_per_val1_oonige", Kind::F32, 1),
    param("pk_overtake_per_val1", Kind::F32, 1),
    param("pk_overtake_per_val1_oonige", Kind::F32, 1),
    param("pk_pace_up_per_val1", Kind::F32, 1),
    param("pk_speed_up_end_diff", Kind::F32, 1),
    param("pk_speed_up_end_diff_oonige", Kind::F32, 1),
    param("pk_speed_up_end_diff_one", Kind::F32, 1),
    param("pk_overtake_end_diff", Kind::F32, 1),
    param("pk_overtake_end_diff_oonige", Kind::F32, 1),
    param("tm_end_check_time", Kind::F32, 1),
    param("tm_force_end_time", Kind::F32, 1),
    param("tm_end_per", Kind::F32, 1),
    param("tm_senko_to_nige", Kind::F32, 1),
    param("tm_sashi_to_senko", Kind::F32, 1),
    param("tm_sashi_to_nige", Kind::F32, 1),
    param("tm_oikomi_to_sashi", Kind::F32, 1),
    param("tm_oikomi_to_senko", Kind::F32, 1),
    param("tm_oikomi_to_nige", Kind::F32, 1),
    param("cp_decrease_coef_temptation", Kind::F32, 1),
    param("cp_decrease_accel_coef_temptation", Kind::F32, 1),
    param("cp_increase_coef_pace_down", Kind::F32, 1),
    param("cp_increase_coef_normal", Kind::F32, 1),
    param("cp_style_coef", Kind::F32, 5),
    param("cp_release_time_distance_coef", Kind::F32, 5),
    param("cp_release_accel_coef_by", Kind::F32, 25),
    param("cp_release_time_coef", Kind::F32, 1),
    param("cp_releasable_time_threshold", Kind::F32, 1),
    param("cp_release_decl_coef", Kind::F32, 1),
    param("cp_release_accel_coef", Kind::F32, 1),
    param("cp_default_cool_down", Kind::F32, 1),
    param("finish_time_coef", Kind::F32, 1),
    param("lot_activate_per_val1", Kind::F32, 1),
    param("lot_activate_per_val2", Kind::F32, 1),
    param("activate_per_min", Kind::I32, 1),
];
