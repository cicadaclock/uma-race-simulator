// sim/skill (mod.rs, trigger/*, ability.rs, value.rs, target.rs) on the GPU: the per-frame skill update of
// Stage::SkillsFirst / SkillsSecond. The program and the state (skill_state.glsl) are built by gpu::skills.
//
// The CPU skips skills and conditions that are certainly idle (the skill walk, `is_dormant`, a condition's wake
// thresholds). Updating them anyway changes nothing but the `is_activated` of pure terms, which nothing reads and
// which neither side keeps, so this follows the plain update. Skill events and spans are counted per skill (SC), not
// recorded. Observed skills draw from their own generators (rng_stream); silent ones are absent to the rest of the
// race, and muted ones have no effects (HorseInput::observed_skills, muted_skills).
//
// Needs exact.glsl, race_state.glsl, net_random.glsl, sort.glsl, modifiers.glsl, queries.glsl, stats.glsl,
// skill_layout.glsl and skill_state.glsl.

#ifndef UMA_SKILLS_GLSL
#define UMA_SKILLS_GLSL

// ---- small helpers

// PS_OBSERVATION bits (gpu::skills)
const uint OBS_OBSERVED = 1u, OBS_SILENT = 2u, OBS_MUTED = 4u;

uint skill_observation(uint h, uint s) {
    uint w = P(ps(h, s) + PS_OBSERVATION);
    return UMA_LIVE_SLOTS && (P(PR_FLAGS) & PR_FLAG_LIVE) != 0u ? S(w) : w;
}
bool skill_silent(uint h, uint s) { return (skill_observation(h, s) & OBS_SILENT) != 0u; }

bool check_value(int lh, uint op, int rh) {
    if (op == 0u) return lh == rh;
    if (op == 1u) return lh != rh;
    if (op == 2u) return lh > rh;
    if (op == 3u) return lh >= rh;
    if (op == 4u) return lh < rh;
    return lh <= rh;
}
bool check_value_float(float lh, uint op, int rh) {
    float r = float(rh);
    if (op == 0u) return mathf_approximately(lh, r);
    if (op == 1u) return !mathf_approximately(lh, r);
    if (op == 2u) return r < lh;
    if (op == 3u) return r <= lh;
    if (op == 4u) return lh < r;
    return lh <= r;
}
bool check_value_input_float(float lh, uint op, float r) {
    if (op == 0u) return mathf_approximately(lh, r);
    if (op == 1u) return !mathf_approximately(lh, r);
    if (op == 2u) return lh > r;
    if (op == 3u) return lh >= r;
    if (op == 4u) return lh < r;
    return lh <= r;
}

bool is_skill_demerit(int t, float v) {
    if ((t >= 1 && t <= 5) || t == 8 || t == 9 || t == 21 || t == 22 || t == 27 || t == 28 || (t >= 30 && t <= 32)) return v < 0.0;
    if (t == 10) return v > 1.0;
    if (t == 13 || t == 14) return true;
    if (t == 29) return !(v < 0.0);
    return false;
}

int activate_skill_count(uint h) {
    return h_act_count_by_phase(h, 0u) + h_act_count_by_phase(h, 1u) + h_act_count_by_phase(h, 2u) + h_act_count_by_phase(h, 3u);
}

// field::first_horse / horse_by_order / last_horse_index
uint first_horse() { return uint(r_order_horse(0u)); }
uint horse_by_order(int order) {
    if (order < 0 || order >= r_num_horses()) {
        gpu_fault(FAULT_SKILLS);
        return 0u;
    }
    return uint(r_order_horse(uint(order)));
}
int last_horse_index() { return horse_index_at_order(r_num_horses() - 1); }

// asc_lookup: the first entry with x < threshold, else 1.
float asc_lookup(uint table, uint count, float x) {
    for (uint k = 0u; k < count; k++) {
        if (x < Pf(table + 2u * k)) return Pf(table + 2u * k + 1u);
    }
    return 1.0;
}

// ---- value_lh

int lane_type(float lane) {
    if (lane <= uintBitsToFloat(0x3e4ccccdu)) return 0;                                   // 0.2f
    if (uintBitsToFloat(0x3ecccccdu) < lane) return (uintBitsToFloat(0x3f19999au) < lane ? 1 : 0) + 2;  // 0.4f, 0.6f
    return 1;
}

// One exit (a result variable): lavapipe returned the wrong case from this dispatch with a return per case.
int value_lh(uint owner, uint kind, uint pt) {
    uint h = owner;
    int cd = r_course_distance();
    int r = 0;
    switch (kind) {
        case K_LATCHED: { r = Pi(pt + PT_P0); break; }
        case K_COURSE_CORNER_COUNT: { r = Pi(PR_CORNER_COUNT); break; }
        case K_GRADE: { r = Pi(PR_GRADE); break; }
        case K_RACE_ID: { r = Pi(PR_RACE_ID); break; }
        case K_TIME: { r = Pi(PR_TIME); break; }
        case K_COURSE_DISTANCE: { r = cd; break; }
        case K_IS_DIRT_GRADE: { r = Pi(PR_IS_DIRT_GRADE); break; }
        case K_RACE_ACCUMULATE_TIME: { r = floor_to_int(r_accumulate_time()); break; }
        case K_SLOPE: { r = h_slope_type(h); break; }
        case K_CORNER: { r = h_cur_corner(h); break; }
        case K_FURLONG: { r = floor_to_int((h_distance(h) + 0.5) * uintBitsToFloat(0x3ba3d70au)); break; }  // 0.005f
        case K_ORDER: { r = h_cur_order(h) + 1; break; }
        case K_ORDER_LAST_SPURT: { r = h_last_spurt_order(h) + 1; break; }
        case K_ORDER_FINAL_CORNER_END: { r = h_final_corner_end_order(h) + 1; break; }
        case K_GATE_NUMBER: { r = int(h) + 1; break; }
        case K_POST_NUMBER: { r = Pi(ph(h) + PH_POST_NUMBER); break; }
        case K_HORSE_DISTANCE_RATE: { r = f32_to_i32(h_distance(h)); break; }
        case K_HORSE_REMAIN_DISTANCE: { r = cd - floor_to_int(h_distance(h)); break; }
        case K_HORSE_DISTANCE_DIFF_RATE: {
            float first = h_distance(first_horse());
            float last = h_distance(uint(last_horse_index()));
            float span = first - last;
            float num = first - h_distance(h);
            { r = mathf_approximately(span, 0.0) ? 0 : floor_to_int(div_rn32(num, span) * 100.0); break; }
        }
        case K_OTHER_HORSE_BEHIND: { r = r_num_race_horses() - h_cur_order(h) - 1; break; }
        case K_BE_BLOCKED: { r = h_block_horse(h) >= 0 && !is_enable_in_move(h) && !is_enable_out_move(h) ? 1 : 0; break; }
        case K_BE_BLOCKED_FRONT: { r = h_block_horse(h) >= 0 ? 1 : 0; break; }
        case K_BE_BLOCKED_SIDE: { r = h_block_horse_in(h) >= 0 || h_block_horse_out(h) >= 0 ? 1 : 0; break; }
        case K_BE_BLOCKED_ALL_CONTINUE_TIME: {
            float f = h_block_front_continue_time(h), s = h_block_side_continue_time(h);
            { r = f32_to_i32(s <= f ? s : f); break; }
        }
        case K_BE_BLOCKED_FRONT_CONTINUE_TIME: { r = f32_to_i32(h_block_front_continue_time(h)); break; }
        case K_BE_BLOCKED_SIDE_CONTINUE_TIME: { r = f32_to_i32(h_block_side_continue_time(h)); break; }
        case K_BE_BLOCKED_FRONT_HP_EMPTY: { r = h_block_horse(h) >= 0 && h_hp(uint(h_block_horse(h))) <= 0.0 ? 1 : 0; break; }
        case K_BE_BLOCKED_FRONT_HP_EMPTY_CONTINUE_TIME: { r = f32_to_i32(h_block_front_hp_empty_time(h)); break; }
        case K_TEMPTATION_COUNT: { r = h_temptation_count(h); break; }
        case K_COMPETE_FIGHT_COUNT: { r = h_compete_fight_count(h); break; }
        case K_GOOD_START: { r = h_is_good_start(h) ? 1 : 0; break; }
        case K_BAD_START: { r = h_is_bad_start(h) ? 1 : 0; break; }
        case K_BASE_SPEED: { r = f32_to_i32(Pf(ph(h) + PH_BASE_SPEED)); break; }
        case K_BASE_STAMINA: { r = f32_to_i32(Pf(ph(h) + PH_BASE_STAMINA)); break; }
        case K_BASE_POWER: { r = f32_to_i32(Pf(ph(h) + PH_BASE_POW)); break; }
        case K_BASE_GUTS: { r = f32_to_i32(Pf(ph(h) + PH_BASE_GUTS)); break; }
        case K_BASE_WIZ: { r = f32_to_i32(Pf(ph(h) + PH_BASE_WIZ_SKILLS)); break; }
        case K_HP_PER: { r = f32_to_i32(div_rn32(h_hp(h), h_max_hp(h)) * 100.0); break; }
        case K_HP_EMPTY: { r = h_hp(h) <= 0.0 ? 1 : 0; break; }
        case K_CURRENT_SPEED: { r = f32_to_i32(h_last_speed(h)); break; }
        case K_SPEED_ORDER: {
            float own = stat_speed(h);
            int c = 1;
            for (uint o = 0u; o < uint(r_num_horses()); o++) {
                if (stat_speed(o) > own) c++;
            }
            { r = c; break; }
        }
        case K_VISIBLE_HORSE: { r = h_visible_horse_count(h); break; }
        case K_CHANGE_ORDER: case K_CHANGE_ORDER_ONE_TIME: { r = h_cur_order(h) - h_prev_order(h); break; }
        case K_LANE_TYPE: { r = lane_type(h_lane_distance(h)); break; }
        case K_LANE_PER: { r = floor_to_int(h_lane_distance_per_in_all_horses(h)); break; }
        case K_MOVE_LANE: { r = h_move_lane_continue_time(h) < 1.0 ? 0 : (h_move_lane_dir(h) != 0 ? 2 : 1); break; }
        case K_OVERTAKE: { r = is_overtake(h) ? 1 : 0; break; }
        case K_OVERTAKE_TARGET_CONTINUE_TIME: { r = floor_to_int(h_overtake_target_time(h)); break; }
        case K_OVERTAKE_TARGET_NO_ORDER_UP_TIME: { r = floor_to_int(h_no_order_up_time(h)); break; }
        case K_OVERTAKE_TARGET_NO_ORDER_DOWN_TIME: { r = floor_to_int(h_no_order_down_time(h)); break; }
        case K_SURROUNDED: { r = h_is_surround_out(h) && h_is_surround_ahead(h) && h_is_surround_behind(h) ? 1 : 0; break; }
        case K_NEAR_HORSE_COUNT: { r = h_near_horse_count(h); break; }
        case K_NEAR_AROUND_ACCUMULATE_TIME: { r = floor_to_int(h_near_around_time(h)); break; }
        case K_DISTANCE_DIFF_TOP: { r = floor_to_int(h_distance(first_horse()) - h_distance(h)); break; }
        case K_DISTANCE_DIFF_INFRONT: { r = floor_to_int(h_distance(horse_by_order(h_cur_order(h) - 1)) - h_distance(h)); break; }
        case K_DISTANCE_DIFF_BEHIND: { r = floor_to_int(h_distance(h) - h_distance(horse_by_order(h_cur_order(h) + 1))); break; }
        case K_NEAR_FRONT_HORSE_COUNT: case K_NEAR_BEHIND_HORSE_COUNT: {
            bool front = kind == K_NEAR_FRONT_HORSE_COUNT;
            int c = 0;
            for (int k = 0; k < h_near_horse_count(h); k++) {
                float g = h_ar_distance_gap(h, uint(h_near_horses(h, uint(k))));
                if (front) {
                    if (g > 0.0) c++;
                } else if (!(g > 0.0 || g == 0.0)) {
                    c++;
                }
            }
            { r = c; break; }
        }
        case K_HORSE_BEHIND_IN: { r = h_lane_distance(horse_by_order(h_cur_order(h) + 1)) < h_lane_distance(h) ? 1 : 0; break; }
        case K_HORSE_BEHIND_OUT: { r = h_lane_distance(h) < h_lane_distance(horse_by_order(h_cur_order(h) + 1)) ? 1 : 0; break; }
        case K_HORSE_INFRONT_NEAR_TIME: { r = floor_to_int(h_in_front_near_time(h)); break; }
        case K_HORSE_BEHIND_NEAR_TIME: { r = floor_to_int(h_behind_near_time(h)); break; }
        case K_HORSE_INFRONT_NEAR_LANE_TIME: { r = floor_to_int(h_in_front_near_lane_time(h)); break; }
        case K_HORSE_BEHIND_NEAR_LANE_TIME: { r = floor_to_int(h_behind_near_lane_time(h)); break; }
        case K_HORSE_BEHIND_NEAR_LANE_TIME_PARAM_SET: {
            uint p = P(pt + PT_P0);
            { r = floor_to_int(p < uint(p_behind_near_param_count()) ? h_behind_near_lane_times(h, p) : 0.0); break; }
        }
        case K_ACTIVATE_HEAL_SKILL_COUNT: { r = h_act_heal_count(h); break; }
        case K_ACTIVATE_COUNT: { r = activate_skill_count(h); break; }
        case K_ACTIVATE_COUNT_PHASE: {
            uint m = P(pt + PT_P0);
            int c = 0;
            for (uint k = 0u; k < 4u; k++) {
                if ((m & (1u << k)) != 0u) c += h_act_count_by_phase(h, k);
            }
            { r = c; break; }
        }
        case K_ACTIVATE_COUNT_LATER_HALF: { r = h_act_count_by_distance(h, 1u); break; }
        case K_ACTIVATE_COUNT_ALL_TEAM: {
            int t = team_id(h), c = 0;
            for (uint j = 0u; j < uint(r_num_horses()); j++) {
                int tj = team_id(j);
                if (tj != 0 && t != 0 && tj == t) c += activate_skill_count(j);
            }
            { r = c; break; }
        }
        case K_CHANGE_ORDER_UP_PHASE_MIDDLE: { r = h_ocu_phase_middle(h); break; }
        case K_CHANGE_ORDER_UP_PHASE_END_AFTER: { r = h_ocu_phase_end_after(h); break; }
        case K_CHANGE_ORDER_UP_CORNER: { r = h_ocu_corner(h); break; }
        case K_CHANGE_ORDER_UP_LAST_SPURT: { r = h_ocu_last_spurt(h); break; }
        case K_CHANGE_ORDER_UP_FINAL_CORNER_AFTER: { r = h_ocu_final_corner_after(h); break; }
        case K_CHANGE_ORDER_DOWN_PHASE_MIDDLE: { r = h_ocd_phase_middle(h); break; }
        case K_CHANGE_ORDER_DOWN_PHASE_END_AFTER: { r = h_ocd_phase_end_after(h); break; }
        case K_CHANGE_ORDER_DOWN_CORNER: { r = h_ocd_corner(h); break; }
        case K_CHANGE_ORDER_DOWN_LAST_SPURT: { r = h_ocd_last_spurt(h); break; }
        case K_CHANGE_ORDER_DOWN_FINAL_CORNER_AFTER: { r = h_ocd_final_corner_after(h); break; }
        case K_GROUND_TYPE: { r = Pi(PR_GROUND); break; }
        case K_GROUND_CONDITION: { r = Pi(PR_GROUND_CONDITION); break; }
        case K_COURSE_ROTATION: { r = Pi(PR_TURN); break; }
        case K_COURSE_DISTANCE_TYPE: { r = r_course_distance_type(); break; }
        case K_WEATHER: { r = Pi(PR_WEATHER); break; }
        case K_SEASON: { r = Pi(PR_SEASON); break; }
        case K_RACE_TRACK_ID: { r = Pi(PR_TRACK_ID); break; }
        case K_STRAIGHT_FRONT_TYPE: { r = h_cur_straight_front_type(h); break; }
        case K_FINAL_CORNER: { r = h_is_final_corner(h) ? 1 : 0; break; }
        case K_RUNNING_STYLE: { r = h_running_style(h); break; }
        case K_MOTIVATION: { r = Pi(ph(h) + PH_MOTIVATION); break; }
        case K_POPULARITY: { r = Pi(ph(h) + PH_POPULARITY) + 1; break; }
        case K_PHASE: { r = h_phase(h); break; }
        case K_TEMPTATION: { r = h_is_temptation(h) ? 1 : 0; break; }
        case K_IS_LAST_SPURT: { r = is_last_spurt(h) ? 1 : 0; break; }
        case K_LAST_SPURT: {
            int c = h_ls_calc_result(h);
            { r = c == 1 ? 2 : (c == 2 ? 1 : 0); break; }
        }
        case K_RUNNING_STYLE_TEMPTATION_COUNT: {
            uint style = P(pt + PT_P0);
            bool only_opp = P(pt + PT_P1) != 0u;
            int n = r_style_rushed_len(style);
            if (!only_opp) { r = n; break; }
            int t = team_id(h), c = 0;
            for (int k = 0; k < n; k++) {
                uint j = uint(r_style_rushed_horse(style * MAX_HORSES + uint(k)));
                int tj = team_id(j);
                if (j != h && (t == 0 || tj == 0 || t != tj)) c++;
            }
            { r = c; break; }
        }
        case K_TEMPTATION_BEHIND: case K_TEMPTATION_INFRONT: {
            bool behind = kind == K_TEMPTATION_BEHIND;
            bool only_opp = P(pt + PT_P0) != 0u;
            int t = team_id(h), c = 0;
            for (int k = 0; k < r_rushed_len(); k++) {
                uint j = uint(r_rushed_horse(uint(k)));
                int tj = team_id(j);
                bool pass = !only_opp || t == 0 || tj == 0 || t != tj;
                if (pass && (behind ? h_cur_order(j) > h_cur_order(h) : h_cur_order(j) < h_cur_order(h))) c++;
            }
            { r = c; break; }
        }
        case K_HORSE_VIEWER_ID_REMAIN_DISTANCE: {
            uint m = P(pt + PT_P0);
            if (m == 0u) {
                gpu_fault(FAULT_SKILLS);  // the Rust panics (no horse with a viewer id)
                { r = 0; break; }
            }
            float mx = 0.0;
            bool any = false;
            for (uint j = 0u; j < MAX_HORSES; j++) {
                if ((m & (1u << j)) == 0u) continue;
                float d = h_distance(j);
                if (!any) mx = d;
                else if (d > mx) mx = d;
                any = true;
            }
            { r = cd - floor_to_int(mx); break; }
        }
        case K_SAME_SKILL_HORSE_COUNT: { r = 0; break; }  // read from its state by check_activate
    default:
        { r = 0; break; }
    }
    return r;
}

// ---- checks

// Whether horse j holds skill `id` for owner's same-skill count: a silent skill counts only for its own owner, whose
// race it is watching.
bool counts_as_holder(uint j, int id, uint owner) {
    for (uint s = 0u; s < skill_count(j); s++) {
        if (skill_id(j, s) == id) return j == owner || !skill_silent(j, s);
    }
    return false;
}

// OtherCharacterActivateAdvantageSkill: a non-teammate's previous-frame detail has a buff of ability type t.
bool other_activate_advantage(uint owner, int target_type) {
    int b = team_id(owner);
    for (uint hi = 0u; hi < uint(r_num_horses()); hi++) {
        uint cached = P(ph(hi) + PH_CACHED_DETAILS);
        if (hi == owner || list_count(cached) == 0u) continue;
        int a = team_id(hi);
        if (a != 0 && b != 0 && a == b) continue;
        for (uint k = 0u; k < list_count(cached); k++) {
            uint code = list_get(cached, k);
            uint det = pd(hi, code / 2u, code % 2u);
            for (uint ab = 0u; ab < P(det + PD_ABILITY_COUNT); ab++) {
                uint pa = P(det + PD_ABILITIES) + ab * PA_WORDS;
                int ty = 0;
                float v = 0.0;
                if (P(pa + PA_PRESENT) != 0u) {
                    ty = Pi(pa + PA_TYPE);
                    v = Sf(P(pa + PA_STATE) + AA_VALUE_ON_ACTIVATE);
                }
                if (ty != target_type) continue;
                if (ty == 9) {
                    if (v > 0.0) return true;
                } else if (!is_skill_demerit(ty, v)) {
                    return true;
                }
            }
        }
    }
    return false;
}

// Whether the owner's previous-frame details include a skill with one of the tags.
bool activate_tag_group(uint owner, uint tags, uint tag_count) {
    uint prev = P(ph(owner) + PH_PREV_DETAILS);
    for (uint k = 0u; k < list_count(prev); k++) {
        uint sp = ps(owner, list_get(prev, k) / 2u);
        for (uint t = 0u; t < P(sp + PS_TAG_COUNT); t++) {
            uint tag = P(P(sp + PS_TAGS) + t);
            for (uint g = 0u; g < tag_count; g++) {
                if (P(tags + g) == tag) return true;
            }
        }
    }
    return false;
}

// check_pure: terms without own state (and the stateless checks of the others). Every kind that compares
// value_lh shares the one call at the end (each call site is a full copy of value_lh once inlined); `gate` is the
// kind's precondition for reading it.
bool check_pure(uint owner, uint pt, uint st) {
    uint kind = P(pt + PT_KIND), op = P(pt + PT_OP);
    int rh = Pi(pt + PT_RH);
    uint h = owner;
    bool gate = true;
    switch (kind) {
        case K_NULL: return false;
        case K_ALWAYS: return true;
        case K_RANDOM_LOT: return Sb(st + 1u);
        case K_RACE_ACCUMULATE_TIME_RANDOM: return Si(st + 1u) == f32_to_i32(r_accumulate_time());
        case K_ORDER_RATE_IN_CONTINUE: return check_value(h_order_in_continue(h, P(pt + PT_P0)) ? 1 : 0, op, rh);
        case K_ORDER_RATE_OUT_CONTINUE: return check_value(h_order_out_continue(h, P(pt + PT_P0)) ? 1 : 0, op, rh);
        case K_ORDER_LAST_SPURT: gate = h_last_spurt_order(h) >= 0; break;
        case K_ORDER_FINAL_CORNER_END: gate = h_final_corner_end_order(h) != -1; break;
        case K_HP_PER: case K_HP_EMPTY: gate = h_is_param_initialized(h); break;
        case K_HP: return h_is_param_initialized(h) && check_value_float(h_hp(h), op, rh);
        case K_DISTANCE_DIFF_INFRONT: gate = h_cur_order(h) != 0; break;
        case K_DISTANCE_DIFF_BEHIND: case K_HORSE_BEHIND_IN: case K_HORSE_BEHIND_OUT: gate = int(h) != last_horse_index(); break;
        case K_BASHIN_DIFF_INFRONT: {
            if (h_cur_order(h) == 0) return false;
            float d = h_distance(horse_by_order(h_cur_order(h) - 1)) - h_distance(h);
            return check_value_float(d >= 0.0 ? div_rn32(d, 2.5) : 0.0, op, rh);
        }
        case K_BASHIN_DIFF_BEHIND: {
            if (int(h) == last_horse_index()) return false;
            float d = h_distance(h) - h_distance(horse_by_order(h_cur_order(h) + 1));
            return check_value_float(d >= 0.0 ? div_rn32(d, 2.5) : 0.0, op, rh);
        }
        case K_DISTANCE_DIFF_TOP_FLOAT: {
            float d = h_distance(first_horse()) - h_distance(h);
            return check_value_input_float(div_rn32(floor(d * 10.0), 10.0), op, Pf(pt + PT_P0));
        }
        case K_LAST_SPURT: gate = h_ls_calc_count(h) > 0; break;
        case K_EXIST_CHARA_ID: {
            bool e = P(pt + PT_P0) != 0u;
            return op == 0u ? e : (op == 1u ? !e : false);
        }
        case K_USED_PARTICULAR_SKILL_ID: return list_contains(P(ph(h) + PH_USED_IDS), P(pt + PT_P0));
        case K_OTHER_CHARACTER_ACTIVATE_ADVANTAGE_SKILL: return other_activate_advantage(h, Pi(pt + PT_P0));
        case K_ACTIVATE_SKILL_TAG_GROUP: return activate_tag_group(h, P(pt + PT_P0), P(pt + PT_P1));
        case K_FINAL_CORNER_LATER_HALF: {
            if (!(Sb(st + 1u) && Sb(st + 2u))) return false;
            float d = h_distance(h);
            return check_value(Sf(st + 3u) <= d && d <= Sf(st + 4u) ? 1 : 0, op, rh);
        }
        case K_DISTANCE: {
            float d = h_distance(h);
            return Sb(st + 3u) && Sb(st + 4u) && Sf(st + 1u) <= d && d <= Sf(st + 2u);
        }
        case K_ALL_CORNER_RANDOM: {
            uint n = S(st + 1u);
            if (!Sb(st + 2u) || n == 0u) return false;
            float d = h_distance(h);
            for (uint k = 0u; k < n; k++) {
                if (d < Sf(st + 3u + 2u * k)) return false;
                if (d <= Sf(st + 4u + 2u * k)) return true;
            }
            return false;
        }
        case K_SAME_SKILL_HORSE_COUNT: return check_value(Si(st + 1u), op, rh);
        default: break;
    }
    return gate && check_value(value_lh(h, kind, pt), op, rh);
}

// is_pure: terms whose update has no effect but is_activated.
bool term_is_pure(uint pt, uint st) {
    uint kind = P(pt + PT_KIND);
    if (kind == K_RANDOM_LOT_OTHER_ACTIVATE || kind == K_HP_EMPTY_ONE_TIME || kind == K_CHANGE_ORDER || kind == K_SAME_SKILL_HORSE_COUNT
        || kind == K_ACTIVATE_OTHER_SKILL_DETAIL || kind == K_IS_ACTIVATE_ANY_SKILL || kind == K_LAST_STRAIGHT_ONE_TIME) {
        return false;
    }
    if (kind == K_DISTANCE) return Sb(st + 3u) || P(pt + PT_P0) == 0u;
    if (kind == K_ALL_CORNER_RANDOM) return Sb(st + 2u);
    if (kind == K_FINAL_CORNER_LATER_HALF) return Sb(st + 1u);
    return true;
}

// check_activate: the terms with own state, then check_pure. s is the owner's skill.
bool check_activate(uint owner, uint s, uint pt, uint st, bool was_activated, bool others_activated) {
    uint kind = P(pt + PT_KIND), op = P(pt + PT_OP);
    int rh = Pi(pt + PT_RH);
    if (kind == K_RANDOM_LOT_OTHER_ACTIVATE) {
        if (Sb(st + 1u) && others_activated) return true;
        Ssetb(st + 1u, false);
        if (Sf(st + 2u) <= 0.0 && others_activated) {
            float rnd = race_random_float(0u, 100.0);
            float wiz = stat_wiz_for(owner, WIZ_SKILLS);
            Ssetf(st + 2u, Pf(pt + PT_P0));
            float per = float(double(p_lot_activate_per_val1()) - div_rn64(double(p_lot_activate_per_val2()), double(wiz)));
            if (!(float(p_activate_per_min()) <= per)) per = float(p_activate_per_min());
            bool ok = rnd < per;
            Ssetb(st + 1u, ok);
            return ok;
        }
        return false;
    }
    if (kind == K_HP_EMPTY_ONE_TIME) {
        if (!Sb(st + 2u)) {
            if (!h_is_param_initialized(owner)) return false;
            Ssetf(st + 1u, h_hp(owner));
            Ssetb(st + 2u, true);
        }
        if (Sf(st + 1u) <= 0.0) return false;
        Ssetf(st + 1u, h_hp(owner));
        return Sf(st + 1u) <= 0.0;
    }
    // change_order stays true once true; its value check is check_pure's.
    if (kind == K_CHANGE_ORDER && was_activated) return true;
    if (kind == K_SAME_SKILL_HORSE_COUNT) {
        if (!Sb(st + 2u)) {
            int id = skill_id(owner, s);
            for (uint j = 0u; j < uint(r_num_horses()); j++) {
                if (!h_is_skill_initialized(j)) return false;
                if (counts_as_holder(j, id, owner)) Sseti(st + 1u, Si(st + 1u) + 1);
            }
            Ssetb(st + 2u, true);
        }
        return check_value(Si(st + 1u), op, rh);
    }
    if (kind == K_ACTIVATE_OTHER_SKILL_DETAIL) {
        if (Sb(st + 1u)) return true;
        int id = skill_id(owner, s);
        uint prev = P(ph(owner) + PH_PREV_DETAILS);
        for (uint k = 0u; k < list_count(prev); k++) {
            if (skill_id(owner, list_get(prev, k) / 2u) == id) {
                Ssetb(st + 1u, true);
                break;
            }
        }
        return Sb(st + 1u);
    }
    if (kind == K_IS_ACTIVATE_ANY_SKILL) {
        int cur = activate_skill_count(owner) - Si(st + 2u);
        int prev = Si(st + 1u);
        Sseti(st + 1u, cur);
        if (prev < cur) Sseti(st + 2u, Si(st + 2u) + 1);
        return check_value(prev < cur ? 1 : 0, op, rh);
    }
    if (kind == K_LAST_STRAIGHT_ONE_TIME) {
        if (!Sb(st + 1u)) {
            bool v = h_is_straight(owner) && h_is_final_corner(owner);
            Ssetb(st + 1u, v);
            return v;
        }
        return false;
    }
    return check_pure(owner, pt, st);
}

// trigger_update: one term. Returns its is_activated; stores it where something reads it later.
bool trigger_update(uint owner, uint s, uint pt, bool keeps, float dt, bool reserved, bool others_activated) {
    uint kind = P(pt + PT_KIND), st = P(pt + PT_STATE);
    if (kind == K_NULL) return Sb(st);
    bool act = check_activate(owner, s, pt, st, Sb(st), others_activated);
    if (reserved) act = true;
    if (keeps) Ssetb(st, act);
    if (kind == K_DISTANCE && P(pt + PT_P0) != 0u && !Sb(st + 3u)) {
        // The retried windows (corner, final corner) fail again: the course is fixed.
    } else if (kind == K_ALL_CORNER_RANDOM && !Sb(st + 2u)) {
        gpu_fault(FAULT_SKILLS);  // initialized at construction
    } else if (kind == K_RANDOM_LOT_OTHER_ACTIVATE) {
        if (Sf(st + 2u) > 0.0) Ssetf(st + 2u, Sf(st + 2u) - dt);
    } else if (kind == K_FINAL_CORNER_LATER_HALF && !Sb(st + 1u)) {
        Ssetb(st + 1u, true);
        if (P(pt + PT_P0) != 0u) {
            Ssetb(st + 2u, true);
            Ssetf(st + 3u, Pf(pt + PT_P1));
            Ssetf(st + 4u, Pf(pt + PT_P2));
        } else {
            Ssetb(st + 2u, false);
        }
    }
    return act;
}

// ---- wakes (trigger::Wake): when a collection of pure terms is certainly false. Kept per collection in its
// detail's state: phase, distance, sentinel (a term index, or NO_SENTINEL). Computed as the CPU does after each
// update, so the CPU's and the GPU's wakes are the same at every frame.

#ifdef SKILLS_PROBE
// gpu_bench --profile: SkillsSecond cut short, to split its time: the walk over the skills only (1), or the walk
// and the dormancy tests (2). The count keeps the cut work from being optimized away (the probe kernel stores it).
// (Cutting the updates themselves short is no use: without the wake recompute every collection stays awake.)
uint probe_count = 0u;
#endif

const uint NO_SENTINEL = 0xffffffffu;
const int I32_MIN = int(0x80000000u), I32_MAX = 0x7fffffff;

// Rust's f32::max / min (a NaN loses).
float rmax(float a, float b) { return is_nan32(a) ? b : (is_nan32(b) ? a : (a > b ? a : b)); }
float rmin(float a, float b) { return is_nan32(a) ? b : (is_nan32(b) ? a : (a < b ? a : b)); }

// Below the wake's phase or distance (the sentinel is tested by collection_update).
bool collection_asleep(uint owner, uint wake) {
    return h_phase(owner) < Si(wake) || h_distance(owner) < Sf(wake + 1u);
}

// `lh op rh` for an lh that only grows: true from `from` on (I32_MIN: now); false: never again.
bool growing_from(int lh, uint op, int rh, out int from) {
    from = I32_MIN;
    if (op == 0u) {
        if (lh > rh) return false;
        from = rh;
    } else if (op == 3u) {
        from = rh;
    } else if (op == 2u) {
        from = rh == I32_MAX ? I32_MAX : rh + 1;
    } else if (op == 4u) {
        if (lh >= rh) return false;
    } else if (op == 5u) {
        if (lh > rh) return false;
    }
    return true;
}

// trigger::term_wake: the term's wake (phase, distance) from its state now; false for an impure term.
bool term_wake(uint owner, uint pt, uint st, out int wp, out float wd) {
    wp = I32_MIN;
    wd = -F32_INF;
    if (!term_is_pure(pt, st)) return false;
    uint kind = P(pt + PT_KIND), op = P(pt + PT_OP), fixed_fact = P(pt + PT_FIXED);
    int rh = Pi(pt + PT_RH);
    bool never = false;
    if (fixed_fact != 0u) {
        never = fixed_fact == 2u;
    } else if (kind == K_RANDOM_LOT) {
        never = !Sb(st + 1u);
    } else if (kind == K_NULL) {
        never = true;
    } else if (kind == K_PHASE) {
        int from;
        never = !growing_from(h_phase(owner), op, rh, from);
        wp = from;
    } else if (kind == K_HORSE_DISTANCE_RATE) {
        int from;
        never = !growing_from(f32_to_i32(h_distance(owner)), op, rh, from);
        wd = float(from);
    } else if (kind == K_HORSE_REMAIN_DISTANCE) {
        int cd = r_course_distance(), f = floor_to_int(h_distance(owner)), at = cd - rh;
        int from = I32_MIN;
        if (op == 5u) from = at;
        else if (op == 4u) from = at + 1;
        else if (op == 0u) { never = f > at; from = at; }
        else if (op == 3u) never = f > at;
        else if (op == 2u) never = f >= at;
        if (from != I32_MIN) wd = float(from);
    } else if (kind == K_DISTANCE) {
        never = !(Sb(st + 3u) && Sb(st + 4u)) || h_distance(owner) > Sf(st + 2u);
        wd = Sf(st + 1u);
    } else if (kind == K_ALL_CORNER_RANDOM) {
        uint n = S(st + 1u);
        never = n == 0u || h_distance(owner) > Sf(st + 4u + 2u * (n - 1u));
        if (n > 0u) wd = Sf(st + 3u);
    }
    if (never) {
        wp = I32_MAX;
        wd = F32_INF;
    }
    return true;
}

// collection_update: OR of AND-groups, left to right. Pure terms after a failed term of the group are skipped (as
// the CPU does), unless a term is random_lot_other_activate (which reads the others' last values). An asleep
// collection (below its wake, or its sentinel term false) is false and left as it is; otherwise its wake is
// recomputed after the update. The sentinel is tested by the same loop (iteration -1), so trigger_update and the
// term checks behind it stay inlined once.
// known: the caller holds this collection's wake phase and distance (kwp, kwd), read with the horse's phase and
// distance by skill_dormant, and nothing has been stored since.
bool collection_update(uint owner, uint s, uint first, uint count, uint flags, uint wake, float dt, bool reserved,
                       bool known, int kwp, float kwd, int phase, float distance) {
    if ((flags & 1u) == 0u) return false;
    if (!reserved && (known ? (phase < kwp || distance < kwd) : collection_asleep(owner, wake))) return false;
    bool any_empty = (flags & 2u) != 0u, lot_other = (flags & 4u) != 0u;
    uint sentinel = S(wake + 2u);
    bool any = any_empty;
    uint start = 0u;
    bool group_failed = false;
    int first_failed = -1;
    for (int it = !reserved && sentinel != NO_SENTINEL ? -1 : 0; it < int(count); it++) {
        bool probe = it < 0;
        uint k = probe ? sentinel : uint(it);
        uint pt = first + k * PT_WORDS;
        uint g = P(pt + PT_GROUP);
        if (!probe && P(first + start * PT_WORDS + PT_GROUP) != g) {
            if (!group_failed) any = true;
            start = k;
            group_failed = false;
        }
        uint st = P(pt + PT_STATE);
        if (!probe && group_failed && !lot_other && term_is_pure(pt, st)) continue;
        bool others = false;
        if (!probe && P(pt + PT_KIND) == K_RANDOM_LOT_OTHER_ACTIVATE) {
            others = true;
            for (uint j = start; j < count && P(first + j * PT_WORDS + PT_GROUP) == g; j++) {
                if (j != k && !Sb(P(first + j * PT_WORDS + PT_STATE))) others = false;
            }
        }
        bool keeps = !probe && (lot_other || P(pt + PT_KIND) == K_CHANGE_ORDER);
        bool act = trigger_update(owner, s, pt, keeps, dt, !probe && reserved, others);
        if (probe) {
            // The sentinel (a pure term) is still false: asleep.
            if (!act) return false;
            continue;
        }
        if (!act) {
            group_failed = true;
            if (first_failed < 0) first_failed = int(k);
        }
    }
    if (count > 0u && !group_failed) any = true;
    // The new wake: trigger::collection_wake (each group's latest threshold, the earliest group's), with the first
    // failed term as the sentinel when there is one group; now if a term is impure or the collection can be true.
    bool pure = true;
    int wp = I32_MAX, gp = I32_MIN;
    float wd = F32_INF, gd = -F32_INF;
    for (uint k = 0u; k < count; k++) {
        uint pt = first + k * PT_WORDS;
        if (k > 0u && P(pt + PT_GROUP) != P(pt - PT_WORDS + PT_GROUP)) {
            wp = min(wp, gp);
            wd = rmin(wd, gd);
            gp = I32_MIN;
            gd = -F32_INF;
        }
        int tp;
        float td;
        if (!term_wake(owner, pt, P(pt + PT_STATE), tp, td)) {
            pure = false;
            break;
        }
        gp = max(gp, tp);
        gd = rmax(gd, td);
    }
    if (count > 0u) {
        wp = min(wp, gp);
        wd = rmin(wd, gd);
    }
    uint ns = NO_SENTINEL;
    if (pure && !(any || any_empty || lot_other)) {
        bool one_group = count == 0u || P(first + PT_GROUP) == P(first + (count - 1u) * PT_WORDS + PT_GROUP);
        if (first_failed >= 0 && one_group) ns = uint(first_failed);
    } else {
        wp = I32_MIN;
        wd = -F32_INF;
    }
    Sseti(wake, wp);
    Ssetf(wake + 1u, wd);
    Sset(wake + 2u, ns);
    return any;
}

// ---- abilities

// The modifier ids an ability pushed: runs (first, last).
void ability_note_id(uint aa, uint id) {
    uint n = S(aa + AA_RUN_COUNT);
    if (n > 0u && S(aa + AA_RUNS + 2u * (n - 1u) + 1u) + 1u == id) {
        Sset(aa + AA_RUNS + 2u * (n - 1u) + 1u, id);
        return;
    }
    if (n >= MAX_RUNS) {
        gpu_fault(FAULT_SKILLS);
        return;
    }
    Sset(aa + AA_RUNS + 2u * n, id);
    Sset(aa + AA_RUNS + 2u * n + 1u, id);
    Sset(aa + AA_RUN_COUNT, n + 1u);
}

void push_modifier(uint aa, uint h, int param, bool set_kind, bool one_time, float v, float time) {
    uint lo = r_next_modifier_id(0u), hi = r_next_modifier_id(1u);
    if (hi != 0u) gpu_fault(FAULT_SKILLS);
    set_r_next_modifier_id(0u, lo + 1u);
    if (lo == 0xffffffffu) set_r_next_modifier_id(1u, hi + 1u);
    uint flags = (set_kind ? MOD_SET : 0u) | (one_time ? MOD_ONE_TIME : 0u) | (!one_time && 0.0 > time ? MOD_INFINITE : 0u);
    add_modifier(h, Modifier(param, flags, one_time ? 0.0 : time, v, lo, hi));
    ability_note_id(aa, lo);
}

// Targets of an ability (target.rs), in sel_at(0..sel_n). The lists are in scratch planes rather than private
// arrays, which the compiler would keep in registers for the whole kernel: the target list, then a temporary one
// (the distances of type 4, the candidates of types 19 / 20, the random reservation's candidates), then the
// introsort (SORT_SCRATCH, in the .comp).
const uint SCR_SEL = 0u, SCR_TMP = MAX_HORSES, SCR_TMP_LEN = 64u;
uint sel_at(uint k) { return scr_get(SCR_SEL + k); }
void sel_put(uint k, uint h) { scr_set(SCR_SEL + k, h); }
uint tmp_at(uint k) { return scr_get(SCR_TMP + k); }
void tmp_put(uint k, uint v) { scr_set(SCR_TMP + k, v); }
uint sel_n;

void sel_push(uint h) {
    if (sel_n < MAX_HORSES) sel_put(sel_n++, h);
    else gpu_fault(FAULT_SKILLS);
}
bool sel_contains(uint h) {
    for (uint k = 0u; k < sel_n; k++) {
        if (sel_at(k) == h) return true;
    }
    return false;
}

void select_targets(uint owner, int type, int v) {
    sel_n = 0u;
    uint n = uint(r_num_horses());
    if (type == 1) {
        sel_push(owner);
    } else if (type == 2 || type == 3) {
        for (uint h = 0u; h < n; h++) {
            if (type == 2 || h != owner) sel_push(h);
        }
    } else if (type == 4) {
        // The nearest visible horses in world space, stable by distance.
        int vc = h_visible_horse_count(owner);
        int m = vc < v ? vc : v;
        // The distances in the temporary list.
        for (int k = 0; k < m; k++) {
            uint h = uint(h_visible_horses(owner, uint(k)));
            float dx = h_position(owner, 0u) - h_position(h, 0u);
            float dy = h_position(owner, 1u) - h_position(h, 1u);
            float dz = h_position(owner, 2u) - h_position(h, 2u);
            float s = (dy * dy + dx * dx) + dz * dz;
            if (sel_n < MAX_HORSES) tmp_put(sel_n, floatBitsToUint(float(sqrt_rn64(double(s)))));
            sel_push(h);
        }
        for (uint i = 1u; i < sel_n; i++) {
            for (uint j = i; j > 0u && float_compare_to(uintBitsToFloat(tmp_at(j - 1u)), uintBitsToFloat(tmp_at(j))) > 0; j--) {
                uint t = tmp_at(j);
                tmp_put(j, tmp_at(j - 1u));
                tmp_put(j - 1u, t);
                uint u = sel_at(j);
                sel_put(j, sel_at(j - 1u));
                sel_put(j - 1u, u);
            }
        }
    } else if (type == 5) {
        // Random others: each pick starts at a random index and takes the next horse not yet picked.
        int hn = Pi(PR_FIELD_HORSE_NUM);
        int cnt = v >= hn - 1 ? hn - 1 : v;
        for (int c = 0; c < cnt; c++) {
            int r = race_random_int(0u, hn);
            for (int j = 0; j < hn; j++) {
                uint idx = uint((j + r) % hn);
                if (idx != owner && !sel_contains(idx)) {
                    sel_push(idx);
                    break;
                }
            }
        }
    } else if (type == 6) {
        for (uint h = 0u; h < n; h++) {
            if (h_cur_order(h) + 1 == v) {
                sel_push(h);
                break;
            }
        }
    } else if (type == 7 || type == 8) {
        for (uint h = 0u; h < n; h++) {
            if (type == 7 ? h_cur_order(h) + 1 < v : v < h_cur_order(h) + 1) sel_push(h);
        }
    } else if (type == 9) {
        int o = h_cur_order(owner);
        if (o != 0) {
            for (int k = 0; k < v; k++) {
                o--;
                if (o < 0) break;
                int h = horse_at_order(o);
                if (h >= 0) sel_push(uint(h));
            }
        }
    } else if (type == 10) {
        int o = h_cur_order(owner);
        if (r_last_order() != o) {
            for (int k = 0; k < v; k++) {
                o++;
                if (r_last_order() < o) break;
                int h = horse_at_order(o);
                if (h >= 0) sel_push(uint(h));
            }
        }
    } else if (type == 11) {
        if (team_id(owner) == 0) {
            sel_push(owner);
        } else {
            uint t = P(ph(owner) + PH_TEAM);
            for (uint k = 0u; k < P(ph(owner) + PH_TEAM_COUNT); k++) sel_push(P(t + k));
        }
    } else if (type == 12) {
        // Near horses by lane gap * 18 + distance gap (the unstable sort), the first v.
        int cnt = h_near_horse_count(owner);
        int m = v < cnt ? v : cnt;
        for (int k = 0; k < cnt; k++) {
            uint h = uint(h_near_horses(owner, uint(k)));
            sort_h_put(k, int(h));
            sort_key_put(int(h), h_ar_lane_gap_abs(owner, h) * 18.0 + h_ar_distance_gap_abs(owner, h));
        }
        sort_mode = SORT_KEY_FLOAT;
        if (!intro_sort(cnt)) gpu_fault(FAULT_SKILLS);
        for (int k = 0; k < m; k++) sel_push(uint(sort_h_at(k)));
    } else if (type == 13) {
        sel_push(owner);
        if (h_block_horse(owner) >= 0) sel_push(uint(h_block_horse(owner)));
    } else if (type == 14) {
        if (h_block_horse_in(owner) >= 0) sel_push(uint(h_block_horse_in(owner)));
        if (h_block_horse_out(owner) >= 0) sel_push(uint(h_block_horse_out(owner)));
    } else if (type == 15 || type == 16) {
        for (int k = 0; k < h_near_horse_count(owner); k++) {
            uint h = uint(h_near_horses(owner, uint(k)));
            float g = h_ar_distance_gap(owner, h);
            if (type == 15 ? g > 0.0 : 0.0 > g) sel_push(h);
        }
    } else if (type == 17 || type == 18 || type == 21) {
        uint style = uint(v & 0xff);
        if (style >= 1u && style <= 4u) {
            for (int k = 0; k < r_style_len(style); k++) {
                uint h = uint(r_style_horse(style * MAX_HORSES + uint(k)));
                if (type == 18 && h == owner) continue;
                if (type == 21 && !h_is_temptation(h)) continue;
                sel_push(h);
            }
        }
    } else if (type == 19 || type == 20) {
        int o = h_cur_order(owner);
        bool infront = type == 19;
        if (!((infront && o == 0) || (!infront && r_last_order() == o))) {
            // The candidates in the temporary list.
            uint cn = 0u;
            for (int k = 0; k < r_rushed_len(); k++) {
                uint h = uint(r_rushed_horse(uint(k)));
                if ((infront ? h_cur_order(h) < o : o < h_cur_order(h)) && cn < MAX_HORSES) tmp_put(cn++, h);
            }
            int m = int(cn) < v ? int(cn) : v;
            for (int c = 0; c < m; c++) {
                uint r = uint(race_random_int(0u, int(cn)));
                sel_push(tmp_at(r));
                for (uint j = r; j + 1u < cn; j++) tmp_put(j, tmp_at(j + 1u));
                cn--;
            }
        }
    } else if (type == 22) {
        for (uint h = 0u; h < n; h++) {
            if (Pi(ph(h) + PH_CHARA_ID) == v) sel_push(h);
        }
    } else if (type == 23) {
        uint heal = P(PR_HEAL_LIST);
        for (int k = int(list_count(heal)) - 1; k >= 0; k--) {
            uint h = list_get(heal, uint(k));
            if (!sel_contains(h)) {
                sel_push(h);
                if (int(sel_n) == v) break;
            }
        }
    }
}

// calc_target: types 1..=23; a debuff drops horses with debuff cancel (the owner too) and the owner's teammates.
void calc_targets(uint owner, uint pa) {
    int type = Pi(pa + PA_TARGET_TYPE);
    sel_n = 0u;
    if (type < 1 || type > 23) return;
    select_targets(owner, type, Pi(pa + PA_TARGET_VALUE));
    if (P(pa + PA_TARGET_IS_DEBUFF) != 0u) {
        uint w = 0u;
        int a = team_id(owner);
        for (uint k = 0u; k < sel_n; k++) {
            uint h = sel_at(k);
            if (apply_modifier_bool(h, MOD_DEBUFF_CANCEL, false)) continue;
            if (h != owner) {
                int b = team_id(h);
                if (a != 0 && b != 0 && a == b) continue;
            }
            sel_put(w++, h);
        }
        sel_n = w;
    }
}

// value.rs ability_value: read once per activation (usages 8 / 9 draw).
float ability_value(uint owner, uint pa) {
    if (P(pa + PA_IS_FIXED) != 0u) return Pf(pa + PA_FIXED_VALUE);
    uint usage = P(pa + PA_USAGE);
    float base = Pf(pa + PA_BASE);
    uint table = P(pa + PA_TABLE), tn = P(pa + PA_TABLE_COUNT);
    float mul = 1.0;
    if (usage == 8u || usage == 9u) {
        uint arr = P(usage == 8u ? PR_RANDOM1 : PR_RANDOM2), an = P(usage == 8u ? PR_RANDOM1_COUNT : PR_RANDOM2_COUNT);
        int total = 0;
        for (uint k = 0u; k < an; k++) total += int(Pf(arr + 2u * k + 1u));
        int v = race_random_int(0u, total);
        for (uint k = 0u; k < an; k++) {
            v -= int(Pf(arr + 2u * k + 1u));
            if (v < 1) {
                mul = Pf(arr + 2u * k);
                break;
            }
        }
    } else if (usage == 11u) {
        mul = asc_lookup(table, tn, float(h_ocu_corner_phase_end_after(owner)));
    } else if (usage == 14u) {
        mul = asc_lookup(table, tn, float(h_act_tag_group_count(owner)));
    } else if (usage == 15u) {
        mul = mathf_min(float(h_act_heal_count(owner)) * uintBitsToFloat(0x3dcccccdu) + 1.0, 1.5);  // 0.1f
    } else if (usage == 16u) {
        int o = h_final_corner_end_order(owner);
        mul = o == -1 ? 1.0 : mathf_max(uintBitsToFloat(0x3f99999au) - float(o) * uintBitsToFloat(0x3ca3d70au), 1.0);  // 1.2f, 0.02f
    } else if (usage == 19u) {
        float diff = h_distance(first_horse()) - h_distance(owner);
        float add = Pf(pa + PA_FIXED_VALUE);
        for (uint k = 0u; k < tn; k++) {
            if (diff < Pf(table + 2u * k)) {
                add = Pf(table + 2u * k + 1u);
                break;
            }
        }
        return add + base;
    } else if (usage == 20u || usage == 21u) {
        mul = asc_lookup(table, tn, h_block_side_max_by_phase(owner, 1u));
    } else if (usage == 22u || usage == 23u) {
        mul = asc_lookup(table, tn, stat_speed(owner));
    } else {
        gpu_fault(FAULT_SKILLS);
    }
    return mul * base;
}

// ability::activate: targets (may draw), value (may draw), the additional-activation gate, then the effects, which a
// muted skill does not have (except types 36 / 37, whose modifier feeds a draw). s is the owner's skill.
void ability_activate(uint owner, uint s, uint det, uint pa, bool is_additional) {
    calc_targets(owner, pa);
    uint aa = P(pa + PA_STATE);
    float v = ability_value(owner, pa);
    Ssetf(aa + AA_VALUE_ON_ACTIVATE, v);
    if (P(pa + PA_AA_TYPE) == 0u) {
        if (is_additional) Sset(aa + AA_ADDITIONAL_ACTIVATE_COUNT, S(aa + AA_ADDITIONAL_ACTIVATE_COUNT) + 1u);
    } else {
        if (!is_additional) return;
        Sset(aa + AA_ADDITIONAL_ACTIVATE_COUNT, S(aa + AA_ADDITIONAL_ACTIVATE_COUNT) + 1u);
    }
    int type = Pi(pa + PA_TYPE);
    if (type != 36 && type != 37 && (skill_observation(owner, s) & OBS_MUTED) != 0u) return;
    float time = Sf(P(det + PD_STATE) + AD_LEFT_TIME);
    // The modifiers of the type, pushed below by one push_modifier call (inlined once): n of them, the first with
    // param, set_kind, one_time, value and time; 28 adds the lane-move flag, 32 is every stat in order.
    int param = -1, n = 1;
    bool set_kind = false, one_time = false;
    float mv = v, mt = time;
    if (type >= 1 && type <= 5) param = MOD_SPEED + (type - 1);
    else if (type == 6) { param = MOD_RUNNING_STYLE_EX_OONIGE; set_kind = true; mv = 1.0; }
    else if (type == 7) { param = MOD_HP_DEC_RATE; set_kind = true; }
    else if (type == 8) param = MOD_VISIBLE_DISTANCE;
    else if (type == 9) { param = MOD_HP; one_time = true; mt = 0.0; }
    else if (type == 10) { param = MOD_START_DELAY_SCALE; set_kind = true; one_time = true; mv = v < 0.0 ? 0.0 : v; mt = 0.0; }
    else if (type == 11) { param = MOD_FORCE_OVERTAKE_IN; set_kind = true; mv = 1.0; }
    else if (type == 12) { param = MOD_FORCE_OVERTAKE_OUT; set_kind = true; mv = 1.0; }
    else if (type == 13) { param = MOD_TEMPTATION_END_TIME; set_kind = true; one_time = true; mt = 0.0; }
    else if (type == 14) { param = MOD_START_DELAY_FIX; set_kind = true; one_time = true; mt = 0.0; }
    else if (type == 21) param = MOD_CURRENT_SPEED;
    else if (type == 22) param = MOD_CURRENT_SPEED_WITH_NATURAL_DECELERATION;
    else if (type == 27) param = MOD_TARGET_SPEED;
    else if (type == 28) { param = MOD_LANE_MOVE_SPEED; n = 0.0 < v ? 2 : 1; }
    else if (type == 29) param = MOD_TEMPTATION_PER;
    else if (type == 30) param = MOD_PUSH_PER;
    else if (type == 31) param = MOD_ACCEL;
    else if (type == 32) { param = MOD_SPEED; n = MOD_WIZ - MOD_SPEED + 1; }
    else if (type == 35) param = MOD_TARGET_LANE;
    else if (type == 36) { param = MOD_ACTIVATE_RANDOM_NORMAL_AND_RARE_SKILL; set_kind = true; one_time = true; mt = 0.0; }
    else if (type == 37) { param = MOD_ACTIVATE_RANDOM_RARE_SKILL; set_kind = true; one_time = true; mt = 0.0; }
    else if (type == 38) { param = MOD_DEBUFF_CANCEL; set_kind = true; mv = 1.0; }
    if (param < 0) return;
    for (uint k = 0u; k < sel_n; k++) {
        uint h = sel_at(k);
        if (type == 14 && has_modifier(h, MOD_START_DELAY_FIX)) {
            // The higher StartDelayFix wins.
            if (apply_modifier(h, MOD_START_DELAY_FIX, 0.0) > v) continue;
            remove_modifier(h, MOD_START_DELAY_FIX);
        }
        for (int j = 0; j < n; j++) {
            int pj = param + (type == 32 ? j : 0);
            bool sk = set_kind;
            float vj = type == 9 ? h_max_hp(h) * v : mv;
            if (type == 28 && j == 1) {
                pj = MOD_TARGET_SPEED_ON_MOVE_LANE;
                sk = true;
                vj = 1.0;
            }
            push_modifier(aa, h, pj, sk, one_time, vj, mt);
        }
    }
}

// add_ability_time on every modifier the ability pushed that is still in a pool.
void ability_add_time(uint pa, float extra) {
    uint aa = P(pa + PA_STATE);
    uint runs = S(aa + AA_RUN_COUNT);
    if (runs == 0u) return;
    for (uint h = 0u; h < uint(r_num_horses()); h++) {
        for (uint k = 0u; k < uint(h_mod_count(h)); k++) {
            if (h_mod_id_hi(h, k) != 0u) continue;
            uint id = h_mod_id_lo(h, k);
            for (uint r = 0u; r < runs; r++) {
                if (S(aa + AA_RUNS + 2u * r) <= id && id <= S(aa + AA_RUNS + 2u * r + 1u)) {
                    uint f = h_mod_flags(h, k);
                    if ((f & (MOD_INFINITE | MOD_ONE_TIME)) == 0u) set_h_mod_time(h, k, extra + h_mod_time(h, k));
                }
            }
        }
    }
}

// Additional activations earned this frame (counted against the cap).
int calc_additional_activate_count(uint owner, uint s, uint pa) {
    uint kind = P(pa + PA_AA_KIND);
    // Most abilities have none: nothing of the state is read for them.
    if (kind != 1u && kind != 2u) return 0;
    uint aa = P(pa + PA_STATE);
    int mx = Pi(pa + PA_AA_MAX), count = Si(aa + AA_AA_COUNT);
    if (kind == 1u) {
        if (h_ocu_changed(owner) && count < mx) {
            Sseti(aa + AA_AA_COUNT, count + 1);
            return 1;
        }
        return 0;
    }
    if (kind == 2u) {
        uint prev = P(ph(owner) + PH_PREV_DETAILS);
        int prev_count = int(list_count(prev));
        int remain = mx - count;
        if (remain < 1 || prev_count < 1) return 0;
        int id = skill_id(owner, s);
        bool has_self = false;
        for (uint k = 0u; k < uint(prev_count); k++) {
            if (skill_id(owner, list_get(prev, k) / 2u) == id) has_self = true;
        }
        int n = has_self ? prev_count - 1 : prev_count;
        if (n < remain) remain = n;
        Sseti(aa + AA_AA_COUNT, count + remain);
        return remain;
    }
    return 0;
}

// ---- detail lifecycle (mod.rs)

// value.rs ability_time: the duration, read when the detail activates.
float ability_time(uint owner, uint det) {
    uint usage = P(det + PD_TIME_USAGE);
    float base = Pf(det + PD_TIME_BASE);
    uint table = P(det + PD_TIME_TABLE), tn = P(det + PD_TIME_TABLE_COUNT);
    float mul;
    if (usage == 2u) {
        float per = Pf(table), mn = Pf(table + 1u), mx = Pf(table + 2u);
        float v = div_rn32(h_distance(first_horse()) - h_distance(owner), per) + mn;
        mul = mathf_clamp(v, mn, mx);
    } else if (usage == 3u || usage == 7u) {
        mul = asc_lookup(table, tn, h_hp(owner));
    } else if (usage == 5u || usage == 6u) {
        mul = asc_lookup(table, tn, h_block_side_max_by_phase(owner, 1u));
    } else {
        return base;
    }
    return mul * base;
}

bool detail_is_reserved(uint owner, uint s, uint d) {
    return d == 0u && list_contains(P(ph(owner) + PH_RESERVED_IDS), uint(skill_id(owner, s)));
}

void add_prev_activate_detail(uint owner, uint s, uint d) {
    if (skill_silent(owner, s)) return;
    uint prev = P(ph(owner) + PH_PREV_DETAILS);
    if (!list_contains(prev, detail_code(s, d))) list_push(prev, detail_code(s, d));
}

void detail_activate(uint owner, uint s, uint d) {
    uint det = pd(owner, s, d), a = P(det + PD_STATE);
    Ssetb(a + AD_IS_ACTIVATED, true);
    Ssetf(a + AD_LEFT_TIME, ability_time(owner, det));
    uint n = P(det + PD_ABILITY_COUNT);
    for (uint k = 0u; k < n; k++) {
        uint pa = P(det + PD_ABILITIES) + k * PA_WORDS;
        if (P(pa + PA_PRESENT) != 0u) ability_activate(owner, s, det, pa, false);
    }
    uint counters = P(ps(owner, s) + PS_COUNTERS);
    Sset(counters + SC_EVENTS, S(counters + SC_EVENTS) + 1u);
    if (P(det + PD_IS_NOT_ACTIVATE_SKILL) != 0u) return;
    uint acts = P(ph(owner) + PH_ACTIVATE_DETAILS);
    if (!list_contains(acts, detail_code(s, d))) list_push(acts, detail_code(s, d));
    Sset(counters + SC_SPANS, S(counters + SC_SPANS) + 1u);
    if (skill_silent(owner, s)) return;
    uint used = P(ph(owner) + PH_USED_IDS);
    uint id = uint(skill_id(owner, s));
    if (!list_contains(used, id)) list_push(used, id);
    int phase = h_phase(owner);
    if (phase >= 0 && phase < 4) set_h_act_count_by_phase(owner, uint(phase), h_act_count_by_phase(owner, uint(phase)) + 1);
    uint later_half = float(r_course_distance()) * 0.5 <= h_distance(owner) ? 1u : 0u;
    set_h_act_count_by_distance(owner, later_half, h_act_count_by_distance(owner, later_half) + 1);
    bool heal = false;
    for (uint k = 0u; k < n; k++) {
        uint pa = P(det + PD_ABILITIES) + k * PA_WORDS;
        if (P(pa + PA_PRESENT) != 0u && Pi(pa + PA_TYPE) == 9 && Sf(P(pa + PA_STATE) + AA_VALUE_ON_ACTIVATE) > 0.0) heal = true;
    }
    if (heal) set_h_act_heal_count(owner, h_act_heal_count(owner) + 1);
    if (P(ps(owner, s) + PS_IS_SPECIFIC) != 0u) set_h_act_tag_group_count(owner, h_act_tag_group_count(owner) + 1);
}

// Runs an activated detail; true when it ended this frame.
bool detail_update_skill(uint owner, uint s, uint d, float dt) {
    uint det = pd(owner, s, d), a = P(det + PD_STATE);
    bool infinite = P(det + PD_IS_TIME_INFINITE) != 0u;
    if (Sb(a + AD_IS_ACTIVATED)) {
        for (uint k = 0u; k < P(det + PD_ABILITY_COUNT); k++) {
            uint pa = P(det + PD_ABILITIES) + k * PA_WORDS;
            if (P(pa + PA_PRESENT) == 0u) continue;
            int n = calc_additional_activate_count(owner, s, pa);
            for (int j = 0; j < n; j++) ability_activate(owner, s, det, pa, true);
        }
        if (!infinite) {
            float add = 0.0;
            if (P(det + PD_TIME_USAGE) == 4u) {
                // update_ability_time: each frame the horse gains a position adds time, up to a count.
                uint table = P(det + PD_TIME_TABLE);
                if (!h_ocu_changed(owner) || Pf(table) <= float(Si(a + AD_INCREMENT_COUNT))) {
                    Ssetf(a + AD_ADDITIONAL_TIME, 0.0);
                } else {
                    Sseti(a + AD_INCREMENT_COUNT, Si(a + AD_INCREMENT_COUNT) + 1);
                    Ssetf(a + AD_ADDITIONAL_TIME, Pf(table + 1u));
                }
                add = Sf(a + AD_ADDITIONAL_TIME);
            }
            if (0.0 < add) {
                Ssetf(a + AD_LEFT_TIME, add + Sf(a + AD_LEFT_TIME));
                for (uint k = 0u; k < P(det + PD_ABILITY_COUNT); k++) {
                    uint pa = P(det + PD_ABILITIES) + k * PA_WORDS;
                    if (P(pa + PA_PRESENT) != 0u) ability_add_time(pa, add);
                }
            }
        }
    }
    if (infinite) return false;
    float left = Sf(a + AD_LEFT_TIME) - dt;
    Ssetf(a + AD_LEFT_TIME, left);
    if (0.0 < left) return false;
    detail_stop(owner, s, d);
    return true;
}

// Checks the triggers and activates the detail. The precondition latches. One collection_update call for both
// (precondition, then condition), so it is inlined once. fresh: need_pre and the wake of the detail's next
// collection (kwp, kwd) are as skill_dormant read them (SkillRead).
bool detail_update_trigger_and_activate(uint owner, uint s, uint d, float dt, bool reserved_any, bool fresh, bool kpre,
                                        int kwp, float kwd, int phase, float distance) {
    bool reserved = reserved_any && detail_is_reserved(owner, s, d);
    uint det = pd(owner, s, d), a = P(det + PD_STATE);
    bool need_pre = fresh ? kpre : Sb(a + AD_NEED_PRE);
    bool check_pre = !reserved && need_pre;
    if (!check_pre && (P(det + PD_MAIN_FLAGS) & 1u) == 0u) return false;
    for (uint slot = check_pre ? 0u : 1u; slot < 2u; slot++) {
        bool pre = slot == 0u;
        uint first = P(det + (pre ? PD_PRE : PD_MAIN));
        uint count = P(det + (pre ? PD_PRE_COUNT : PD_MAIN_COUNT));
        uint flags = P(det + (pre ? PD_PRE_FLAGS : PD_MAIN_FLAGS));
        uint wake = a + (pre ? AD_PRE_WAKE_PHASE : AD_MAIN_WAKE_PHASE);
        // The wake read is the next collection's: the precondition's while it is pending. After a precondition has
        // been updated the condition's is read again.
        bool known = fresh && pre == need_pre;
        if (!collection_update(owner, s, first, count, flags, wake, dt, reserved, known, kwp, kwd, phase, distance)) return false;
        if (pre) Ssetb(a + AD_NEED_PRE, false);
    }
    detail_activate(owner, s, d);
    return true;
}

bool detail_check_cool_down(uint a, float dt) {
    float cd = Sf(a + AD_COOL_DOWN_TIME);
    if (0.0 < cd) {
        cd -= dt;
        if (cd < 0.0) cd = 0.0;
        Ssetf(a + AD_COOL_DOWN_TIME, cd);
    }
    return cd <= 0.0;
}

// What skill_dormant read of a skill, for skill_update: the cooldown, the enable flag, and of detail 0 whether it
// is active, whether its precondition is pending and the wake phase and distance of its next collection.
struct SkillRead {
    float cd;
    bool enable;
    bool act0;
    bool pre0;
    int wp0;
    float wd0;
};

// Whether a detail has a precondition, a condition, its own cooldown. A detail with none of them (the unused
// second detail of most skills) never activates: nothing of its state is read.
bool detail_has_pre(uint det) { return (P(det + PD_PRE_FLAGS) & 1u) != 0u; }
bool detail_has_main(uint det) { return (P(det + PD_MAIN_FLAGS) & 1u) != 0u; }
bool detail_own_cd(uint det) { return P(det + PD_IS_USE_DETAIL_COOL_DOWN) != 0u; }
bool detail_live(uint det) { return detail_own_cd(det) || detail_has_pre(det) || detail_has_main(det); }

// is_dormant's tests on the skill at this phase and distance of the horse (they do not change in the skill
// stages), without the sentinel: no cooldown, no active detail or detail with its own cooldown, and each detail's
// next collection (the precondition while it is pending) is empty or below its wake, or the skill is not enabled.
// A collection that only its sentinel keeps asleep counts as awake here: skill_update reaches the sentinel's test
// (in collection_update) without reading or storing anything else, so the update of such a skill costs no more
// than the test would here, and the condition terms stay inlined once.
//
// The state words are read first and together: each read is a trip to memory, a wave has few others to run
// meanwhile, and reads issued together overlap. Which words exist is the program's: the pending flag and the
// precondition's wake only for a detail with a precondition (is_need_pre_trigger_check is never set without one),
// the condition's wake only with a condition, detail 1 only if it is live.
bool skill_dormant(uint owner, uint s, int phase, float distance, out SkillRead r) {
    uint sst = skill_state(owner, s);
    uint det0 = pd(owner, s, 0u), det1 = pd(owner, s, 1u);
    uint a0 = P(det0 + PD_STATE), a1 = P(det1 + PD_STATE);
    bool has_pre0 = detail_has_pre(det0), has_main0 = detail_has_main(det0);
    bool has_pre1 = detail_has_pre(det1), has_main1 = detail_has_main(det1);
    bool live1 = detail_live(det1);
    r.cd = Sf(sst);
    r.enable = Sb(sst + 1u);
    r.act0 = Sb(a0 + AD_IS_ACTIVATED);
    r.pre0 = false;
    int pp0 = 0, mp0 = 0, pp1 = 0, mp1 = 0;
    float pw0 = 0.0, mw0 = 0.0, pw1 = 0.0, mw1 = 0.0;
    bool act1 = false, pre1 = false;
    if (has_pre0) {
        r.pre0 = Sb(a0 + AD_NEED_PRE);
        pp0 = Si(a0 + AD_PRE_WAKE_PHASE);
        pw0 = Sf(a0 + AD_PRE_WAKE_DISTANCE);
    }
    if (has_main0) {
        mp0 = Si(a0 + AD_MAIN_WAKE_PHASE);
        mw0 = Sf(a0 + AD_MAIN_WAKE_DISTANCE);
    }
    if (live1) {
        act1 = Sb(a1 + AD_IS_ACTIVATED);
        if (has_pre1) {
            pre1 = Sb(a1 + AD_NEED_PRE);
            pp1 = Si(a1 + AD_PRE_WAKE_PHASE);
            pw1 = Sf(a1 + AD_PRE_WAKE_DISTANCE);
        }
        if (has_main1) {
            mp1 = Si(a1 + AD_MAIN_WAKE_PHASE);
            mw1 = Sf(a1 + AD_MAIN_WAKE_DISTANCE);
        }
    }
    r.wp0 = r.pre0 ? pp0 : mp0;
    r.wd0 = r.pre0 ? pw0 : mw0;
    if (!(r.cd <= 0.0)) return false;
    if (r.act0 || act1 || detail_own_cd(det0) || detail_own_cd(det1)) return false;
    if (!r.enable) return true;
    if ((r.pre0 || has_main0) && !(phase < r.wp0 || distance < r.wd0)) return false;
    if ((pre1 || has_main1) && !(phase < (pre1 ? pp1 : mp1) || distance < (pre1 ? pw1 : mw1))) return false;
    return true;
}

// update_awake_skill: active details run; otherwise the skill cooldown ticks and the first detail whose trigger fires
// activates. Details with their own cooldown are handled at the end. Written as one loop over (pass, detail) with one
// call each of detail_update_skill and detail_update_trigger_and_activate, so each is inlined once.
//
// own_prev: the previous-details list may hold this skill's details; reserved_any: the horse has reserved skills
// (both from skills_update_group). r: what skill_dormant read; detail 0's part is used in pass 0, where nothing of
// the detail has been stored since.
void skill_update(uint owner, uint s, float dt, bool own_prev, bool reserved_any, int phase, float distance, SkillRead r) {
    if (own_prev) {
        uint prev = P(ph(owner) + PH_PREV_DETAILS);
        if (h_is_complete_first_update(owner) && list_count(prev) > 0u) {
            for (uint d = 0u; d < 2u; d++) {
                for (uint k = 0u; k < list_count(prev); k++) {
                    if (list_get(prev, k) == detail_code(s, d)) {
                        list_remove_at(prev, k);
                        break;
                    }
                }
            }
        }
    }
    uint det0 = pd(owner, s, 0u), det1 = pd(owner, s, 1u);
    bool own0 = detail_own_cd(det0), own1 = detail_own_cd(det1);
    bool live1 = detail_live(det1);
    bool any_normal_active = !own0 && r.act0;
    if (live1 && !own1 && Sb(P(det1 + PD_STATE) + AD_IS_ACTIVATED)) any_normal_active = true;
    uint sst = skill_state(owner, s);
    bool ready = false;
    if (!any_normal_active) {
        float cd = r.cd;
        if (0.0 < cd) {
            cd -= dt;
            if (cd < 0.0) cd = 0.0;
            Ssetf(sst, cd);
        }
        ready = cd <= 0.0;
    }
    // Pass 0: the details without their own cooldown (run the active ones, or try each until one activates).
    // Pass 1: the details with their own cooldown.
    bool activated_one = false;
    for (uint it = 0u; it < 4u; it++) {
        uint d = it & 1u;
        bool own_cd = it >= 2u;
        if ((d == 0u ? own0 : own1) != own_cd || (d == 1u && !live1)) continue;
        uint det = d == 0u ? det0 : det1, a = P(det + PD_STATE);
        bool fresh = it == 0u;
        bool is_active = fresh ? r.act0 : Sb(a + AD_IS_ACTIVATED);
        bool run = false, trigger = false;
        if (!own_cd) {
            if (any_normal_active) {
                run = is_active;
            } else if (ready && !activated_one && (r.enable || (reserved_any && detail_is_reserved(owner, s, d)))) {
                trigger = !is_active;
            }
        } else if (is_active) {
            run = true;
        } else {
            trigger = detail_check_cool_down(a, dt);
        }
        if (run) {
            if (detail_update_skill(owner, s, d, dt) && !own_cd) Ssetf(sst, Pf(det + PD_DEFAULT_COOL_DOWN_TIME));
        } else if (trigger && detail_update_trigger_and_activate(owner, s, d, dt, reserved_any, fresh, r.pre0, r.wp0, r.wd0, phase, distance)) {
            if (!own_cd) activated_one = true;
            if (!own_cd || P(det + PD_IS_NOT_ACTIVATE_SKILL) == 0u) add_prev_activate_detail(owner, s, d);
        }
    }
}

// Whether skill s can be reserved for random activation in this pass (pass 1 also takes normal skills).
bool random_activate_eligible(uint owner, uint s, uint pass, uint acts, uint res) {
    uint sp = ps(owner, s);
    int rarity = Pi(sp + PS_RARITY), id = Pi(sp + PS_ID);
    bool rare_ok = rarity == 2 || rarity == 6 || (pass == 1u && rarity == 1);
    if (!rare_ok || P(sp + PS_TIME_MINUS_ONE) != 0u || !(Sf(skill_state(owner, s)) <= 0.0) || Pi(sp + PS_IS_GENERAL) != 1) return false;
    for (uint k = 0u; k < list_count(acts); k++) {
        if (skill_id(owner, list_get(acts, k) / 2u) == id) return false;
    }
    return !list_contains(res, uint(id));
}

// Re-draws the skills reserved for random activation (ability types 36 / 37): per modifier, up to n eligible skills.
// An observed skill stays out of the draw, so that holding it moves no other pick. It takes a pick on its own generator
// with the chance it would have in a pool that held it; a silent one takes nothing from the race.
void update_random_activate_skill_id_list(uint owner) {
    uint res = P(ph(owner) + PH_RESERVED_IDS), acts = P(ph(owner) + PH_ACTIVATE_DETAILS);
    list_clear(res);
    for (uint pass = 0u; pass < 2u; pass++) {
        int param = pass == 0u ? MOD_ACTIVATE_RANDOM_RARE_SKILL : MOD_ACTIVATE_RANDOM_NORMAL_AND_RARE_SKILL;
        int n = f32_to_i32(apply_modifier(owner, param, 0.0));
        if (n <= 0) continue;
        // The candidates in the temporary list.
        int cn = 0;
        for (uint s = 0u; s < skill_count(owner); s++) {
            if (P(ps(owner, s) + PS_OWN_RNG) != NO_RNG_STREAM || !random_activate_eligible(owner, s, pass, acts, res)) continue;
            if (cn >= int(SCR_TMP_LEN)) {
                gpu_fault(FAULT_SKILLS);
                break;
            }
            tmp_put(uint(cn++), uint(skill_id(owner, s)));
        }
        int pool = cn + 1;
        int drawn = n < cn ? n : cn;
        for (int c = 0; c < drawn; c++) {
            int k = net_random_next_range(0u, 0, cn);
            list_push(res, tmp_at(uint(k)));
            for (int j = k; j + 1 < cn; j++) tmp_put(uint(j), tmp_at(uint(j + 1)));
            cn--;
        }
        // The draws above leave the observed skills' eligibility as it was. The silent skills draw after the others
        // (each on its own generator), so a pick that replaces the race's last never replaces a silent one's.
        for (uint silent_turn = 0u; silent_turn < 2u; silent_turn++) {
            for (uint s = 0u; s < skill_count(owner); s++) {
                uint own = P(ps(owner, s) + PS_OWN_RNG);
                if (own == NO_RNG_STREAM || skill_silent(owner, s) != (silent_turn == 1u)) continue;
                if (!random_activate_eligible(owner, s, pass, acts, res)) continue;
                rng_stream = own;
                bool pick = net_random_next_range(0u, 0, pool) < (n < pool ? n : pool);
                rng_stream = NO_RNG_STREAM;
                if (!pick) continue;
                if (silent_turn == 0u && drawn > 0) list_remove_at(res, list_count(res) - 1u);
                list_push(res, uint(skill_id(owner, s)));
            }
        }
    }
}

// One update group: the horse's skills of priority 1 (SkillsFirst) or 0 (SkillsSecond), in skill order, each updated
// unless the update would change nothing.
//
// The CPU updates every skill of a horse that has previous-frame details or reserved skills, dormant or not. On a
// dormant skill that update does two things only: it takes the skill's own details off the previous-details list,
// and it activates detail 0 if the skill is reserved. So a dormant skill is skipped here unless the horse has
// reserved skills (rare: ability types 36 / 37) or the list holds one of the skill's details. Which skills the
// list holds is read once, before the walk, as a set (bit s of a word; bit 31 for every skill from 31 on): during
// the walk a skill's details enter the list only in that skill's own update (add_prev_activate_detail), so the set
// can only be too large, which costs an update that changes nothing. The reserved list changes only after the walk
// (update_random_activate_skill_id_list).
//
// Which skills are dormant is first read from their sleep distances, 32 at a time: one word each, next to each
// other in the horse's block, so the reads go out together and a wave waits for memory once per 32 skills instead
// of once per skill. A skill below its sleep distance is dormant. The others take skill_dormant's full test (a
// collection that only its sentinel keeps asleep, a phase a step behind its distance), and after an update the
// skill's sleep distance is computed again: an update only changes its own skill's state.
void skills_update_group(uint owner, int priority, float dt) {
    uint list = P(ph(owner) + (priority == 1 ? PH_PRIO1 : PH_PRIO0));
    uint n = P(ph(owner) + (priority == 1 ? PH_PRIO1_COUNT : PH_PRIO0_COUNT));
    uint sleep = P(ph(owner) + (priority == 1 ? PH_PRIO1_SLEEP : PH_PRIO0_SLEEP));
    int phase = h_phase(owner);
    float distance = h_distance(owner);
    uint prev = P(ph(owner) + PH_PREV_DETAILS);
    bool reserved_any = list_count(P(ph(owner) + PH_RESERVED_IDS)) != 0u;
    // Bit s: skill s may be on the list; bit 31 stands for every skill from 31 on.
    uint in_prev = 0u;
    for (uint k = 0u; k < list_count(prev); k++) in_prev |= 1u << min(list_get(prev, k) / 2u, 31u);
    for (uint k0 = 0u; k0 < n; k0 += 32u) {
        uint asleep = 0u;
        [[unroll]] for (uint j = 0u; j < 32u; j++) {
            if (k0 + j < n && distance < Sf(sleep + k0 + j)) asleep |= 1u << j;
        }
        uint m = min(32u, n - k0);
        for (uint j = 0u; j < m; j++) {
            uint s = P(list + k0 + j);
#if defined(SKILLS_PROBE) && SKILLS_PROBE == 1
            probe_count += s + (asleep >> j & 1u);
            continue;
#endif
            bool own_prev = (in_prev >> min(s, 31u) & 1u) != 0u;
            bool skippable = !reserved_any && !own_prev;
            if (skippable && (asleep >> j & 1u) != 0u) continue;
            SkillRead r;
            bool dormant = skill_dormant(owner, s, phase, distance, r);
            if (dormant && skippable) continue;
#if defined(SKILLS_PROBE) && SKILLS_PROBE == 2
            probe_count++;
            continue;
#endif
            // An observed skill draws from its own generator while it updates.
            rng_stream = P(ps(owner, s) + PS_OWN_RNG);
            skill_update(owner, s, dt, own_prev, reserved_any, phase, distance, r);
            rng_stream = NO_RNG_STREAM;
            skill_refresh_sleep(owner, s);
        }
    }
}

// The stages run once per distinct skill program among the lanes of a subgroup, with sk_base the same in every lane
// that runs: when the lanes run one lobby (gpu::run's batches), that is once, and every program read and every
// branch on program data (term kinds, skill and term counts) is uniform, so the GPU reads it once for the subgroup.
void skills_first_stage(float dt) {
    uint mine = r_skill_base();
    for (;;) {
        uint base = subgroupBroadcastFirst(mine);
        if (mine != base) continue;
        skills_begin_at(base);
        uint n = P(PR_HORSE_COUNT);
        for (uint i = 0u; i < n; i++) {
            if (!h_is_finished(i)) skills_update_group(i, 1, dt);
        }
        break;
    }
}

void skills_second_stage(float dt) {
    uint mine = r_skill_base();
    for (;;) {
        uint base = subgroupBroadcastFirst(mine);
        if (mine != base) continue;
        skills_begin_at(base);
        uint n = P(PR_HORSE_COUNT);
        for (uint i = 0u; i < n; i++) {
            if (!h_is_finished(i)) {
                skills_update_group(i, 0, dt);
                update_random_activate_skill_id_list(i);
            }
        }
        break;
    }
}

#endif
