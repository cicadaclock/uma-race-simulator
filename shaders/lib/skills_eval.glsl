#ifndef UMA_SKILLS_EVAL_GLSL
#define UMA_SKILLS_EVAL_GLSL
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
            for (uint nm = h_near_mask(h); nm != 0u; nm &= nm - 1u) {
                float g = h_ar_distance_gap(h, uint(findLSB(nm)));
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
            uint p0 = P(pt + PT_P0);
            uint style = p0 & 0xffu;
            bool only_opp = (p0 >> 8u) != 0u;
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
            if (target_type == 0 && pd_flag(det, PDF_EMPTY_ABILITY)) return true;
            for (uint ab = 0u; ab < pd_ability_count(det); ab++) {
                uint pa = pa_at(det, ab);
                int ty = pa_type(pa);
                if (ty != target_type) continue;
                float v = Sf(P(pa + PA_STATE) + AA_VALUE_ON_ACTIVATE);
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

// Whether the owner's previous-frame details include a skill with one of the tags (count, then the tags).
bool activate_tag_group(uint owner, uint tags) {
    uint prev = P(ph(owner) + PH_PREV_DETAILS);
    uint tag_count = P(tags);
    for (uint k = 0u; k < list_count(prev); k++) {
        uint sp = ps(owner, list_get(prev, k) / 2u);
        for (uint t = 0u; t < P(sp + PS_META) >> 16u; t++) {
            uint tag = P(P(sp + PS_TAGS) + t);
            for (uint g = 0u; g < tag_count; g++) {
                if (P(tags + 1u + g) == tag) return true;
            }
        }
    }
    return false;
}

// check_pure: terms without own state (and the stateless checks of the others). Every kind that compares
// value_lh shares the one call at the end (each call site is a full copy of value_lh once inlined); `gate` is the
// kind's precondition for reading it.
bool check_pure(uint owner, uint pt, uint st) {
    uint meta = P(pt + PT_META);
    uint fixed_fact = (meta >> 12u) & 3u;
    if (fixed_fact != 0u) return fixed_fact == 1u;
    uint kind = meta & 0xffu, op = (meta >> 8u) & 0xfu;
    int rh = Pi(pt + PT_RH);
    uint h = owner;
    bool gate = true;
    switch (kind) {
        case K_NULL: return false;
        case K_ALWAYS: return true;
        case K_RANDOM_LOT: return Sb(st + 1u);
        case K_RACE_ACCUMULATE_TIME_RANDOM: return Si(st + 1u) == f32_to_i32(r_accumulate_time());
        case K_ORDER_RATE_IN_CONTINUE: return check_value((h_order_in_out_mask(h) & (1u << P(pt + PT_P0))) != 0u ? 1 : 0, op, rh);
        case K_ORDER_RATE_OUT_CONTINUE: return check_value((h_order_in_out_mask(h) & (1u << (P(pt + PT_P0) + ORDER_IN_OUT_TYPES))) != 0u ? 1 : 0, op, rh);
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
        case K_ACTIVATE_SKILL_TAG_GROUP: return activate_tag_group(h, P(pt + PT_P0));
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
    uint kind = pt_kind(pt);
    if (kind == K_RANDOM_LOT_OTHER_ACTIVATE || kind == K_HP_EMPTY_ONE_TIME || kind == K_CHANGE_ORDER || kind == K_SAME_SKILL_HORSE_COUNT
        || kind == K_ACTIVATE_OTHER_SKILL_DETAIL || kind == K_IS_ACTIVATE_ANY_SKILL || kind == K_LAST_STRAIGHT_ONE_TIME) {
        return false;
    }
    if (kind == K_DISTANCE) return Sb(st + 3u) || P(pt + PT_P0) == 0u;
    if (kind == K_ALL_CORNER_RANDOM) return Sb(st + 2u);
    if (kind == K_FINAL_CORNER_LATER_HALF) return Sb(st + 1u);
    return true;
}

#endif
