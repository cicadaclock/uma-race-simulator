// Stage::EndOfFrame (src/sim/field.rs). Not ported yet: the pacemaker update of the pre-July-2026 courses. Needs
// exact.glsl, race_state.glsl, sort.glsl, queries.glsl, skill_layout.glsl and skill_state.glsl (the skill caches).

#ifndef UMA_END_OF_FRAME_GLSL
#define UMA_END_OF_FRAME_GLSL

// field::update_last_order_time
void update_last_order_time(float dt) {
    int n = r_num_horses();
    uint idx = uint((n - 1 >= 0 && n - 1 < n) ? r_order_horse(uint(n - 1)) : 0);
    set_h_last_order_time(idx, h_last_order_time(idx) + dt);
}

// field::update_running_style_first_and_last_order_horses: single O(N) pass over r_order_horse (already in strictly
// ascending cur_order — eliminates 4 intro_sorts and 400 B of scratch spill!).
void update_running_style_first_and_last_order_horses() {
    int n = r_num_horses();
    int slen[5] = int[5](0, 0, 0, 0, 0);
    int stop[5] = int[5](-1, -1, -1, -1, -1);
    int slast[5] = int[5](-1, -1, -1, -1, -1);
    for (int o = 0; o < n; o++) {
        int h = r_order_horse(uint(o));
        int s = h_running_style(uint(h));
        if (s >= 1 && s < 5) {
            int idx = slen[s];
            set_r_style_horse(uint(s) * MAX_HORSES + uint(idx), h);
            if (idx == 0) stop[s] = h;
            slast[s] = h;
            slen[s] = idx + 1;
        }
    }
    for (uint s = 1u; s < 5u; s++) {
        set_r_style_len(s, slen[s]);
        set_r_style_top_horse(s, stop[s]);
        set_r_style_last_horse(s, slast[s]);
    }
}

// field::cache_rushed_horses: fast skip when no horse is rushed and lists are already empty (99% of frames!).
void cache_rushed_horses() {
    int n = r_num_horses();
    bool any_rushed = false;
    for (int i = 0; i < n; i++) {
        if (h_is_temptation(uint(i))) { any_rushed = true; break; }
    }
    if (!any_rushed && r_rushed_len() == 0) return;
    int all = 0;
    for (uint s = 1u; s < 5u; s++) {
        int prev_len = r_style_rushed_len(s);
        int len = 0;
        if (any_rushed) {
            for (int k = 0; k < r_style_len(s); k++) {
                int h = r_style_horse(s * MAX_HORSES + uint(k));
                if (h_is_temptation(uint(h))) {
                    set_r_style_rushed_horse(s * MAX_HORSES + uint(len), h);
                    len++;
                    set_r_rushed_horse(uint(all), h);
                    all++;
                }
            }
        }
        for (int k = len; k < prev_len; k++) set_r_style_rushed_horse(s * MAX_HORSES + uint(k), 0);
        set_r_style_rushed_len(s, len);
    }
    int prev_all = r_rushed_len();
    for (int k = all; k < prev_all; k++) set_r_rushed_horse(uint(k), 0);
    set_r_rushed_len(all);
}

// field::update_lane_distance_rate: each running horse's lane as a percentage of the field's lane spread.
void update_lane_distance_rate() {
    int n = r_num_horses();
    float mn = uintBitsToFloat(0x7f7fffffu), mx = uintBitsToFloat(0xff7fffffu);  // f32::MAX, -f32::MAX
    for (int i = 0; i < n; i++) {
        if (h_is_finished(uint(i))) continue;
        float l = h_lane_distance(uint(i));
        if (mn > l) mn = l;
        if (l > mx) mx = l;
    }
    float range = mx - mn;
    if (mathf_approximately(0.0, range)) range = 1.0;
    for (int i = 0; i < n; i++) {
        if (h_is_finished(uint(i))) continue;
        double v = div_rn64_fast(double(h_lane_distance(uint(i))) - double(mn), double(range)) * 100.0lf;
        set_h_lane_distance_per_in_all_horses(uint(i), float(v));
    }
}

void end_of_frame(float dt) {
    skills_begin();
    update_last_order_time(dt);
    update_running_style_first_and_last_order_horses();
    cache_rushed_horses();
    cache_skill_lists();
    update_lane_distance_rate();
}

#endif
