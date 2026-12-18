// Stage::PostUpdate: the near-horse timers (src/sim/ai/around.rs). debug::step only prints. Needs exact.glsl and
// race_state.glsl.

#ifndef UMA_POST_UPDATE_GLSL
#define UMA_POST_UPDATE_GLSL

uint horse_by_order(int order) { return uint(r_order_horse(uint(order))); }

void post_update(float dt) {
    int n = r_num_horses();
    int last = r_last_order();
    int np = p_behind_near_param_count();
    float in_d = p_infront_near_distance(), in_l = p_infront_near_lane_distance();
    float bh_d = p_behind_near_distance(), bh_l = p_behind_near_lane_distance();
    for (int ii = 0; ii < n; ii++) {
        uint i = uint(ii);
        int cur = h_cur_order(i), prev = h_prev_order(i);
        bool same_order = cur == prev;
        float my_d = h_distance(i), my_l = h_lane_distance(i);
        // In-front near timers
        bool in_near = false, in_lane = false;
        if (same_order && cur != 0) {
            uint f = horse_by_order(cur - 1);
            if (!(h_distance(f) - my_d > in_d)) {
                in_near = true;
                in_lane = abs(my_l - h_lane_distance(f)) <= in_l;
            }
        }
        if (in_near) set_h_in_front_near_time(i, h_in_front_near_time(i) + dt);
        else if (floatBitsToUint(h_in_front_near_time(i)) != 0u) set_h_in_front_near_time(i, 0.0);
        if (in_lane) set_h_in_front_near_lane_time(i, h_in_front_near_lane_time(i) + dt);
        else if (floatBitsToUint(h_in_front_near_lane_time(i)) != 0u) set_h_in_front_near_lane_time(i, 0.0);
        // Behind near timers + param set (single lookup of behind horse b!)
        if (same_order && cur != last) {
            uint b = horse_by_order(cur + 1);
            float d_gap = my_d - h_distance(b);
            float l_gap = abs(my_l - h_lane_distance(b));
            if (d_gap <= bh_d) {
                set_h_behind_near_time(i, h_behind_near_time(i) + dt);
                if (l_gap <= bh_l) set_h_behind_near_lane_time(i, h_behind_near_lane_time(i) + dt);
                else if (floatBitsToUint(h_behind_near_lane_time(i)) != 0u) set_h_behind_near_lane_time(i, 0.0);
            } else {
                if (floatBitsToUint(h_behind_near_time(i)) != 0u) set_h_behind_near_time(i, 0.0);
                if (floatBitsToUint(h_behind_near_lane_time(i)) != 0u) set_h_behind_near_lane_time(i, 0.0);
            }
            for (int k = 0; k < np; k++) {
                if (p_behind_near_param_distance(uint(k)) < d_gap || p_behind_near_param_lane_distance(uint(k)) < l_gap) {
                    if (floatBitsToUint(h_behind_near_lane_times(i, uint(k))) != 0u) set_h_behind_near_lane_times(i, uint(k), 0.0);
                } else {
                    set_h_behind_near_lane_times(i, uint(k), h_behind_near_lane_times(i, uint(k)) + dt);
                }
            }
        } else {
            if (floatBitsToUint(h_behind_near_time(i)) != 0u) set_h_behind_near_time(i, 0.0);
            if (floatBitsToUint(h_behind_near_lane_time(i)) != 0u) set_h_behind_near_lane_time(i, 0.0);
            for (int k = 0; k < np; k++) {
                if (floatBitsToUint(h_behind_near_lane_times(i, uint(k))) != 0u) set_h_behind_near_lane_times(i, uint(k), 0.0);
            }
        }
    }
}

#endif
