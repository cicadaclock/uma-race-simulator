// Analysis outputs that the CPU keeps outside the race state: sim::positioning (HorseInput::track_positioning) and
// the rushed spans of record::record_spans. Needs race_state.glsl.

#ifndef UMA_ANALYSIS_GLSL
#define UMA_ANALYSIS_GLSL

// sim::positioning::TRACKED_PHASES
const int TRACKED_PHASES = 4;

// sim::positioning::before_step: whether each tracked horse is ahead of the other horses of its running style.
void positioning_before_step() {
    uint n = uint(r_num_horses());
    for (uint i = 0u; i < n; i++) {
        if (!h_track_positioning(i) || h_positioning_entered(i) >= TRACKED_PHASES) continue;
        int style = h_running_style(i);
        float distance = h_distance(i);
        bool ahead = true;
        for (uint j = 0u; j < n; j++) {
            if (j != i && h_running_style(j) == style && !(h_distance(j) < distance)) ahead = false;
        }
        set_h_positioning_ahead(i, ahead);
    }
}

// sim::positioning::after_step: the phases each tracked horse entered in this step.
void positioning_after_step() {
    uint n = uint(r_num_horses());
    for (uint i = 0u; i < n; i++) {
        if (!h_track_positioning(i)) continue;
        int entered = h_positioning_entered(i);
        uint bits = h_positioning_bits(i);
        while (entered < TRACKED_PHASES && h_phase(i) > entered) {
            if (h_positioning_ahead(i)) bits |= 1u << uint(entered);
            entered++;
        }
        set_h_positioning_entered(i, entered);
        set_h_positioning_bits(i, bits);
    }
}

// record::record_spans for the rushed spans: one opens when a horse that has not finished is rushed, and closes when
// it no longer is, adding its length to the horse's total.
void record_rushed_spans() {
    float t = r_accumulate_time();
    uint n = uint(r_num_horses());
    for (uint i = 0u; i < n; i++) {
        bool on = !h_is_finished(i) && h_is_temptation(i);
        if (!h_rushed_open(i) && on) {
            set_h_rushed_open(i, true);
            set_h_rushed_start(i, t);
        } else if (h_rushed_open(i) && !on) {
            set_h_rushed_seconds(i, h_rushed_seconds(i) + (t - h_rushed_start(i)));
            set_h_rushed_open(i, false);
            set_h_rushed_start(i, 0.0);  // as gpu::pack writes a closed span
        }
    }
}

#endif
