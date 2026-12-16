// The skill program and skill state buffers (built by gpu::skills; record formats in skill_layout.glsl), their
// records and lists, and the skill state changes of the other stages: skill::clear_skills (UpdateHorses, on the
// finish) and the EndOfFrame skill caches. Needs exact.glsl, race_state.glsl, queries.glsl and skill_layout.glsl.

#ifndef UMA_SKILL_STATE_GLSL
#define UMA_SKILL_STATE_GLSL

#ifndef SKILL_PROGRAM_BINDING
#define SKILL_PROGRAM_BINDING 3
#endif
#ifndef SKILL_STATE_BINDING
#define SKILL_STATE_BINDING 4
#endif

layout(std430, binding = SKILL_PROGRAM_BINDING) restrict readonly buffer SkillProgram { uint skp[]; };
layout(std430, binding = SKILL_STATE_BINDING) restrict buffer SkillState { uint sks[]; };

const uint FAULT_SKILLS = 256u;
const uint NO_STATE = 0xfffffffeu;

uint sk_base;         // r_skill_base(), set by skills_begin()
uint sk_state_words;  // this race's state size

// Every access is bounds-checked: a bad offset faults instead of reading another race's words.
// Out of range reads and writes of the program or the state set skills_out_of_range, which each kernel turns into
// a gpu_fault (FAULT_SKILLS) at its end: no store in the accessors, so the compiler may issue their reads together.
bool skills_out_of_range = false;

uint S(uint w) {
    bool bad = w >= sk_state_words;
    skills_out_of_range = skills_out_of_range || bad;
    return bad ? 0u : sks[(bad ? 0u : w) * st_lanes + st_lane];
}
// gpu::skills::LIVE_TAG, NO_LIVE_SKILL, PR_FLAG_LIVE
const uint LIVE_TAG = 0x80000000u, NO_LIVE_SKILL = 0xffffffffu, PR_FLAG_LIVE = 2u;
// Kernels for lanes that may hold a live skill (gpu::run::Runner::with_options). Without it the live paths fold away:
// a program read that can return a lane's word makes every program read vary by lane to the compiler, and the skill
// kernels lose their uniform branches (40 % on skills_second).
layout(constant_id = 2) const bool UMA_LIVE_SLOTS = false;
// A program word; at a LIVE_TAG offset, a word of the lane's state, where a live skill's records are.
uint P(uint w) {
    if (UMA_LIVE_SLOTS && (w & LIVE_TAG) != 0u) return S(w & ~LIVE_TAG);
    uint i = sk_base + w;
    bool bad = i >= uint(skp.length());
    skills_out_of_range = skills_out_of_range || bad;
    return bad ? 0u : skp[bad ? 0u : i];  // the read stays in range even if the compiler makes it unconditional
}
int Pi(uint w) { return int(P(w)); }
float Pf(uint w) { return uintBitsToFloat(P(w)); }
int Si(uint w) { return int(S(w)); }
float Sf(uint w) { return uintBitsToFloat(S(w)); }
bool Sb(uint w) { return S(w) != 0u; }
void Sset(uint w, uint v) {
    bool bad = w >= sk_state_words;
    skills_out_of_range = skills_out_of_range || bad;
    if (!bad) sks[w * st_lanes + st_lane] = v;
}
void Sseti(uint w, int v) { Sset(w, uint(v)); }
void Ssetf(uint w, float v) { Sset(w, floatBitsToUint(v)); }
void Ssetb(uint w, bool v) { Sset(w, v ? 1u : 0u); }

void skills_begin_at(uint base) {
    sk_base = base;
    sk_state_words = 0xffffffffu;
    sk_state_words = P(PR_STATE_WORDS);
}

void skills_begin() { skills_begin_at(r_skill_base()); }

// ---- records

uint ph(uint h) { return P(PR_HORSES) + h * PH_WORDS; }
uint skill_count(uint h) { return P(ph(h) + PH_SKILL_COUNT); }
uint ps(uint h, uint s) {
    uint at = ph(h);
    if (UMA_LIVE_SLOTS && s == P(at + PH_LIVE_SKILL)) return P(at + PH_LIVE_PS);
    return P(at + PH_SKILLS) + s * PS_WORDS;
}
int skill_id(uint h, uint s) { return Pi(ps(h, s) + PS_ID); }
uint pd(uint h, uint s, uint d) { return P(ps(h, s) + PS_DETAIL0 + d); }
uint ad(uint h, uint s, uint d) { return P(pd(h, s, d) + PD_STATE); }
uint skill_state(uint h, uint s) { return P(ps(h, s) + PS_STATE); }
int team_id(uint h) { return Pi(ph(h) + PH_TEAM_ID); }

// ---- lists in the state: count, then entries

uint list_count(uint at) { return S(at); }
uint list_get(uint at, uint k) { return S(at + 1u + k); }
bool list_contains(uint at, uint v) {
    for (uint k = 0u; k < S(at); k++) {
        if (S(at + 1u + k) == v) return true;
    }
    return false;
}
void list_push(uint at, uint v) {
    uint n = S(at);
    Sset(at + 1u + n, v);
    Sset(at, n + 1u);
}
void list_remove_at(uint at, uint k) {
    uint n = S(at);
    for (uint j = k; j + 1u < n; j++) Sset(at + 1u + j, S(at + 2u + j));
    Sset(at + n, 0u);
    Sset(at, n - 1u);
}
void list_clear(uint at) {
    for (uint k = 0u; k < S(at); k++) Sset(at + 1u + k, 0u);
    Sset(at, 0u);
}
// A detail in the lists: skill * 2 + detail.
uint detail_code(uint s, uint d) { return s * 2u + d; }


// ---- stopping (mod.rs detail_stop, ability::stop)

void ability_stop(uint det, uint pa) {
    if (P(det + PD_TIME_USAGE) != 4u && P(pa + PA_AA_KIND) == 0u) return;
    uint aa = P(pa + PA_STATE);
    for (uint k = 0u; k < 2u * MAX_RUNS; k++) Sset(aa + AA_RUNS + k, 0u);
    Sset(aa + AA_RUN_COUNT, 0u);
    Sset(aa + AA_ADDITIONAL_ACTIVATE_COUNT, 0u);
}

void detail_stop(uint owner, uint s, uint d) {
    uint det = pd(owner, s, d), a = P(det + PD_STATE);
    if (a == NO_STATE || !Sb(a + AD_IS_ACTIVATED)) return;
    Ssetb(a + AD_IS_ACTIVATED, false);
    for (uint k = 0u; k < P(det + PD_ABILITY_COUNT); k++) {
        uint pa = P(det + PD_ABILITIES) + k * PA_WORDS;
        if (P(pa + PA_PRESENT) != 0u) ability_stop(det, pa);
    }
    if (P(det + PD_TIME_USAGE) == 4u) {
        Ssetf(a + AD_ADDITIONAL_TIME, 0.0);
        Sseti(a + AD_INCREMENT_COUNT, 0);
    }
    uint acts = P(ph(owner) + PH_ACTIVATE_DETAILS);
    for (uint k = 0u; k < list_count(acts); k++) {
        if (list_get(acts, k) == detail_code(s, d)) {
            list_remove_at(acts, k);
            break;
        }
    }
    if (P(det + PD_IS_USE_DETAIL_COOL_DOWN) != 0u) {
        Ssetf(a + AD_COOL_DOWN_TIME, Pf(det + PD_DEFAULT_COOL_DOWN_TIME));
    }
}

// ---- the sleep distance (skills::sleep_distance, which packs it; this must match it bit for bit)

#define F32_INF uintBitsToFloat(0x7f800000u)

// The distance from which a horse can be in phase p: its phase is that of its distance before its last move
// (update_phase), so below this distance its phase is below p.
float phase_start(int p) {
    if (p <= 0) return -F32_INF;
    if (p > 4) return F32_INF;
    float t = r_phase_middle_start();
    if (p >= 2 && r_phase_end_start() > t) t = r_phase_end_start();
    if (p >= 3 && r_phase_last_start() > t) t = r_phase_last_start();
    if (p >= 4 && r_phase_course_distance() > t) t = r_phase_course_distance();
    return t;
}

// The distance below which skill s of horse h is dormant: skill_dormant's tests without the sentinels, each
// wake (phase, distance) as one distance. -inf: not dormant; +inf: not enabled. Kept in the skill's sleep word
// (PS_SLEEP) whenever its state changes: after its update, and when clear_skills stops its details.
float skill_sleep_distance(uint h, uint s) {
    uint sst = skill_state(h, s);
    uint det0 = pd(h, s, 0u), det1 = pd(h, s, 1u);
    uint a0 = P(det0 + PD_STATE), a1 = P(det1 + PD_STATE);
    bool own0 = P(det0 + PD_IS_USE_DETAIL_COOL_DOWN) != 0u, own1 = P(det1 + PD_IS_USE_DETAIL_COOL_DOWN) != 0u;
    bool live1 = own1 || (P(det1 + PD_PRE_FLAGS) & 1u) != 0u || (P(det1 + PD_MAIN_FLAGS) & 1u) != 0u;
    if (own0 || own1) return -F32_INF;
    bool act0 = Sb(a0 + AD_IS_ACTIVATED);
    bool act1 = live1 && Sb(a1 + AD_IS_ACTIVATED);
    if (act0 || act1) {
        bool needs0 = act0 && P(det0 + PD_IS_STATIC_INFINITE) == 0u;
        bool needs1 = act1 && P(det1 + PD_IS_STATIC_INFINITE) == 0u;
        return (needs0 || needs1) ? -F32_INF : F32_INF;
    }
    uint cd_wake = S(sst);
    if (cd_wake == 0xffffffffu) return F32_INF;
    if (cd_wake != 0u && r_step_count() < cd_wake) return -F32_INF;
    if (!Sb(sst + 1u)) return F32_INF;
    float sleep = F32_INF;
    for (uint d = 0u; d < 2u; d++) {
        if (d == 1u && !live1) continue;
        uint det = d == 0u ? det0 : det1, a = d == 0u ? a0 : a1;
        bool pre = (P(det + PD_PRE_FLAGS) & 1u) != 0u && Sb(a + AD_NEED_PRE);
        if (!pre && (P(det + PD_MAIN_FLAGS) & 1u) == 0u) continue;
        uint wake = a + (pre ? AD_PRE_WAKE_PHASE : AD_MAIN_WAKE_PHASE);
        float st = phase_start(Si(wake)), wd = Sf(wake + 1u);
        float t = st > wd ? st : wd;
        t = t > -F32_INF ? t : -F32_INF;  // (a NaN wake: never dormant)
        if (t < sleep) sleep = t;
    }
    return sleep;
}

void skill_refresh_sleep(uint h, uint s) { Ssetf(P(ps(h, s) + PS_SLEEP), skill_sleep_distance(h, s)); }

// skill::clear_skills: a finished horse's details all stop (the skill list is kept).
void clear_skills(uint h) {
    for (uint s = 0u; s < skill_count(h); s++) {
        for (uint d = 0u; d < 2u; d++) detail_stop(h, s, d);
        skill_refresh_sleep(h, s);
    }
}

// ---- EndOfFrame

// field::cache_prev_activated_skills: each horse's details activated this frame, for the next frame's checks.
// Then field::cache_activate_heal_skill_horse_history_list: in horse order, a horse whose cached details include a
// heal (ability type 9, positive value) moves to the end of the heal history.
void cache_skill_lists() {
    uint n = uint(r_num_horses());
    for (uint h = 0u; h < n; h++) {
        uint prev = P(ph(h) + PH_PREV_DETAILS), cached = P(ph(h) + PH_CACHED_DETAILS);
        list_clear(cached);
        for (uint k = 0u; k < list_count(prev); k++) list_push(cached, list_get(prev, k));
    }
    uint heal = P(PR_HEAL_LIST);
    for (uint h = 0u; h < n; h++) {
        uint cached = P(ph(h) + PH_CACHED_DETAILS);
        bool is_heal = false;
        for (uint k = 0u; k < list_count(cached); k++) {
            uint code = list_get(cached, k);
            uint det = pd(h, code / 2u, code % 2u);
            for (uint ab = 0u; ab < P(det + PD_ABILITY_COUNT); ab++) {
                uint pa = P(det + PD_ABILITIES) + ab * PA_WORDS;
                if (P(pa + PA_PRESENT) != 0u && Pi(pa + PA_TYPE) == 9 && Sf(P(pa + PA_STATE) + AA_VALUE_ON_ACTIVATE) > 0.0) is_heal = true;
            }
        }
        if (!is_heal) continue;
        for (uint k = 0u; k < list_count(heal); k++) {
            if (list_get(heal, k) == h) {
                list_remove_at(heal, k);
                break;
            }
        }
        list_push(heal, h);
    }
}

#endif
