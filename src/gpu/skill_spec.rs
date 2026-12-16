// The GPU skill program and skill state record formats (`gpu::skills`), shared with build.rs, which generates the
// GLSL constants (`skill_layout.glsl`) and the Rust ones (`skill_gen.rs`) from these lists. Every record is a run of
// u32 words; a name's index is its word offset.
//
// The program (binding 3) is static for a race: the parsed conditions, the abilities and their lookup tables, and
// where each piece of state lives. The state (binding 4) is one block of words per race: word w of the race in lane l
// is at `w * lanes + l`.

/// SkillTriggerKind, in its declaration order (`K_` + name).
pub const KINDS: &[&str] = &[
    "NULL",
    "COURSE_CORNER_COUNT",
    "GRADE",
    "RACE_ID",
    "TIME",
    "COURSE_DISTANCE",
    "IS_DIRT_GRADE",
    "RACE_ACCUMULATE_TIME",
    "SLOPE",
    "CORNER",
    "FURLONG",
    "ORDER",
    "ORDER_LAST_SPURT",
    "ORDER_FINAL_CORNER_END",
    "GATE_NUMBER",
    "POST_NUMBER",
    "HORSE_DISTANCE_RATE",
    "HORSE_REMAIN_DISTANCE",
    "HORSE_DISTANCE_DIFF_RATE",
    "OTHER_HORSE_BEHIND",
    "BE_BLOCKED",
    "BE_BLOCKED_FRONT",
    "BE_BLOCKED_SIDE",
    "BE_BLOCKED_ALL_CONTINUE_TIME",
    "BE_BLOCKED_FRONT_CONTINUE_TIME",
    "BE_BLOCKED_SIDE_CONTINUE_TIME",
    "BE_BLOCKED_FRONT_HP_EMPTY",
    "BE_BLOCKED_FRONT_HP_EMPTY_CONTINUE_TIME",
    "TEMPTATION_COUNT",
    "COMPETE_FIGHT_COUNT",
    "GOOD_START",
    "BAD_START",
    "BASE_SPEED",
    "BASE_STAMINA",
    "BASE_POWER",
    "BASE_GUTS",
    "BASE_WIZ",
    "HP_PER",
    "HP_EMPTY",
    "CURRENT_SPEED",
    "SPEED_ORDER",
    "VISIBLE_HORSE",
    "CHANGE_ORDER",
    "CHANGE_ORDER_ONE_TIME",
    "LANE_TYPE",
    "LANE_PER",
    "MOVE_LANE",
    "OVERTAKE",
    "OVERTAKE_TARGET_CONTINUE_TIME",
    "OVERTAKE_TARGET_NO_ORDER_UP_TIME",
    "OVERTAKE_TARGET_NO_ORDER_DOWN_TIME",
    "SURROUNDED",
    "NEAR_HORSE_COUNT",
    "NEAR_AROUND_ACCUMULATE_TIME",
    "DISTANCE_DIFF_TOP",
    "DISTANCE_DIFF_INFRONT",
    "DISTANCE_DIFF_BEHIND",
    "NEAR_FRONT_HORSE_COUNT",
    "NEAR_BEHIND_HORSE_COUNT",
    "HORSE_BEHIND_IN",
    "HORSE_BEHIND_OUT",
    "HORSE_INFRONT_NEAR_TIME",
    "HORSE_BEHIND_NEAR_TIME",
    "HORSE_INFRONT_NEAR_LANE_TIME",
    "HORSE_BEHIND_NEAR_LANE_TIME",
    "ACTIVATE_HEAL_SKILL_COUNT",
    "ACTIVATE_COUNT",
    "ACTIVATE_COUNT_LATER_HALF",
    "ACTIVATE_COUNT_ALL_TEAM",
    "CHANGE_ORDER_UP_PHASE_MIDDLE",
    "CHANGE_ORDER_UP_PHASE_END_AFTER",
    "CHANGE_ORDER_UP_CORNER",
    "CHANGE_ORDER_UP_LAST_SPURT",
    "CHANGE_ORDER_UP_FINAL_CORNER_AFTER",
    "CHANGE_ORDER_DOWN_PHASE_MIDDLE",
    "CHANGE_ORDER_DOWN_PHASE_END_AFTER",
    "CHANGE_ORDER_DOWN_CORNER",
    "CHANGE_ORDER_DOWN_LAST_SPURT",
    "CHANGE_ORDER_DOWN_FINAL_CORNER_AFTER",
    "GROUND_TYPE",
    "GROUND_CONDITION",
    "COURSE_ROTATION",
    "COURSE_DISTANCE_TYPE",
    "WEATHER",
    "SEASON",
    "RACE_TRACK_ID",
    "STRAIGHT_FRONT_TYPE",
    "FINAL_CORNER",
    "RUNNING_STYLE",
    "MOTIVATION",
    "POPULARITY",
    "PHASE",
    "TEMPTATION",
    "IS_LAST_SPURT",
    "LAST_SPURT",
    "ALWAYS",
    // p0: the value
    "LATCHED",
    // p0: whether the chara is in the race
    "EXIST_CHARA_ID",
    "HP",
    "BASHIN_DIFF_INFRONT",
    "BASHIN_DIFF_BEHIND",
    // p0: the float rh
    "DISTANCE_DIFF_TOP_FLOAT",
    // state: ok
    "RANDOM_LOT",
    // p0: lot_interval_max; state: is_lot_ok, lot_interval
    "RANDOM_LOT_OTHER_ACTIVATE",
    // state: the drawn second
    "RACE_ACCUMULATE_TIME_RANDOM",
    // p0: type 0..8
    "ORDER_RATE_IN_CONTINUE",
    "ORDER_RATE_OUT_CONTINUE",
    // p0: style, p1: only opponents
    "RUNNING_STYLE_TEMPTATION_COUNT",
    // p0: only opponents
    "TEMPTATION_BEHIND",
    "TEMPTATION_INFRONT",
    // state: prev_hp, is_initialized
    "HP_EMPTY_ONE_TIME",
    // p0: bit per horse with a viewer id
    "HORSE_VIEWER_ID_REMAIN_DISTANCE",
    // p0: the param set
    "HORSE_BEHIND_NEAR_LANE_TIME_PARAM_SET",
    // state: count, is_initialized
    "SAME_SKILL_HORSE_COUNT",
    // p0: skill id
    "USED_PARTICULAR_SKILL_ID",
    // p0: ability type
    "OTHER_CHARACTER_ACTIVATE_ADVANTAGE_SKILL",
    // state: enabled
    "ACTIVATE_OTHER_SKILL_DETAIL",
    // p0: bit per phase
    "ACTIVATE_COUNT_PHASE",
    // state: prev_activate_skill_count, activate_this_skill_count
    "IS_ACTIVATE_ANY_SKILL",
    // p0: program offset of the tags, p1: count
    "ACTIVATE_SKILL_TAG_GROUP",
    // state: prev
    "LAST_STRAIGHT_ONE_TIME",
    // p0: final corner exists, p1: min, p2: max (what the first update computes); state: is_initialized,
    // is_exist_final_corner, distance_min, distance_max
    "FINAL_CORNER_LATER_HALF",
    // p0: retries in update; state: distance_min, distance_max, is_initialized, has_distance
    "DISTANCE",
    // state: count, is_initialized, then 4 (min, max)
    "ALL_CORNER_RANDOM",
];

/// Record formats: (prefix, field names). `<PREFIX>_WORDS` is the record size.
pub const RECORDS: &[(&str, &[&str])] = &[
    // Program: the race, at word 0 of its block.
    (
        "PR",
        &[
            "horse_count",
            // 1: a horse has observed or muted skills; PR_FLAG_LIVE: a horse has a live skill (its observation words
            // are in the state)
            "flags",
            "state_words",
            // state words from 0 that hold every skill's counters (SC records), in horse and skill order
            "counter_words",
            "corner_count",
            "grade",
            "race_id",
            "time",
            "is_dirt_grade",
            "ground",
            "ground_condition",
            "turn",
            "weather",
            "season",
            "track_id",
            "field_horse_num",
            // state offset of field.heal_skill_horses: count, then MAX_HORSES horses
            "heal_list",
            // program offset of the horse records (PH, one per horse)
            "horses",
            // program offsets of the tables of the random value usages 8, 9 (pairs coef, per) and counts
            "random1",
            "random1_count",
            "random2",
            "random2_count",
        ],
    ),
    // Program: a horse.
    (
        "PH",
        &[
            "skill_count",
            "skills",
            // the skill whose records are in the lane's state, at LIVE_TAG offsets (gpu::skills::live_skill), else
            // NO_LIVE_SKILL; and the tagged offset of its skill record, which takes the place of its entry in skills
            "live_skill",
            "live_ps",
            // state offsets of this horse's lists: count, then entries
            "used_ids",
            "prev_details",
            "activate_details",
            "reserved_ids",
            // field.prev_activated_skills entry of this horse (details of the last frame)
            "cached_details",
            "team_id",
            "chara_id",
            "post_number",
            "popularity",
            "final_grade",
            "base_speed",
            "base_stamina",
            "base_pow",
            "base_guts",
            "base_wiz",
            "base_wiz_skills",
            "motivation",
            // program offset / count of the team members (team order)
            "team",
            "team_count",
            // program offsets / counts of the indices of the skills of priority 1 (SkillsFirst) and 0 (SkillsSecond)
            "prio1",
            "prio1_count",
            "prio0",
            "prio0_count",
            // state offsets of the sleep distances of those skills, one word each in list order (see PS sleep)
            "prio1_sleep",
            "prio0_sleep",
        ],
    ),
    // Program: a skill.
    (
        "PS",
        &[
            "id",
            "priority",
            "rarity",
            "is_general",
            // details[0].float_ability_time == -1
            "time_minus_one",
            // tags in AbilityValueUsageTagGroup1Array
            "is_specific",
            "tags",
            "tag_count",
            "detail0",
            "detail1",
            // state: cool_down_time, is_activate_enable
            "state",
            // state offset of the skill's sleep distance (in its horse's block for its priority): the distance below
            // which the skill is dormant, a function of the skill's state that the GPU keeps up to date and the
            // packer computes (skills::sleep_distance). -inf: not dormant; +inf: not enabled.
            "sleep",
            // HorseInput's analysis hooks: OBS_OBSERVED, OBS_SILENT (observed and muted: absent to the rest of the
            // race), OBS_MUTED (no effects); with PR_FLAG_LIVE, the state offset of that word, so that a lane's muted
            // skills leave its program as it is
            "observation",
            // state offset of an observed skill's own generator (NET_RANDOM_WORDS words), else NO_OWN_RNG
            "own_rng",
            // state offset of the skill's counters (SC)
            "counters",
        ],
    ),
    // Program: a skill detail.
    (
        "PD",
        &[
            "default_cool_down_time",
            "default_cd_steps",
            "time_usage",
            "time_base",
            "time_rate",
            "is_time_infinite",
            "is_static_infinite",
            "has_add_act",
            "is_not_activate_skill",
            "is_use_detail_cool_down",
            // collections: program offset of the first term, term count, flags (1 Collection, 2 any_empty_group,
            // 4 has_lot_other)
            "pre",
            "pre_count",
            "pre_flags",
            "main",
            "main_count",
            "main_flags",
            "ability_count",
            "abilities",
            // the time usage's table (pairs threshold, value) and size; usage 2: (per distance, min), (max, 0);
            // usage 4: (max count, add time * distance rate)
            "time_table",
            "time_table_count",
            // state (AD)
            "state",
        ],
    ),
    // Program: a condition term.
    // `fixed`: for a term on a fact fixed from the start, 1 if it holds and 2 if not (trigger::fixed_truth); else 0.
    ("PT", &["kind", "op", "rh", "group", "state", "p0", "p1", "p2", "fixed"]),
    // Program: an ability slot.
    (
        "PA",
        &[
            // 0: an ability without effect
            "present",
            "type",
            "usage",
            "base",
            // usages computed at construction: the final value
            "fixed_value",
            "is_fixed",
            // the usage's threshold table (pairs threshold, value) and size
            "table",
            "table_count",
            "target_type",
            "target_value",
            "target_is_debuff",
            "aa_type",
            // 0 none, 1 OrderUp, 2 ActivateAnySkill
            "aa_kind",
            "aa_max",
            // state (AA)
            "state",
        ],
    ),
    // State: a skill detail. The 5 always-present fields come first so details without precondition, own cooldown, or
    // time_usage == 4 allocate only 5 words instead of 12 (and unused detail 1 allocates 0 words).
    (
        "AD",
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
    ),
    // State: a skill's counters, an analysis output: its skill events (each detail activation) and its effect spans
    // (each activation of a detail that activates the skill).
    ("SC", &["events", "spans"]),
    // State: an ability. Modifier handles are runs of consecutive modifier ids (one per activation).
    ("AA", &["value_on_activate", "additional_activate_count", "aa_count", "run_count", "runs"]),
];

/// Id runs an ability keeps (first, last id): one per activation until it stops.
pub const MAX_RUNS: u32 = 6;
