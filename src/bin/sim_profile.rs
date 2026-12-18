//! Empirical profiler for uma-race-simulator: measures CPU stage times and hot-path event frequencies
//! on the exact synthetic benchmark lobby (and varied lobbies) to guide the ground-up GPU v2 architecture.

use std::path::Path;
use std::time::Instant;

use uma_race_sim::api::{HorseInput, RaceInput, SkillInput};
use uma_race_sim::arena::{self, ArenaAllocator, ThreadArena};
use uma_race_sim::data::course::lane_path_name;
use uma_race_sim::data::{DATA_DIR, DataEra, GameData};
use uma_race_sim::sim::defs::SkillModifierParam;
use uma_race_sim::sim::race;
use uma_race_sim::sim::skill::trigger::kind::SkillTriggerKind;
use uma_race_sim::sim::skill::trigger::SkillTriggerCollection;
use uma_race_sim::sim::tick;

#[global_allocator]
static ALLOC: ArenaAllocator = ArenaAllocator;

struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.u64() % (hi - lo + 1) as u64) as i32
    }
    fn pick<'a, T>(&mut self, v: &'a [T]) -> &'a T {
        &v[(self.u64() % v.len() as u64) as usize]
    }
}

fn race_instances(data: &GameData) -> Vec<(i32, i32)> {
    let mut out = Vec::new();
    for ri in data.master.race_instance.values() {
        let Some(race) = data.master.race.get(&ri.race_id) else { continue };
        let Some(cs) = data.master.race_course_set.get(&race.course_set) else { continue };
        let path = lane_path_name(cs.race_track_id, cs.distance, cs.ground, cs.inout, 0);
        if data.course_paths.get(&path).is_some() && data.course_event_params.get(&cs.id.to_string()).is_some() {
            out.push((ri.id, cs.id));
        }
    }
    out.sort();
    out
}

fn synth_lobby(data: &GameData, instances: &[(i32, i32)], seed: u64, horses: usize) -> RaceInput {
    let mut r = Rng(seed);
    let &(race_instance_id, course_set_id) = r.pick(instances);
    let time = data.master.race_instance.get(&race_instance_id).map_or(2, |ri| ri.time.max(1));
    let mut skill_ids: Vec<i32> = data.skills.keys().copied().collect();
    skill_ids.sort();
    let n = if horses == 0 { r.range(9, 18) as usize } else { horses };
    let mut popularity: Vec<i32> = (1..=n as i32).collect();
    for i in (1..n).rev() {
        popularity.swap(i, (r.u64() % (i as u64 + 1)) as usize);
    }
    let horses = (0..n)
        .map(|i| {
            let style = r.range(1, 4);
            let mut proper_running_style = [0; 4];
            for (k, p) in proper_running_style.iter_mut().enumerate() {
                *p = if k as i32 + 1 == style { r.range(5, 8) } else { r.range(1, 8) };
            }
            let mut skills = Vec::new();
            for _ in 0..r.range(6, 30) {
                let id = *r.pick(&skill_ids);
                if !skills.iter().any(|s: &SkillInput| s.skill_id == id) {
                    skills.push(SkillInput { skill_id: id, level: r.range(1, 5) });
                }
            }
            HorseInput {
                chara_id: 1001 + r.range(0, 120),
                speed: r.range(600, 1800),
                stamina: r.range(400, 1600),
                pow: r.range(500, 1600),
                guts: r.range(300, 1400),
                wiz: r.range(300, 1500),
                running_style: style,
                motivation: r.range(1, 5),
                proper_distance: [r.range(3, 8), r.range(3, 8), r.range(3, 8), r.range(3, 8)],
                proper_running_style,
                proper_ground: [r.range(3, 8), r.range(3, 8)],
                skills,
                popularity: popularity[i],
                viewer_id: if i == 0 { 1 } else { 0 },
                frame_order: i as i32 + 1,
                ..Default::default()
            }
        })
        .collect();
    RaceInput {
        random_seed: r.u64() as i32,
        course_set_id,
        ground_condition: r.range(1, 4),
        weather: r.range(1, 4),
        season: r.range(1, 4),
        time,
        race_type: 8,
        horses,
        race_instance_id,
    }
}

#[derive(Default)]
struct Stats {
    races: u64,
    total_steps: u64,
    total_horse_steps: u64,
    // Skills
    total_skills_init: u64,
    enabled_skills_after_start: u64,
    total_details_after_start: u64,
    total_terms_after_start: u64,
    stateful_terms_after_start: u64,
    steps_with_any_skill_activation: u64,
    steps_with_any_timed_active_skill: u64,
    steps_with_any_cooldown_skill: u64,
    max_simultaneous_timed_active_details: usize,
    sum_timed_active_details_per_step: u64,
    sum_awake_skills_per_horse_step: u64,
    horse_steps_with_any_awake_skill: u64,
    horse_steps_with_timed_active_skill: u64,
    // Modifiers
    horse_steps_timed_guts_mod: u64,
    horse_steps_timed_pow_mod: u64,
    max_mods_per_horse: usize,
    max_mods_per_race: usize,
    sum_mods_per_horse: u64,
    sum_timed_mods_per_horse: u64,
    // Order & Overlap
    horse_steps_ocu_nonzero: u64,
    horse_steps_ocd_nonzero: u64,
    sum_ocu_nonzero_entries: u64,
    steps_all_lanes_below_1: u64,
    // AI / Physics
    horse_steps_rushed: u64,
    horse_steps_cf_near: u64,
    horse_steps_last_spurt_req: u64,
    horse_steps_finished: u64,
    // RNG
    init_rng_draws: u64,
    step_rng_draws: u64,
}

fn inspect_race(input: &RaceInput, data: &GameData, st: &mut Stats) {
    let mut race = race::init(input, data);
    race.record_frames = false;
    tick::start(&mut race);
    st.races += 1;
    let init_draws = race.rng.draws();
    st.init_rng_draws += init_draws;

    for h in &race.horses {
        st.total_skills_init += h.skill_manager.skills.len() as u64;
        for sk in &h.skill_manager.skills {
            if sk.is_activate_enable {
                st.enabled_skills_after_start += 1;
                for d in &sk.details {
                    let has_pre = matches!(d.pre_trigger, SkillTriggerCollection::Collection { .. });
                    let has_main = matches!(d.trigger, SkillTriggerCollection::Collection { .. });
                    if has_pre || has_main {
                        st.total_details_after_start += 1;
                        for c in [&d.pre_trigger, &d.trigger] {
                            let rng = c.range();
                            st.total_terms_after_start += rng.len() as u64;
                            for t in &h.skill_manager.triggers[rng] {
                                let impure = matches!(
                                    t.kind,
                                    SkillTriggerKind::RandomLotOtherActivate { .. }
                                        | SkillTriggerKind::HpEmptyOneTime { .. }
                                        | SkillTriggerKind::ChangeOrder
                                        | SkillTriggerKind::SameSkillHorseCount { .. }
                                        | SkillTriggerKind::ActivateOtherSkillDetail(_)
                                        | SkillTriggerKind::IsActivateAnySkill { .. }
                                        | SkillTriggerKind::LastStraightOneTime(_)
                                        | SkillTriggerKind::AllCornerRandom { is_initialized: false, .. }
                                        | SkillTriggerKind::FinalCornerLaterHalf { is_initialized: false, .. }
                                );
                                if impure {
                                    st.stateful_terms_after_start += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    loop {
        let done = tick::step(&mut race);
        st.total_steps += 1;

        let mut any_act_this_step = false;
        let mut timed_active_details_this_step = 0usize;
        let mut any_cd_this_step = false;
        let mut mods_this_race = 0usize;
        let mut all_below_1 = true;

        for h in &race.horses {
            st.total_horse_steps += 1;
            if h.is_finished {
                st.horse_steps_finished += 1;
            }
            if h.lane_distance >= 1.0 {
                all_below_1 = false;
            }
            if h.ai.temptation.is_temptation {
                st.horse_steps_rushed += 1;
            }
            if !h.compete_fight_near.is_empty() {
                st.horse_steps_cf_near += 1;
            }
            if h.ai.is_req_calc_last_spurt {
                st.horse_steps_last_spurt_req += 1;
            }
            if !h.skill_manager.prev_activated_details.is_empty() {
                any_act_this_step = true;
            }
            let mut h_timed_active = 0usize;
            let mut h_awake = 0u64;
            for sk in &h.skill_manager.skills {
                let mut sk_awake = false;
                if sk.cool_down_time > 0.0 {
                    any_cd_this_step = true;
                    sk_awake = true;
                }
                for d in &sk.details {
                    if d.is_activated && !d.is_time_infinite {
                        h_timed_active += 1;
                        sk_awake = true;
                    } else if d.is_activated && d.is_time_infinite {
                        // Infinite-duration passive: only needs work if it has additional_activate!
                        if d.abilities.iter().flatten().any(|a| !matches!(a.ability_additional_activate, uma_race_sim::sim::skill::ability::SkillAbilityAdditionalActivate::Null)) {
                            sk_awake = true;
                        }
                    } else if sk.is_activate_enable {
                        let c = if d.is_need_pre_trigger_check { &d.pre_trigger } else { &d.trigger };
                        if let SkillTriggerCollection::Collection { wake, .. } = c {
                            if (h.phase as i32) >= wake.phase && h.distance >= wake.distance {
                                sk_awake = true;
                            }
                        }
                    }
                }
                if sk_awake {
                    h_awake += 1;
                }
            }
            timed_active_details_this_step += h_timed_active;
            if h_timed_active > 0 {
                st.horse_steps_with_timed_active_skill += 1;
            }
            st.sum_awake_skills_per_horse_step += h_awake;
            if h_awake > 0 {
                st.horse_steps_with_any_awake_skill += 1;
            }

            // Modifiers
            let mcount: usize = h.skill_modifier_receiver.modifier.iter().map(|(_, v)| v.len()).sum();
            let timed_mcount: usize = h.skill_modifier_receiver.modifier.iter().flat_map(|(_, v)| v.iter()).filter(|m| !m.is_time_infinite).count();
            mods_this_race += mcount;
            st.sum_mods_per_horse += mcount as u64;
            st.sum_timed_mods_per_horse += timed_mcount as u64;
            if mcount > st.max_mods_per_horse {
                st.max_mods_per_horse = mcount;
            }
            let has_timed_guts = h.skill_modifier_receiver.modifier.iter().any(|(p, v)| *p == SkillModifierParam::Guts && v.iter().any(|m| !m.is_time_infinite));
            let has_timed_pow = h.skill_modifier_receiver.modifier.iter().any(|(p, v)| *p == SkillModifierParam::Power && v.iter().any(|m| !m.is_time_infinite));
            if has_timed_guts {
                st.horse_steps_timed_guts_mod += 1;
            }
            if has_timed_pow {
                st.horse_steps_timed_pow_mod += 1;
            }

            // Order cooldowns
            let ocu_n = h.order_change_counter_up.count_target_cool_down.iter().filter(|&&x| x > 0.0).count();
            let ocd_n = h.order_change_counter_down.count_target_cool_down.iter().filter(|&&x| x > 0.0).count();
            if ocu_n > 0 {
                st.horse_steps_ocu_nonzero += 1;
                st.sum_ocu_nonzero_entries += ocu_n as u64;
            }
            if ocd_n > 0 {
                st.horse_steps_ocd_nonzero += 1;
            }
        }

        if all_below_1 {
            st.steps_all_lanes_below_1 += 1;
        }
        if any_act_this_step {
            st.steps_with_any_skill_activation += 1;
        }
        if timed_active_details_this_step > 0 {
            st.steps_with_any_timed_active_skill += 1;
        }
        if any_cd_this_step {
            st.steps_with_any_cooldown_skill += 1;
        }
        st.sum_timed_active_details_per_step += timed_active_details_this_step as u64;
        if timed_active_details_this_step > st.max_simultaneous_timed_active_details {
            st.max_simultaneous_timed_active_details = timed_active_details_this_step;
        }
        if mods_this_race > st.max_mods_per_race {
            st.max_mods_per_race = mods_this_race;
        }

        if done {
            break;
        }
    }
    st.step_rng_draws += race.rng.draws() - init_draws;
    tick::finish(&mut race);
}

fn print_stats(label: &str, st: &Stats) {
    let r = st.races as f64;
    let s = st.total_steps as f64;
    let hs = st.total_horse_steps as f64;
    println!("=== {label} ({} races, avg {:.1} steps/race) ===", st.races, s / r);
    println!("  Skills/race: init={:.1}, enabled_after_start={:.1} ({:.1}%)", st.total_skills_init as f64 / r, st.enabled_skills_after_start as f64 / r, 100.0 * st.enabled_skills_after_start as f64 / st.total_skills_init as f64);
    println!("  Active details/race after start: {:.1}, terms: {:.1}, stateful terms: {:.1} ({:.1}%)", st.total_details_after_start as f64 / r, st.total_terms_after_start as f64 / r, st.stateful_terms_after_start as f64 / r, 100.0 * st.stateful_terms_after_start as f64 / st.total_terms_after_start.max(1) as f64);
    println!("  Steps w/ ANY skill activation: {:.2}%", 100.0 * st.steps_with_any_skill_activation as f64 / s);
    println!("  Steps w/ ANY timed active sk:  {:.2}% (avg {:.2}/step, max simultaneous: {})", 100.0 * st.steps_with_any_timed_active_skill as f64 / s, st.sum_timed_active_details_per_step as f64 / s, st.max_simultaneous_timed_active_details);
    println!("  Steps w/ ANY cooldown skill:   {:.2}%", 100.0 * st.steps_with_any_cooldown_skill as f64 / s);
    println!("  Horse-steps w/ ANY awake skill:{:.2}% (avg {:.2} awake skills/horse-step)", 100.0 * st.horse_steps_with_any_awake_skill as f64 / hs, st.sum_awake_skills_per_horse_step as f64 / hs);
    println!("  Horse-steps w/ timed active:   {:.2}%", 100.0 * st.horse_steps_with_timed_active_skill as f64 / hs);
    println!("  Modifiers: avg/horse={:.2} (timed={:.2}), max/horse={}, max/race={}", st.sum_mods_per_horse as f64 / hs, st.sum_timed_mods_per_horse as f64 / hs, st.max_mods_per_horse, st.max_mods_per_race);
    println!("  Horse-steps w/ TIMED Guts mod: {:.2}%, TIMED Pow mod: {:.2}%", 100.0 * st.horse_steps_timed_guts_mod as f64 / hs, 100.0 * st.horse_steps_timed_pow_mod as f64 / hs);
    println!("  Horse-steps w/ ocu_cd>0: {:.2}% (avg {:.2} entries/hs), ocd_cd>0: {:.2}%", 100.0 * st.horse_steps_ocu_nonzero as f64 / hs, st.sum_ocu_nonzero_entries as f64 / hs, 100.0 * st.horse_steps_ocd_nonzero as f64 / hs);
    println!("  Steps w/ all lanes < 1.0: {:.2}%", 100.0 * st.steps_all_lanes_below_1 as f64 / s);
    println!("  Horse-steps rushed: {:.2}%, cf_near>0: {:.2}%, finished: {:.2}%", 100.0 * st.horse_steps_rushed as f64 / hs, 100.0 * st.horse_steps_cf_near as f64 / hs, 100.0 * st.horse_steps_finished as f64 / hs);
    println!("  RNG draws/race: init={:.1}, stepping={:.1} ({:.2}/step)", st.init_rng_draws as f64 / r, st.step_rng_draws as f64 / r, st.step_rng_draws as f64 / s);
}

fn main() {
    let data = GameData::load(Path::new(DATA_DIR), DataEra::default()).unwrap();
    let instances = race_instances(&data);
    let _arena = ThreadArena::attach();

    // 1. Exact gpu_bench lobby (seed 0, 10 horses) over 64 race seeds
    let mut base = synth_lobby(&data, &instances, 0, 10);
    println!("Benchmark lobby: course_set {}, {} runners", base.course_set_id, base.horses.len());

    // Measure pure CPU speed first (no stats overhead)
    let n_bench = 64;
    let t0 = Instant::now();
    for k in 0..n_bench {
        base.random_seed = 1 + k;
        let _scope = unsafe { arena::open_scope() };
        let mut r = race::init(&base, &data);
        r.record_frames = false;
        tick::start(&mut r);
        while !tick::step(&mut r) {}
        tick::finish(&mut r);
    }
    let dt = t0.elapsed().as_secs_f64();
    println!("CPU 1-thread baseline (lobby 0, {n_bench} seeds): {:.2} ms/race ({:.1} races/s)", dt * 1e3 / n_bench as f64, n_bench as f64 / dt);

    // Measure multi-thread CPU speed (all threads)
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let n_mt = 512usize;
    let t0 = Instant::now();
    std::thread::scope(|sc| {
        let per = n_mt.div_ceil(threads);
        for t in 0..threads {
            let start = t * per;
            let end = (start + per).min(n_mt);
            let base = &base;
            let data = &data;
            sc.spawn(move || {
                let _arena = ThreadArena::attach();
                let mut x = base.clone();
                for k in start..end {
                    x.random_seed = 1 + k as i32;
                    let _scope = unsafe { arena::open_scope() };
                    let mut r = race::init(&x, data);
                    r.record_frames = false;
                    tick::start(&mut r);
                    while !tick::step(&mut r) {}
                    tick::finish(&mut r);
                }
            });
        }
    });
    let dt_mt = t0.elapsed().as_secs_f64();
    println!("CPU {threads}-thread baseline (lobby 0, {n_mt} seeds): {:.1} races/s ({:.2} s)", n_mt as f64 / dt_mt, dt_mt);

    let mut st = Stats::default();
    for k in 0..32 {
        base.random_seed = 1 + k;
        let _scope = unsafe { arena::open_scope() };
        inspect_race(&base, &data, &mut st);
    }
    print_stats("Single lobby 0 (32 seeds)", &st);

    let mut st2 = Stats::default();
    for l in 0..32u64 {
        let x = synth_lobby(&data, &instances, 1000 + l, 0);
        let _scope = unsafe { arena::open_scope() };
        inspect_race(&x, &data, &mut st2);
    }
    print_stats("32 diverse lobbies (9..18 horses)", &st2);
}
