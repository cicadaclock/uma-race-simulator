//! Many races on the GPU for the app, each result bit for bit the CPU's ([`crate::sim::simulate`]'s `results`).
//!
//! ```ignore
//! let gpu = Gpu::new()?;
//! let sim = GpuSim::new(&gpu, &data)?; // builds the kernels (from the pipeline cache after the first time)
//! let results = sim.results(&inputs)?; // per race, per horse, in input order
//! ```
//!
//! The races run in batches as large as memory allows ([`run::batch_lanes`]); the CPU builds batch b + 1 while the
//! GPU runs batch b. Races the GPU does not run go to the CPU: pre-July-2026 data (its pacemaker update is not
//! ported) and the analysis hook `muted_mechanics`. So does any race the GPU
//! flags (`gpu_fault`: a pool or list overflow, a skill state access out of range, a refinement that did not settle)
//! or does not finish, so a flagged race never comes back wrong.
//!
//! The GPU is fastest on many seeds of few lobbies. The lanes of a subgroup (32 or 64) share each pass of the skill
//! kernels only if they have the same skills, so the races are run grouped by lobby whatever order they come in;
//! a call with a different lobby in every race still works, with the skill stages many times slower. Races of
//! similar course length share a batch, since a batch runs until its longest race ends.
//!
//! Building the races is the CPU's part, and it is five times faster when the program's global allocator is
//! [`crate::arena::ArenaAllocator`] (each race then comes from one region, released at once).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use super::init::{GpuInitializer, LobbyTemplate};
use super::layout;
use super::pack;
use super::run::{self, BatchWriter, Lanes, Runner, Shared, Staged, Staging};
use super::{Buffer, Gpu};
use crate::api::{HorseResult, RaceInput};
use crate::arena::{self, ThreadArena};
use crate::data::GameData;
use crate::sim::{self, race, tick};

type Result<T> = std::result::Result<T, String>;

/// What [`GpuSim::results`] did.
#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    /// Races run on the GPU (flagged ones included), and in how many batches.
    pub gpu_races: usize,
    pub batches: usize,
    /// Races the GPU does not run ([`needs_cpu`]), run on the CPU.
    pub cpu_races: usize,
    /// GPU races flagged (gpu_fault) or not finished, and run again on the CPU.
    pub faulted: usize,
    /// Distinct lobbies among the GPU's races (races that differ only by seed are one lobby).
    pub lobbies: usize,
    /// Lanes per batch.
    pub batch: usize,
    /// Time building and laying out races on the CPU, and stepping on the GPU.
    pub build: Duration,
    pub steps: Duration,
}

/// Whether a race must run on the CPU: pre-July-2026 data, or the analysis hook the GPU does not have.
pub fn needs_cpu(data: &GameData, x: &RaceInput) -> bool {
    data.era.pre_2026_07_courses || x.horses.iter().any(|h| h.muted_mechanics != 0)
}

/// A skill of a horse with its counts over a race: skill events (each detail activation) and effect spans (each
/// activation of a detail that activates the skill).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkillCount {
    pub skill_id: i32,
    pub events: u32,
    pub spans: u32,
}

/// What a horse did in a race beyond its results.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HorseOutcome {
    /// Every skill of the horse, in its skill order.
    pub skills: Vec<SkillCount>,
    /// The total length of its rushed spans.
    pub rushed_seconds: f32,
    /// With `HorseInput::track_positioning`, [`crate::sim::Horse::positioning_bits`]: bit k set when the horse
    /// entered phase k + 1 ahead of every other horse of its running style.
    pub positioning_bits: u32,
}

/// A race's results and what each horse did beyond them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RaceOutcome {
    pub results: Vec<HorseResult>,
    pub horses: Vec<HorseOutcome>,
}

/// A race run to its end on the CPU, as [`GpuSim::outcomes`] gives it.
pub fn cpu_outcome(x: &RaceInput, data: &GameData) -> RaceOutcome {
    let mut r = start_race(x, data);
    while !tick::step(&mut r) {}
    tick::finish(&mut r);
    let horses = (0..r.horses.len())
        .map(|h| HorseOutcome {
            skills: super::skills::skill_counts(&r, h),
            rushed_seconds: pack::rushed_seconds(&r, h),
            positioning_bits: r.horses[h].positioning_bits,
        })
        .collect();
    RaceOutcome { results: r.recorder.results.clone(), horses }
}

/// The GPU, its kernels and the race parameters, ready to run races of one data set.
pub struct GpuSim<'g> {
    gpu: &'g Gpu,
    data: &'g GameData,
    runner: Runner<'g>,
    /// The kernels built with live slots, for calls with a live skill (built on the first).
    live_runner: std::sync::OnceLock<Runner<'g>>,
    /// GPU-side race initializer (built upfront with `runner`).
    initializer: GpuInitializer<'g>,
    params: Buffer<'g>,
    /// CPU threads that build races (default: all but one, which feeds the GPU) and run the CPU's races.
    pub threads: usize,
    /// Lanes per batch (None: as many as fit, [`run::batch_lanes`]).
    pub batch: Option<usize>,
}

/// What makes two races the same lobby for grouping: everything a skill program is built from, but not the seed.
/// Only an ordering hint: lanes that turn out to have different programs still run correctly.
fn lobby_key(x: &RaceInput) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (x.course_set_id, x.ground_condition, x.weather, x.season, x.time, x.race_type, x.race_instance_id, x.horses.len()).hash(&mut h);
    for r in &x.horses {
        (r.chara_id, r.speed, r.stamina, r.pow, r.guts, r.wiz, r.running_style, r.motivation, r.team_id, r.popularity).hash(&mut h);
        (r.proper_distance, r.proper_running_style, r.proper_ground, r.final_grade, r.fan_count, r.single_mode_win_count).hash(&mut h);
        r.wiz_alt.map(|w| (w.wiz, w.mechanics)).hash(&mut h);
        (&r.observed_skills, &r.muted_skills, r.track_positioning).hash(&mut h);
        for s in &r.skills {
            (s.skill_id, s.level).hash(&mut h);
        }
    }
    h.finish()
}

/// Like [`lobby_key`], excluding each horse's last observed non-silent skill (the candidate live skill) and
/// observation lists, to detect when multiple lobbies differ only by a trial skill and benefit from `UMA_LIVE_SLOTS`.
fn base_lobby_key(x: &RaceInput) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (x.course_set_id, x.ground_condition, x.weather, x.season, x.time, x.race_type, x.race_instance_id, x.horses.len()).hash(&mut h);
    for r in &x.horses {
        (r.chara_id, r.speed, r.stamina, r.pow, r.guts, r.wiz, r.running_style, r.motivation, r.team_id, r.popularity).hash(&mut h);
        (r.proper_distance, r.proper_running_style, r.proper_ground, r.final_grade, r.fan_count, r.single_mode_win_count).hash(&mut h);
        r.wiz_alt.map(|w| (w.wiz, w.mechanics)).hash(&mut h);
        (&r.muted_skills, r.track_positioning).hash(&mut h);
        let live_id = r.observed_skills.iter().rev().find(|id| !r.muted_skills.contains(id)).copied();
        for &id in &r.observed_skills {
            if Some(id) != live_id {
                id.hash(&mut h);
            }
        }
        for s in &r.skills {
            if Some(s.skill_id) != live_id {
                (s.skill_id, s.level).hash(&mut h);
            }
        }
    }
    h.finish()
}

/// Whether an error is the device or the system running out of memory.
fn out_of_memory(e: &str) -> bool {
    e.contains("OUT_OF_DEVICE_MEMORY")
        || e.contains("OUT_OF_HOST_MEMORY")
        || e.contains("no suitable memory type")
        || e.contains("past the device's limit")
}

/// The result fields the GPU keeps, by plane; only `running_style` and `skill_ids` are static per lobby.
const RESULT_PLANES: [layout::Field; 9] = [
    layout::H_FINISH_ORDER,
    layout::H_FINISH_TIME_RAW,
    layout::H_FINISH_TIME_SCALED,
    layout::H_FINISH_TIME_DIFF_FROM_PREV,
    layout::H_DELAY_TIME_SAVED,
    layout::H_LS_START_DISTANCE,
    layout::H_GUTS_ORDER,
    layout::H_WIZ_ORDER,
    layout::H_DEFEAT,
];

/// A horse's results that do not change after `tick::start`: the start delay, the Wit order and the entry style; and
/// its skill ids, whose counters lead the lane's skill state in this order.
/// How a call's races are batched: its kernels, lanes per batch, and the skill state each lane and the batch may hold.
#[derive(Clone, Copy)]
struct Plan<'a, 'g> {
    runner: &'a Runner<'g>,
    batch: usize,
    skill_words: usize,
    max_skill_bytes: u64,
    allow_live: bool,
}

#[derive(Clone, Default)]
struct Fixed {
    running_style: i32,
    skill_ids: Vec<i32>,
}

impl<'g> GpuSim<'g> {
    pub fn new(gpu: &'g Gpu, data: &'g GameData) -> Result<GpuSim<'g>> {
        let runner = Runner::new(gpu)?;
        let initializer = GpuInitializer::new(gpu)?;
        let params = gpu.upload(&pack::pack_params(&data.param).words)?;
        let threads = thread::available_parallelism().map_or(4, |n| n.get());
        Ok(GpuSim {
            gpu,
            data,
            runner,
            live_runner: std::sync::OnceLock::new(),
            initializer,
            params,
            threads,
            batch: None,
        })
    }

    /// Each race's results, in input order: what `sim::simulate(x, data).results` gives, bit for bit.
    pub fn results(&self, inputs: &[RaceInput]) -> Result<Vec<Vec<HorseResult>>> {
        self.results_with_report(inputs).map(|r| r.0)
    }

    /// [`GpuSim::results`], and what ran where.
    pub fn results_with_report(&self, inputs: &[RaceInput]) -> Result<(Vec<Vec<HorseResult>>, Report)> {
        let (outcomes, report) = self.run(inputs, false)?;
        Ok((outcomes.into_iter().map(|o| o.results).collect(), report))
    }

    /// Each race's results and what each horse did beyond them, in input order: what [`cpu_outcome`] gives, bit for
    /// bit.
    pub fn outcomes_with_report(&self, inputs: &[RaceInput]) -> Result<(Vec<RaceOutcome>, Report)> {
        self.run(inputs, true)
    }

    /// The races, with the outcomes beyond the results only when `outcomes` is set.
    fn run(&self, inputs: &[RaceInput], outcomes: bool) -> Result<(Vec<RaceOutcome>, Report)> {
        let mut out: Vec<RaceOutcome> = vec![RaceOutcome::default(); inputs.len()];
        let mut report = Report::default();
        let (gpu_idx, cpu_idx): (Vec<usize>, Vec<usize>) = (0..inputs.len()).partition(|&k| !needs_cpu(self.data, &inputs[k]));
        report.gpu_races = gpu_idx.len();
        report.cpu_races = cpu_idx.len();
        let mut redo = cpu_idx;
        if !gpu_idx.is_empty() {
            // Grouped by lobby, the lobbies by course length (then by first appearance); input order within a lobby.
            let keys: Vec<u64> = par_map(&gpu_idx, self.threads, |&k| lobby_key(&inputs[k]));
            let mut first: HashMap<u64, usize> = HashMap::new();
            for (n, &key) in keys.iter().enumerate() {
                first.entry(key).or_insert(n);
            }
            report.lobbies = first.len();
            // Only enable UMA_LIVE_SLOTS when at least two distinct lobbies share a base lobby (skill trial sweep):
            // otherwise each lobby already has its own program, and live slots only bloat skill state & hurt scalarization.
            let mut live_bases: HashMap<u64, u64> = HashMap::new();
            let mut live = false;
            for (&key, &n) in &first {
                let x = &inputs[gpu_idx[n]];
                if x.horses.iter().any(|h| h.observed_skills.iter().any(|id| !h.muted_skills.contains(id))) {
                    let bk = base_lobby_key(x);
                    if let Some(&prev_key) = live_bases.get(&bk) {
                        if prev_key != key {
                            live = true;
                            break;
                        }
                    } else {
                        live_bases.insert(bk, key);
                    }
                }
            }
            // The largest skill state among up to 16 of the lobbies (a larger one later grows the staging buffer).
            let mut samples: Vec<usize> = first.values().map(|&n| gpu_idx[n]).collect();
            samples.sort();
            let samples: Vec<usize> = samples.iter().step_by(samples.len().div_ceil(16)).copied().collect();
            let skill_words = par_map(&samples, self.threads, |&k| {
                // (A race that cannot be packed counts for nothing here; `build_into` gives it to the CPU.)
                std::panic::catch_unwind(|| {
                    let r = start_race(&inputs[k], self.data);
                    if pack::fits(&r) { super::skills::pack_skills_opts(&r, false, live).state.len() } else { 0 }
                })
                .unwrap_or(0)
            })
            .into_iter()
            .max()
            .unwrap_or(1);
            let observed = gpu_idx.iter().any(|&k| inputs[k].horses.iter().any(|h| !h.observed_skills.is_empty()));
            let runner = self.runner_for(live)?;
            let max_skill_bytes = run::skill_state_bytes(self.gpu, observed);
            // Room for lanes a little larger than the sampled ones, which the batch is sized with.
            let skill_words = skill_words + skill_words / 8;
            let mut gpu_lanes = gpu_idx;
            if first.len() > 1 {
                let distance = |k: usize| self.data.master.race_course_set.get(&inputs[k].course_set_id).map_or(0, |c| c.distance);
                let mut order: Vec<usize> = (0..gpu_lanes.len()).collect();
                order.sort_by_key(|&n| (distance(gpu_lanes[n]), inputs[gpu_lanes[n]].horses.len(), first[&keys[n]], n));
                let sorted_keys: Vec<u64> = order.iter().map(|&n| keys[n]).collect();
                gpu_lanes = order.iter().map(|&n| gpu_lanes[n]).collect();
                // Wave32 lobby alignment: when running many diverse lobbies with <32 seeds each, pad each lobby's
                // run to a multiple of 32 lanes (dummy R_RACE_DONE=1 lanes) so every Wave32 holds one lobby.
                if !live && self.batch.is_none() {
                    let max_batch = run::batch_lanes(self.gpu, skill_words, max_skill_bytes);
                    let mut padded: Vec<usize> = Vec::with_capacity(gpu_lanes.len());
                    let mut i = 0;
                    while i < gpu_lanes.len() {
                        let key = sorted_keys[i];
                        let start = i;
                        while i < gpu_lanes.len() && sorted_keys[i] == key {
                            padded.push(gpu_lanes[i]);
                            i += 1;
                        }
                        let rem = (i - start) % 32;
                        if rem != 0 {
                            padded.resize(padded.len() + (32 - rem), PAD_LANE);
                        }
                    }
                    if padded.len() <= max_batch && padded.len() <= 5 * gpu_lanes.len() {
                        gpu_lanes = padded;
                    }
                }
            }
            let mut batch =
                self.batch.unwrap_or_else(|| run::batch_lanes(self.gpu, skill_words, max_skill_bytes)).min(gpu_lanes.len()).max(1);
            let flagged = loop {
                let mut r = Report::default();
                let plan = Plan { runner, batch, skill_words, max_skill_bytes, allow_live: live };
                match self.run_gpu(inputs, &gpu_lanes, &plan, outcomes, &mut out, &mut r) {
                    Ok(f) => {
                        (report.batches, report.build, report.steps, report.batch) = (r.batches, r.build, r.steps, batch);
                        break f;
                    }
                    // Not enough memory for this batch size (another program may hold some): half of it.
                    Err(e) if out_of_memory(&e) && batch > 1024 => batch = (batch / 2).next_multiple_of(64),
                    Err(e) => return Err(e),
                }
            };
            report.faulted = flagged.len();
            redo.extend(flagged);
        }
        // The CPU's share, on every thread.
        let done: Vec<(usize, RaceOutcome)> = par_map(&redo, self.threads, |&k| {
            let outcome = if outcomes {
                cpu_outcome(&inputs[k], self.data)
            } else {
                RaceOutcome { results: sim::simulate(&inputs[k], self.data).results, horses: Vec::new() }
            };
            (k, outcome)
        });
        for (k, o) in done {
            out[k] = o;
        }
        Ok((out, report))
    }

    /// The kernels for a call: with live slots if a race may have a live skill (`live`).
    fn runner_for(&self, live: bool) -> Result<&Runner<'g>> {
        if !live {
            return Ok(&self.runner);
        }
        if let Some(r) = self.live_runner.get() {
            return Ok(r);
        }
        let r = Runner::with_options(self.gpu, &[], true)?;
        Ok(self.live_runner.get_or_init(|| r))
    }

    /// The races `idx` on the GPU in batches as `plan` sizes them, into `out`; returns the flagged ones.
    fn run_gpu(
        &self,
        inputs: &[RaceInput],
        idx: &[usize],
        plan: &Plan<'_, 'g>,
        outcomes: bool,
        out: &mut [RaceOutcome],
        report: &mut Report,
    ) -> Result<Vec<usize>> {
        if !plan.allow_live {
            return self.run_gpu_init(inputs, idx, plan, outcomes, out, report);
        }
        let Plan { runner, batch, skill_words, max_skill_bytes, allow_live } = *plan;
        let builders = self.threads.saturating_sub(1).max(1);
        let shared = Shared::default();
        let batches: Vec<&[usize]> = idx.chunks(batch).collect();
        report.batches = batches.len();
        let mut staging = Staging::new(self.gpu, batch, skill_words, max_skill_bytes)?;
        let mut flagged = Vec::new();
        let t = Instant::now();
        let mut next = Some(self.build(inputs, batches[0], &mut staging, &shared, builders, allow_live)?);
        report.build += t.elapsed();
        let data = self.data;
        let mut prev: Option<Lanes> = None;
        for b in 0..batches.len() {
            let (staged, fixed) = next.take().unwrap();
            // The leading skill state words that hold the lanes' counters.
            let counter_words = if outcomes { fixed.iter().map(|f| 2 * f.iter().map(|h| h.skill_ids.len()).sum::<usize>()).max().unwrap_or(0) } else { 0 };
            let dev = runner.upload_staged(&staging, &staged, prev.take())?;
            drop(staged);
            let (st, sk) = staging.words_mut();
            let (result, built) = thread::scope(|sc| {
                // The next batch builds while the GPU runs this one.
                let pending = batches.get(b + 1).map(|&nb| {
                    let shared = &shared;
                    sc.spawn(move || {
                        let t = Instant::now();
                        let r = build_into(data, inputs, nb, st, sk, shared, builders, allow_live);
                        (r, t.elapsed())
                    })
                });
                let t = Instant::now();
                let r = self.run_batch(runner, &dev, counter_words);
                report.steps += t.elapsed();
                let built = pending.map(|h| h.join().expect("a builder panicked"));
                (r, built)
            });
            let planes = result?;
            if let Some((r, d)) = built {
                report.build += d;
                next = Some(match r {
                    Ok(x) => x,
                    // It did not fit: a larger buffer, and the batch again.
                    Err(_) => self.build(inputs, batches[b + 1], &mut staging, &shared, builders, allow_live)?,
                });
            }
            let lanes = dev.lanes;
            for (l, &k) in batches[b].iter().enumerate() {
                if k == PAD_LANE {
                    continue;
                }
                if planes.fault[l] != 0 || planes.done[l] == 0 {
                    flagged.push(k);
                    continue;
                }
                let at = |p: usize, h: usize| planes.result[p][h * lanes + l];
                out[k].results = (0..inputs[k].horses.len())
                    .map(|h| {
                        let f = &fixed[l][h];
                        HorseResult {
                            finish_order: at(0, h) as i32,
                            finish_time_raw: f32::from_bits(at(1, h)),
                            finish_time_scaled: f32::from_bits(at(2, h)),
                            finish_diff_time: f32::from_bits(at(3, h)),
                            start_delay_time: f32::from_bits(at(4, h)),
                            last_spurt_start_distance: f32::from_bits(at(5, h)),
                            guts_order: at(6, h) as i32,
                            wiz_order: at(7, h) as i32,
                            running_style: f.running_style,
                            defeat: at(8, h) as i32,
                        }
                    })
                    .collect();
                if outcomes {
                    let mut word = 0;
                    out[k].horses = fixed[l]
                        .iter()
                        .enumerate()
                        .map(|(h, f)| {
                            let skills = f
                                .skill_ids
                                .iter()
                                .map(|&skill_id| {
                                    let count = |w: usize| planes.counters[w * lanes + l];
                                    let c = SkillCount { skill_id, events: count(word), spans: count(word + 1) };
                                    word += 2;
                                    c
                                })
                                .collect();
                            HorseOutcome {
                                skills,
                                rushed_seconds: f32::from_bits(planes.rushed_seconds[h * lanes + l]),
                                positioning_bits: planes.positioning_bits[h * lanes + l],
                            }
                        })
                        .collect();
                }
            }
            prev = Some(dev);
        }
        Ok(flagged)
    }

    /// GPU-side initialization path (`!allow_live`): builds one CPU [`LobbyTemplate`] per unique lobby in parallel,
    /// uploads only templates + per-lane seeds, initializes lanes on the GPU, and steps them.
    fn run_gpu_init(
        &self,
        inputs: &[RaceInput],
        idx: &[usize],
        plan: &Plan<'_, 'g>,
        outcomes: bool,
        out: &mut [RaceOutcome],
        report: &mut Report,
    ) -> Result<Vec<usize>> {
        let Plan { runner, batch, max_skill_bytes, .. } = *plan;
        let init = &self.initializer;
        let shared = Shared::default();
        let batches: Vec<&[usize]> = idx.chunks(batch).collect();
        report.batches = batches.len();

        // Discover unique lobbies across all batches and build one template per distinct lobby in parallel.
        let t_tpl = Instant::now();
        let mut key_to_tid: HashMap<u64, usize> = HashMap::new();
        let mut reps: Vec<usize> = Vec::new();
        let mut lane_tid: Vec<Option<usize>> = Vec::with_capacity(idx.len());
        for &k in idx {
            if k == PAD_LANE {
                lane_tid.push(None);
                continue;
            }
            let key = lobby_key(&inputs[k]);
            let tid = *key_to_tid.entry(key).or_insert_with(|| {
                let id = reps.len();
                reps.push(k);
                id
            });
            lane_tid.push(Some(tid));
        }
        let data = self.data;
        let templates: Vec<Option<LobbyTemplate>> = par_map(&reps, self.threads, |&k| {
            let _arena = ThreadArena::attach();
            // Template outlives the arena scope, so build outside arena.
            arena::outside(|| LobbyTemplate::build(&inputs[k], data, false, &shared))
        });
        report.build += t_tpl.elapsed();

        let mut flagged = Vec::new();
        let mut prev: Option<Lanes> = None;
        let mut offset = 0usize;
        for b_lanes in &batches {
            let mut batch_tids: Vec<usize> = Vec::new();
            let mut global_to_local: HashMap<usize, usize> = HashMap::new();
            let mut lane_specs: Vec<(i32, Option<usize>)> = Vec::with_capacity(b_lanes.len());
            for (j, &k) in b_lanes.iter().enumerate() {
                if k == PAD_LANE {
                    lane_specs.push((0, None));
                    continue;
                }
                let gtid = lane_tid[offset + j].unwrap();
                if templates[gtid].is_none() {
                    flagged.push(k);
                    lane_specs.push((0, None));
                    continue;
                }
                let ltid = *global_to_local.entry(gtid).or_insert_with(|| {
                    let id = batch_tids.len();
                    batch_tids.push(gtid);
                    id
                });
                lane_specs.push((inputs[k].random_seed, Some(ltid)));
            }
            // Borrow-free slice of Option<LobbyTemplate> for this batch (move out temporarily or slice directly).
            let batch_templates_all = if batch_tids.len() == templates.len() {
                None
            } else {
                Some(batch_tids)
            };
            let t_init = Instant::now();
            let (dev, _, _init_gpu_dt) = if let Some(btids) = &batch_templates_all {
                // Remap lane_specs directly to global template indices when reusing full slice: simpler and zero-copy!
                let global_specs: Vec<(i32, Option<usize>)> = lane_specs
                    .iter()
                    .map(|&(seed, opt_l)| (seed, opt_l.map(|l| btids[l])))
                    .collect();
                init.init_batch(&templates, &global_specs, &self.params, max_skill_bytes, prev.take())?
            } else {
                let global_specs: Vec<(i32, Option<usize>)> = b_lanes
                    .iter()
                    .enumerate()
                    .map(|(j, &k)| {
                        if k == PAD_LANE {
                            (0, None)
                        } else {
                            let gtid = lane_tid[offset + j].unwrap();
                            if templates[gtid].is_some() { (inputs[k].random_seed, Some(gtid)) } else { (0, None) }
                        }
                    })
                    .collect();
                init.init_batch(&templates, &global_specs, &self.params, max_skill_bytes, prev.take())?
            };
            report.build += t_init.elapsed();

            let counter_words = if outcomes {
                b_lanes
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &k)| (k != PAD_LANE).then_some(lane_tid[offset + j]).flatten())
                    .filter_map(|gtid| templates[gtid].as_ref())
                    .map(|t| 2 * t.horse_meta.iter().map(|h| h.skill_ids.len()).sum::<usize>())
                    .max()
                    .unwrap_or(0)
            } else {
                0
            };
            let t_step = Instant::now();
            let planes = self.run_batch(runner, &dev, counter_words)?;
            report.steps += t_step.elapsed();

            let lanes = dev.lanes;
            for (l, &k) in b_lanes.iter().enumerate() {
                if k == PAD_LANE {
                    continue;
                }
                let gtid = lane_tid[offset + l].unwrap();
                let Some(tpl) = templates[gtid].as_ref() else {
                    continue;
                };
                if planes.fault[l] != 0 || planes.done[l] == 0 {
                    flagged.push(k);
                    continue;
                }
                let at = |p: usize, h: usize| planes.result[p][h * lanes + l];
                out[k].results = (0..inputs[k].horses.len())
                    .map(|h| HorseResult {
                        finish_order: at(0, h) as i32,
                        finish_time_raw: f32::from_bits(at(1, h)),
                        finish_time_scaled: f32::from_bits(at(2, h)),
                        finish_diff_time: f32::from_bits(at(3, h)),
                        start_delay_time: f32::from_bits(at(4, h)),
                        last_spurt_start_distance: f32::from_bits(at(5, h)),
                        guts_order: at(6, h) as i32,
                        wiz_order: at(7, h) as i32,
                        running_style: tpl.horse_meta[h].running_style,
                        defeat: at(8, h) as i32,
                    })
                    .collect();
                if outcomes {
                    let mut word = 0;
                    out[k].horses = tpl
                        .horse_meta
                        .iter()
                        .enumerate()
                        .map(|(h, meta)| {
                            let skills = meta
                                .skill_ids
                                .iter()
                                .map(|&skill_id| {
                                    let count = |w: usize| planes.counters[w * lanes + l];
                                    let c = SkillCount { skill_id, events: count(word), spans: count(word + 1) };
                                    word += 2;
                                    c
                                })
                                .collect();
                            HorseOutcome {
                                skills,
                                rushed_seconds: f32::from_bits(planes.rushed_seconds[h * lanes + l]),
                                positioning_bits: planes.positioning_bits[h * lanes + l],
                            }
                        })
                        .collect();
                }
            }
            prev = Some(dev);
            offset += b_lanes.len();
        }
        Ok(flagged)
    }

    /// Lays out the races `idx` in `staging`, growing it if a skill state does not fit.
    fn build(&self, inputs: &[RaceInput], idx: &[usize], staging: &mut Staging<'g>, shared: &Shared, threads: usize, allow_live: bool) -> Result<(Staged, Vec<Vec<Fixed>>)> {
        loop {
            let (st, sk) = staging.words_mut();
            match build_into(self.data, inputs, idx, st, sk, shared, threads, allow_live) {
                Ok(x) => return Ok(x),
                Err(need) => {
                    *staging = Staging::new(self.gpu, staging.lanes.max(idx.len()), need + need / 4, staging.max_skill_bytes)?
                }
            }
        }
    }

    /// Steps the batch until every race has ended (or [`MAX_STEPS`]: a race still running then goes to the CPU);
    /// its result planes, fault flags and whether each race ended, and with `counter_words` the analysis outputs.
    fn run_batch(&self, runner: &Runner<'g>, dev: &Lanes, counter_words: usize) -> Result<Planes> {
        let do_prof = std::env::var_os("UMA_GPU_PROFILE").is_some();
        if do_prof {
            eprintln!(
                "[profile] lanes={} skill_words={} ({:.1} KB/lane) programs={:.1} MB",
                dev.lanes,
                dev.skill_words,
                dev.skill_words as f64 * 4.0 / 1024.0,
                dev.programs.size as f64 / (1024.0 * 1024.0),
            );
        }
        let mut pace = Duration::ZERO;
        let mut steps = 0u32;
        let (mut done_cnt, mut lane_offset, mut groups) = dev.active_range(self.gpu)?;
        while steps < MAX_STEPS && done_cnt < dev.lanes {
            // Once races start finishing (or on distance-sorted multi-lobby batches), check every 100 steps to
            // shrink the active workgroup slice faster.
            let chunk = if do_prof { 200 } else if done_cnt > 0 { 100 } else { 200 };
            if do_prof && (steps == 0 || steps == 600 || steps == 1200 || steps == 1800) {
                let per = runner.profile_range(dev, &self.params, chunk, lane_offset, groups)?;
                let sum: Duration = per.iter().map(|p| p.1).sum();
                let items: Vec<String> = per.iter().map(|(n, d)| format!("{n}:{:.0}us", d.as_secs_f64() * 1e6 / chunk as f64)).collect();
                eprintln!("[profile] step {steps:4} (wgs={groups}): total={:.0}us/step | {}", sum.as_secs_f64() * 1e6 / chunk as f64, items.join(" "));
            } else {
                runner.steps_paced_range(dev, &self.params, chunk, Duration::from_millis(250), &mut pace, lane_offset, groups)?;
            }
            steps += chunk;
            (done_cnt, lane_offset, groups) = dev.active_range(self.gpu)?;
            if do_prof {
                eprintln!("[profile] after step {steps:4}: done={done_cnt}/{} (active wgs={groups}, offset={lane_offset})", dev.lanes);
            }
        }
        let m = layout::MAX_HORSES;
        let mut result = Vec::new();
        for f in RESULT_PLANES {
            result.push(dev.read_planes(self.gpu, f.horse(0), m)?);
        }
        let fault = dev.read_planes(self.gpu, layout::R_GPU_FAULT.race(), 1)?;
        let done = dev.read_planes(self.gpu, layout::R_RACE_DONE.race(), 1)?;
        let (mut rushed_seconds, mut positioning_bits, mut counters) = (Vec::new(), Vec::new(), Vec::new());
        if counter_words > 0 {
            rushed_seconds = dev.read_planes(self.gpu, layout::H_RUSHED_SECONDS.horse(0), m)?;
            positioning_bits = dev.read_planes(self.gpu, layout::H_POSITIONING_BITS.horse(0), m)?;
            counters = self.gpu.read_at(&dev.skill_state, 0, counter_words * dev.lanes)?;
        }
        Ok(Planes { result, fault, done, rushed_seconds, positioning_bits, counters })
    }
}

struct Planes {
    /// RESULT_PLANES' horse planes, word `h * lanes + lane`.
    result: Vec<Vec<u32>>,
    fault: Vec<u32>,
    done: Vec<u32>,
    /// With outcomes: the horse planes of the rushed seconds and positioning bits, and the leading skill state words
    /// (word `w * lanes + lane`).
    rushed_seconds: Vec<u32>,
    positioning_bits: Vec<u32>,
    counters: Vec<u32>,
}

/// Sentinel index for dummy Wave32 lobby-alignment padding lanes (`R_RACE_DONE = 1`, skipped at output).
const PAD_LANE: usize = usize::MAX;

/// `gpu_fault` of a lane whose race could not be packed (no kernel sets this bit).
const FAULT_NOT_PACKED: u32 = 1 << 31;

/// Steps after which a race still running is given to the CPU: 15 a second, so 20 minutes of race (the longest
/// course takes under 4).
const MAX_STEPS: u32 = 18_000;

/// Lays out the races `idx` in a staging buffer's words, from `threads` threads, 16 lanes at a time
/// ([`BatchWriter`]); each lane's fixed results too. Err(the skill state words a lane needs) if one does not fit.
fn build_into(
    data: &GameData,
    inputs: &[RaceInput],
    idx: &[usize],
    st: &mut [u32],
    sk: &mut [u32],
    shared: &Shared,
    threads: usize,
    allow_live: bool,
) -> std::result::Result<(Staged, Vec<Vec<Fixed>>), usize> {
    let Some(writer) = BatchWriter::new(st, sk, idx.len()) else { return Err(1) };
    let per = idx.len().div_ceil(threads).next_multiple_of(BatchWriter::BLOCK);
    let fixed = Mutex::new(vec![Vec::new(); idx.len()]);
    thread::scope(|sc| {
        for (c, chunk) in idx.chunks(per).enumerate() {
            let (writer, fixed) = (&writer, &fixed);
            sc.spawn(move || {
                // With crate::arena as the global allocator each race is built in this thread's region and released
                // at once; what outlives a race is allocated in arena::outside. (No effect otherwise.)
                let _arena = ThreadArena::attach();
                let mut block: Vec<(Vec<u32>, Vec<u32>)> =
                    arena::outside(|| (0..BatchWriter::BLOCK).map(|_| (Vec::new(), Vec::new())).collect());
                let mut mine: Vec<(usize, Vec<Fixed>)> = arena::outside(|| Vec::with_capacity(chunk.len()));
                for (n, lanes) in chunk.chunks(BatchWriter::BLOCK).enumerate() {
                    let first = c * per + n * BatchWriter::BLOCK;
                    for (j, &k) in lanes.iter().enumerate() {
                        if k == PAD_LANE {
                            arena::outside(|| {
                                let (state, skill) = &mut block[j];
                                state.clear();
                                state.resize(layout::STATE_PLANES as usize, 0);
                                state[layout::R_RACE_DONE.race() as usize] = 1;
                                skill.clear();
                            });
                            continue;
                        }
                        // SAFETY: the race, its packed state and skills end with the scope; the block's words, the
                        // fixed results and the shared blocks are allocated outside it.
                        let _scope = unsafe { arena::open_scope() };
                        // A race that cannot be packed (more modifiers at the start than a lane holds; anything
                        // else `pack` panics on) has its lane left ended and flagged, and the CPU runs the race.
                        let packed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let r = start_race(&inputs[k], data);
                            if !pack::fits(&r) {
                                return None;
                            }
                            let mut state = pack::pack(&r);
                            let skills = super::skills::pack_skills_opts(&r, false, allow_live);
                            let (cb, sb, lb) = arena::outside(|| {
                                let (course, program, lobby) = (shared.course(&r), shared.program(&skills.program), shared.lobby(&state.lobby));
                                writer.place(&course, &program, &lobby)
                            });
                            run::ready_state(&mut state, cb, sb, lb);
                            arena::outside(|| {
                                block[j].0.clone_from(&state.words);
                                block[j].1.clone_from(&skills.state);
                                let f = r.horses.iter().map(|h| Fixed {
                                    running_style: h.horse_data.running_style as i32,
                                    skill_ids: h.skill_manager.skills.iter().map(|s| s.id).collect(),
                                });
                                Some(f.collect::<Vec<_>>())
                            })
                        }));
                        arena::outside(|| match packed {
                            Ok(Some(f)) => mine.push((first + j, f)),
                            Ok(None) | Err(_) => {
                                let (state, skill) = &mut block[j];
                                state.clear();
                                state.resize(layout::STATE_PLANES as usize, 0);
                                state[layout::R_RACE_DONE.race() as usize] = 1;
                                state[layout::R_GPU_FAULT.race() as usize] = FAULT_NOT_PACKED;
                                skill.clear();
                            }
                        });
                    }
                    arena::outside(|| {
                        let refs: Vec<(&[u32], &[u32])> = block[..lanes.len()].iter().map(|b| (b.0.as_slice(), b.1.as_slice())).collect();
                        writer.put_block(first, &refs);
                    });
                }
                arena::outside(|| {
                    let mut all = fixed.lock().unwrap();
                    for (l, f) in mine {
                        all[l] = f;
                    }
                });
            });
        }
    });
    let s = writer.finish()?;
    Ok((s, fixed.into_inner().unwrap()))
}

/// A race as the GPU starts it: `race::init`, then `tick::start`.
fn start_race<'a>(x: &'a RaceInput, data: &'a GameData) -> race::Race<'a> {
    let mut r = race::init(x, data);
    r.record_frames = false;
    tick::start(&mut r);
    r
}

fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    if items.is_empty() {
        return Vec::new();
    }
    let chunk = items.len().div_ceil(threads.max(1));
    thread::scope(|s| {
        let handles: Vec<_> = items.chunks(chunk).map(|c| s.spawn(|| c.iter().map(&f).collect::<Vec<_>>())).collect();
        handles.into_iter().flat_map(|h| h.join().expect("a worker panicked")).collect()
    })
}
