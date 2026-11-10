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
//! ported) and the analysis hooks `observed_skills`, `muted_skills` and `muted_mechanics`. So does any race the GPU
//! flags (`gpu_fault`: a pool or list overflow, a skill state access out of range, a refinement that did not settle),
//! so a flagged race never comes back wrong.

use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use super::layout;
use super::pack;
use super::run::{self, BatchWriter, Lanes, Runner, Shared, Staged, Staging};
use super::{Buffer, Gpu};
use crate::api::{HorseResult, RaceInput};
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
    /// GPU races flagged (gpu_fault) and run again on the CPU.
    pub faulted: usize,
    /// Time building and laying out races on the CPU, and stepping on the GPU.
    pub build: Duration,
    pub steps: Duration,
}

/// Whether a race must run on the CPU: pre-July-2026 data, or an analysis hook the GPU does not have.
pub fn needs_cpu(data: &GameData, x: &RaceInput) -> bool {
    data.era.pre_2026_07_courses
        || x.horses.iter().any(|h| !h.observed_skills.is_empty() || !h.muted_skills.is_empty() || h.muted_mechanics != 0)
}

/// The GPU, its kernels and the race parameters, ready to run races of one data set.
pub struct GpuSim<'g> {
    gpu: &'g Gpu,
    data: &'g GameData,
    runner: Runner<'g>,
    params: Buffer<'g>,
    /// CPU threads that build races (default: all but one, which feeds the GPU) and run the CPU's races.
    pub threads: usize,
    /// Lanes per batch (None: as many as fit, [`run::batch_lanes`]).
    pub batch: Option<usize>,
}

/// The result fields the GPU keeps, by plane; the rest are fixed once the race has started (taken from the CPU's
/// copy then).
const RESULT_PLANES: [layout::Field; 7] = [
    layout::H_FINISH_ORDER,
    layout::H_FINISH_TIME_RAW,
    layout::H_FINISH_TIME_SCALED,
    layout::H_FINISH_TIME_DIFF_FROM_PREV,
    layout::H_LS_START_DISTANCE,
    layout::H_GUTS_ORDER,
    layout::H_DEFEAT,
];

/// A horse's results that do not change after `tick::start`: the start delay, the Wit order and the entry style.
#[derive(Clone, Copy, Default)]
struct Fixed {
    start_delay_time: f32,
    wiz_order: i32,
    running_style: i32,
}

impl<'g> GpuSim<'g> {
    pub fn new(gpu: &'g Gpu, data: &'g GameData) -> Result<GpuSim<'g>> {
        let runner = Runner::new(gpu)?;
        let params = gpu.upload(&pack::pack_params(&data.param).words)?;
        let threads = thread::available_parallelism().map_or(4, |n| n.get());
        Ok(GpuSim { gpu, data, runner, params, threads, batch: None })
    }

    /// Each race's results, in input order: what `sim::simulate(x, data).results` gives, bit for bit.
    pub fn results(&self, inputs: &[RaceInput]) -> Result<Vec<Vec<HorseResult>>> {
        self.results_with_report(inputs).map(|r| r.0)
    }

    /// [`GpuSim::results`], and what ran where.
    pub fn results_with_report(&self, inputs: &[RaceInput]) -> Result<(Vec<Vec<HorseResult>>, Report)> {
        let mut out: Vec<Vec<HorseResult>> = vec![Vec::new(); inputs.len()];
        let mut report = Report::default();
        let (gpu_idx, cpu_idx): (Vec<usize>, Vec<usize>) = (0..inputs.len()).partition(|&k| !needs_cpu(self.data, &inputs[k]));
        report.gpu_races = gpu_idx.len();
        report.cpu_races = cpu_idx.len();
        let mut redo = cpu_idx;
        if !gpu_idx.is_empty() {
            let flagged = self.run_gpu(inputs, &gpu_idx, &mut out, &mut report)?;
            report.faulted = flagged.len();
            redo.extend(flagged);
        }
        // The CPU's share, on every thread.
        let done: Vec<(usize, Vec<HorseResult>)> = par_map(&redo, self.threads, |&k| (k, sim::simulate(&inputs[k], self.data).results));
        for (k, r) in done {
            out[k] = r;
        }
        Ok((out, report))
    }

    /// The races `idx` on the GPU, into `out`; returns the flagged ones.
    fn run_gpu(&self, inputs: &[RaceInput], idx: &[usize], out: &mut [Vec<HorseResult>], report: &mut Report) -> Result<Vec<usize>> {
        let builders = self.threads.saturating_sub(1).max(1);
        let shared = Shared::default();
        // The batch size and the staging buffer from the first race (a later batch that needs more grows it).
        let first_skill_words = {
            let r = start_race(&inputs[idx[0]], self.data);
            super::skills::pack_skills_unlabeled(&r).state.len()
        };
        let batch = self.batch.unwrap_or_else(|| run::batch_lanes(self.gpu, first_skill_words)).min(idx.len()).max(1);
        let batches: Vec<&[usize]> = idx.chunks(batch).collect();
        report.batches = batches.len();
        let mut staging = Staging::new(self.gpu, batch, first_skill_words + first_skill_words / 4)?;
        let mut flagged = Vec::new();
        let t = Instant::now();
        let mut next = Some(self.build(inputs, batches[0], &mut staging, &shared, builders)?);
        report.build += t.elapsed();
        let data = self.data;
        let mut prev: Option<Lanes> = None;
        for b in 0..batches.len() {
            let (staged, fixed) = next.take().unwrap();
            let dev = self.runner.upload_staged(&staging, &staged, prev.take())?;
            drop(staged);
            let (st, sk) = staging.words_mut();
            let (result, built) = thread::scope(|sc| {
                // The next batch builds while the GPU runs this one.
                let pending = batches.get(b + 1).map(|&nb| {
                    let shared = &shared;
                    sc.spawn(move || {
                        let t = Instant::now();
                        let r = build_into(data, inputs, nb, st, sk, shared, builders);
                        (r, t.elapsed())
                    })
                });
                let t = Instant::now();
                let r = self.run_batch(&dev);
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
                    Err(_) => self.build(inputs, batches[b + 1], &mut staging, &shared, builders)?,
                });
            }
            let lanes = dev.lanes;
            for (l, &k) in batches[b].iter().enumerate() {
                if planes.fault[l] != 0 {
                    flagged.push(k);
                    continue;
                }
                let at = |p: usize, h: usize| planes.result[p][h * lanes + l];
                out[k] = (0..inputs[k].horses.len())
                    .map(|h| {
                        let f = fixed[l][h];
                        HorseResult {
                            finish_order: at(0, h) as i32,
                            finish_time_raw: f32::from_bits(at(1, h)),
                            finish_time_scaled: f32::from_bits(at(2, h)),
                            finish_diff_time: f32::from_bits(at(3, h)),
                            start_delay_time: f.start_delay_time,
                            last_spurt_start_distance: f32::from_bits(at(4, h)),
                            guts_order: at(5, h) as i32,
                            wiz_order: f.wiz_order,
                            running_style: f.running_style,
                            defeat: at(6, h) as i32,
                        }
                    })
                    .collect();
            }
            prev = Some(dev);
        }
        Ok(flagged)
    }

    /// Lays out the races `idx` in `staging`, growing it if a skill state does not fit.
    fn build(&self, inputs: &[RaceInput], idx: &[usize], staging: &mut Staging<'g>, shared: &Shared, threads: usize) -> Result<(Staged, Vec<Vec<Fixed>>)> {
        loop {
            let (st, sk) = staging.words_mut();
            match build_into(self.data, inputs, idx, st, sk, shared, threads) {
                Ok(x) => return Ok(x),
                Err(need) => *staging = Staging::new(self.gpu, staging.lanes.max(idx.len()), need + need / 4)?,
            }
        }
    }

    /// Steps the batch until every race has ended; its result planes and fault flags.
    fn run_batch(&self, dev: &Lanes) -> Result<Planes> {
        let mut pace = Duration::ZERO;
        let mut steps = 0u32;
        loop {
            self.runner.steps_paced(dev, &self.params, 200, Duration::from_millis(250), &mut pace)?;
            steps += 200;
            if dev.count_done(self.gpu)? == dev.lanes {
                break;
            }
            if steps > 100_000 {
                return Err("a race did not end in 100000 steps".into());
            }
        }
        let m = layout::MAX_HORSES;
        let mut result = Vec::new();
        for f in RESULT_PLANES {
            result.push(dev.read_planes(self.gpu, f.horse(0), m)?);
        }
        let fault = dev.read_planes(self.gpu, layout::R_GPU_FAULT.race(), 1)?;
        Ok(Planes { result, fault })
    }
}

struct Planes {
    /// RESULT_PLANES' horse planes, word `h * lanes + lane`.
    result: Vec<Vec<u32>>,
    fault: Vec<u32>,
}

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
) -> std::result::Result<(Staged, Vec<Vec<Fixed>>), usize> {
    let Some(writer) = BatchWriter::new(st, sk, idx.len()) else { return Err(1) };
    let per = idx.len().div_ceil(threads).next_multiple_of(BatchWriter::BLOCK);
    let fixed = Mutex::new(vec![Vec::new(); idx.len()]);
    thread::scope(|sc| {
        for (c, chunk) in idx.chunks(per).enumerate() {
            let (writer, fixed) = (&writer, &fixed);
            sc.spawn(move || {
                let mut block: Vec<(Vec<u32>, Vec<u32>)> = (0..BatchWriter::BLOCK).map(|_| (Vec::new(), Vec::new())).collect();
                let mut mine = Vec::new();
                for (n, lanes) in chunk.chunks(BatchWriter::BLOCK).enumerate() {
                    let first = c * per + n * BatchWriter::BLOCK;
                    for (j, &k) in lanes.iter().enumerate() {
                        let r = start_race(&inputs[k], data);
                        let mut state = pack::pack(&r);
                        let skills = super::skills::pack_skills_unlabeled(&r);
                        let (course, program) = (shared.course(&r), shared.program(&skills.program));
                        let (cb, sb) = writer.place(&course, &program);
                        run::ready_state(&mut state, cb, sb);
                        block[j].0.clone_from(&state.words);
                        block[j].1.clone_from(&skills.state);
                        let f = r.horses.iter().map(|h| Fixed {
                            start_delay_time: h.delay_time_saved,
                            wiz_order: h.wiz_order,
                            running_style: h.horse_data.running_style as i32,
                        });
                        mine.push((first + j, f.collect::<Vec<_>>()));
                    }
                    let refs: Vec<(&[u32], &[u32])> = block[..lanes.len()].iter().map(|b| (b.0.as_slice(), b.1.as_slice())).collect();
                    writer.put_block(first, &refs);
                }
                let mut all = fixed.lock().unwrap();
                for (l, f) in mine {
                    all[l] = f;
                }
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
