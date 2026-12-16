//! Race throughput on the GPU against the CPU. One lobby runs with many race seeds: on every CPU thread
//! (`race::init`, `tick::start`, steps to the end), and on the GPU (`gpu::run`: the CPU builds and packs each race,
//! the GPU steps all of them). Every race's results (each runner's finish order and finish time) are compared.
//!
//! ```sh
//! cargo run --release --features gpu --bin gpu_bench -- --seeds 4096
//! cargo run --release --features gpu --bin gpu_bench -- --race "path/to/Saved races/x.json" --seeds 8192 --batch 8192
//! ```
//!
//! Exit status 0 when every race has the same results on both.

use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use uma_race_sim::api::RaceInput;
use uma_race_sim::arena::{self, ArenaAllocator, ThreadArena};
use uma_race_sim::data::{DataEra, GameData, corpus};
use uma_race_sim::gpu::layout::{self, LaneState};
use uma_race_sim::gpu::skills::SkillPack;
use uma_race_sim::gpu::run::{self as gpu_run, BatchWriter, LaneInput, Prepared, Runner, Shared, Staged, Staging};
use uma_race_sim::gpu::{Gpu, pack, shaders};
use uma_race_sim::sim::race::{self, Race};
use uma_race_sim::sim::tick;
use uma_race_sim::synth;

// The CPU sim's own allocator (as `bench`): each race in one arena region.
#[global_allocator]
static ALLOCATOR: ArenaAllocator = ArenaAllocator;

struct Args {
    lobby: u64,
    seed: u64,
    race: Option<PathBuf>,
    seeds: u64,
    /// Lanes per batch (default: as many as fit, run::batch_lanes).
    batch: Option<usize>,
    threads: usize,
    profile: bool,
    /// Compare the first this many races with the CPU (all by default).
    check: Option<usize>,
}

fn parse_args() -> Result<Args, String> {
    let threads = thread::available_parallelism().map_or(1, |n| n.get());
    let mut a = Args { lobby: 0, seed: 1, race: None, seeds: 1024, batch: None, threads, profile: false, check: None };
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        let mut val = || it.next().ok_or(format!("{x} needs a value"));
        match x.as_str() {
            "--lobby" => a.lobby = val()?.parse().map_err(|_| "--lobby K")?,
            "--seed" => a.seed = val()?.parse().map_err(|_| "--seed N")?,
            "--race" => a.race = Some(PathBuf::from(val()?)),
            "--seeds" => a.seeds = val()?.parse::<u64>().map_err(|_| "--seeds N")?.max(1),
            "--batch" => a.batch = Some(val()?.parse::<usize>().map_err(|_| "--batch N")?.max(1)),
            "--threads" => a.threads = val()?.parse::<usize>().map_err(|_| "--threads T")?.max(1),
            "--profile" => a.profile = true,
            "--check" => a.check = Some(val()?.parse().map_err(|_| "--check N")?),
            "-h" | "--help" => {
                return Err("usage: gpu_bench [--lobby K] [--seed N] [--race FILE] [--seeds N] [--batch N] [--threads T] [--profile] [--check N]".into());
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(a)
}

/// Each runner's finish order and finish time (bits), from the CPU sim.
fn cpu_results(race: &Race) -> Vec<(i32, u32)> {
    race.horses.iter().map(|h| (h.finish_order, h.finish_time_scaled.to_bits())).collect()
}

/// One race built (`race::init`, `tick::start`) and packed for the GPU.
fn lane_parts<'a>(x: &'a RaceInput, data: &'a GameData) -> (Race<'a>, LaneState, SkillPack) {
    let mut race = race::init(x, data);
    race.record_frames = false;
    tick::start(&mut race);
    let state = pack::pack(&race);
    let skills = uma_race_sim::gpu::skills::pack_skills_unlabeled(&race);
    (race, state, skills)
}

/// A laid-out batch: in the staging buffer, or (the first batch, or one that did not fit) in its own allocation.
enum Built {
    Staged(Staged),
    Prepared(Prepared),
}

/// Runs `f` over `items` split into `threads` contiguous chunks; results in order. Each item runs in its own arena
/// scope, so `f` must build its result inside `arena::outside`.
fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let chunk = items.len().div_ceil(threads).max(1);
    thread::scope(|s| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|c| {
                let f = &f;
                s.spawn(move || {
                    let _arena = ThreadArena::attach();
                    let mut out = Vec::with_capacity(c.len());
                    for x in c {
                        // SAFETY: f builds what it returns outside the scope.
                        let _scope = unsafe { arena::open_scope() };
                        let r = f(x);
                        arena::outside(|| out.push(r));
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("worker panicked")).collect()
    })
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

fn rate(n: usize, t: Duration) -> String {
    format!("{:>10.0} races/s", n as f64 / t.as_secs_f64().max(1e-9))
}

fn run(args: &Args) -> Result<bool, String> {
    let data_dir = std::path::Path::new(uma_race_sim::data::DATA_DIR);
    let (label, input, era): (String, RaceInput, DataEra) = match &args.race {
        Some(f) => {
            let (input, _, date) = corpus::load_race(f)?;
            (f.display().to_string(), input, DataEra::for_date(&date)?)
        }
        None => {
            let data = GameData::load(data_dir, DataEra::current())?;
            let seed = args.seed.wrapping_mul(1_000_003).wrapping_add(args.lobby);
            let instances = synth::race_instances(&data);
            (format!("synthetic {seed}"), synth::lobby(&data, &instances, seed, 0), DataEra::current())
        }
    };
    let data = GameData::load(data_dir, era.clone())?;
    if data.era.pre_2026_07_courses {
        return Err("races before the July 2026 courses are not ported (their pacemaker update)".into());
    }
    let inputs: Vec<RaceInput> = (0..args.seeds)
        .map(|k| {
            let mut x = input.clone();
            x.random_seed = (input.random_seed as u32).wrapping_add((k as u32).wrapping_mul(0x9E37_79B9)) as i32;
            x
        })
        .collect();
    let n = inputs.len();
    println!("Lobby   {label}: {} runners, {n} race seeds, {} CPU threads", input.horses.len(), args.threads);

    // The CPU: whole races on every thread: --check of them, spread evenly over the seeds, so over every batch and
    // every part of a batch.
    let checked = args.check.unwrap_or(n).min(n);
    let sample: Vec<usize> = (0..checked).map(|j| (j as u64 * n as u64 / checked.max(1) as u64) as usize).collect();
    let cpu_race = |x: &RaceInput| {
        let mut race = race::init(x, &data);
        race.record_frames = false;
        tick::start(&mut race);
        let mut steps = 1u32;
        while !tick::step(&mut race) {
            steps += 1;
        }
        arena::outside(|| (cpu_results(&race), steps))
    };
    let t = Instant::now();
    let cpu: Vec<Vec<(i32, u32)>> = par_map(&sample, args.threads, |&k| cpu_race(&inputs[k]).0);
    let cpu_time = t.elapsed();

    // Where the CPU's share of a GPU race goes (one thread, the first 256 seeds).
    let probe = &inputs[..n.min(256)];
    let mut parts = [Duration::ZERO; 6];
    for x in probe {
        let t = Instant::now();
        let mut race = race::init(x, &data);
        race.record_frames = false;
        parts[0] += t.elapsed();
        let t = Instant::now();
        tick::start(&mut race);
        parts[1] += t.elapsed();
        let t = Instant::now();
        let _ = pack::pack(&race);
        parts[2] += t.elapsed();
        let t = Instant::now();
        let _ = pack::course_words(&race);
        parts[3] += t.elapsed();
        let t = Instant::now();
        let _ = uma_race_sim::gpu::skills::pack_skills_unlabeled(&race);
        parts[4] += t.elapsed();
        let t = Instant::now();
        while !tick::step(&mut race) {}
        parts[5] += t.elapsed();
    }
    let per = |d: Duration| d.as_secs_f64() * 1e6 / probe.len() as f64;
    println!(
        "Per race on one CPU thread (µs): race::init {:.0}, tick::start {:.0}, pack {:.0}, course {:.0}, skills {:.0}; the steps {:.0}",
        per(parts[0]),
        per(parts[1]),
        per(parts[2]),
        per(parts[3]),
        per(parts[4]),
        per(parts[5])
    );

    let mut gpu = Gpu::new()?;
    gpu.capture_stats = args.profile;
    println!("Device  {} — {} {}", gpu.info.name, gpu.info.driver_name, gpu.info.driver_info);
    let t = Instant::now();
    let runner = Runner::new(&gpu)?;
    let params = gpu.upload(&pack::pack_params(&data.param).words)?;
    println!("Kernels built in {:.1} s", t.elapsed().as_secs_f64());
    let (lo, hi) = gpu.info.subgroup_sizes;
    match gpu.wave {
        0 if lo != 0 => println!("Subgroup size: the driver's choice ({lo} to {hi})"),
        0 => println!("Subgroup size: {}", gpu.info.subgroup_size),
        w if gpu.wave_from_env => println!("Subgroup size: {w} (UMA_GPU_WAVE; the device has {lo} to {hi})"),
        w => println!("Subgroup size: {w}, the skill kernels 64 (of {lo} to {hi}; UMA_GPU_WAVE sets one for all)"),
    }
    if args.profile {
        let stats = runner.kernel_stats();
        if stats.iter().any(|s| s.1.is_some()) {
            println!("The driver's statistics per kernel:");
            for (name, s) in stats {
                let Some(s) = s else { continue };
                // The first of the names the drivers use for each value.
                let get = |names: &[&str]| names.iter().find_map(|n| s.values.iter().find(|(k, _)| k == n).map(|p| p.1));
                // Not the driver's subgroup size: the RX 7900 XT's reports 64 whatever the kernel was built for
                // (gpu_selftest prints what kernels run with).
                let mut parts: Vec<String> = Vec::new();
                if let Some(v) = get(&["used VGPRs", "numUsedVgprs", "VGPRs"]) {
                    parts.push(format!("{v} VGPRs"));
                }
                if let Some(v) = get(&["used SGPRs", "numUsedSgprs", "SGPRs"]) {
                    parts.push(format!("{v} SGPRs"));
                }
                for (k, v) in s.values.iter().filter(|(k, _)| k.to_lowercase().contains("spill")) {
                    parts.push(format!("{k} {v}"));
                }
                if let Some(v) = get(&["scratch bytes", "scratchMemUsageInBytes", "Scratch size"]) {
                    parts.push(format!("scratch {v} B"));
                }
                println!("  {name:<14} {}", parts.join(", "));
            }
        }
    }
    println!();

    let (mut setup, mut upload, mut steps, mut readback) = (Duration::ZERO, Duration::ZERO, Duration::ZERO, Duration::ZERO);
    let mut gpu_time = Duration::ZERO;
    let mut same = 0usize;
    let mut first_bad: Option<String> = None;
    let shared = Shared::default();
    let mut max_steps = 0u64;
    let mut batch_steps: Vec<(u64, Duration)> = Vec::new();
    // (seed number, steps after which it was still running, the GPU's results, its fault bits)
    let mut stragglers: Vec<(usize, u64, Vec<(i32, u32)>, u32)> = Vec::new();
    let mut flagged = 0usize;
    // The CPU builds and packs each race, straight into a staging buffer kept from batch to batch (BatchWriter: no
    // per-lane allocation to free), on all but one thread so the GPU's submissions are not delayed. A batch whose
    // skill state does not fit is built again as kept lanes (prepare), and the buffer grows. Batch b + 1 is built
    // while the GPU runs batch b.
    let builders = args.threads.saturating_sub(1).max(1);
    let build = |batch: &[RaceInput], out: Option<(&mut [u32], &mut [u32])>| -> (Built, Duration) {
        let t = Instant::now();
        if let Some(writer) = out.and_then(|(st, sk)| BatchWriter::new(st, sk, batch.len())) {
            let per = batch.len().div_ceil(builders).next_multiple_of(BatchWriter::BLOCK);
            thread::scope(|sc| {
                for (c, chunk) in batch.chunks(per).enumerate() {
                    let (writer, shared, data) = (&writer, &shared, &data);
                    sc.spawn(move || {
                        let _arena = ThreadArena::attach();
                        // One block of lanes' words, kept from block to block (outside the arena).
                        let mut block: Vec<(Vec<u32>, Vec<u32>)> =
                            arena::outside(|| (0..BatchWriter::BLOCK).map(|_| (Vec::new(), Vec::new())).collect());
                        for (k, lanes) in chunk.chunks(BatchWriter::BLOCK).enumerate() {
                            for (j, x) in lanes.iter().enumerate() {
                                // SAFETY: what outlives the scope is built in arena::outside.
                                let _scope = unsafe { arena::open_scope() };
                                let (race, mut state, skills) = lane_parts(x, data);
                                // The shared blocks and the batch's offsets are kept: allocated outside the arena.
                                let (course, program, lobby, (cb, sb, lb)) = arena::outside(|| {
                                    let (c, p, l) = (shared.course(&race), shared.program(&skills.program), shared.lobby(&state.lobby));
                                    let at = writer.place(&c, &p, &l);
                                    (c, p, l, at)
                                });
                                gpu_run::ready_state(&mut state, cb, sb, lb);
                                arena::outside(|| {
                                    block[j].0.clone_from(&state.words);
                                    block[j].1.clone_from(&skills.state);
                                    drop((course, program, lobby));
                                });
                            }
                            arena::outside(|| {
                                let refs: Vec<(&[u32], &[u32])> =
                                    block[..lanes.len()].iter().map(|b| (b.0.as_slice(), b.1.as_slice())).collect();
                                writer.put_block(c * per + k * BatchWriter::BLOCK, &refs);
                            });
                        }
                    });
                }
            });
            if let Ok(st) = writer.finish() {
                return (Built::Staged(st), t.elapsed());
            }
        }
        let mut lanes = par_map(batch, builders, |x| {
            let (race, state, skills) = lane_parts(x, &data);
            arena::outside(|| LaneInput::assemble(&race, &state, &skills, &shared))
        });
        let p = gpu_run::prepare(&mut lanes);
        // Freeing the kept lanes is slow on Windows: off this thread.
        thread::spawn(move || drop(lanes));
        (Built::Prepared(p), t.elapsed())
    };
    let t_gpu = Instant::now();
    // The batch size and the staging buffer, from one lane.
    let first_skill_words = {
        let _arena = ThreadArena::attach();
        let _scope = unsafe { arena::open_scope() };
        lane_parts(&inputs[0], &data).2.state.len()
    };
    let observed = inputs.iter().any(|x| x.horses.iter().any(|h| !h.observed_skills.is_empty()));
    let max_skill_bytes = gpu_run::skill_state_bytes(&gpu, observed);
    let batch = args.batch.unwrap_or_else(|| gpu_run::batch_lanes(&gpu, first_skill_words, max_skill_bytes)).min(n);
    let (device_mem, host_mem) = gpu.memory_heaps();
    println!(
        "Batches of {batch} lanes ({}; device memory {} GB, system memory it sees {} GB, a buffer up to {:.1} GB: {} lanes of this lobby)",
        if args.batch.is_some() { "--batch" } else { "as many as fit" },
        device_mem >> 30,
        host_mem >> 30,
        gpu.info.max_buffer_bytes as f64 / (1u64 << 30) as f64,
        gpu_run::max_lanes(&gpu, first_skill_words, max_skill_bytes)
    );
    let batches: Vec<&[RaceInput]> = inputs.chunks(batch).collect();
    let mut staging = Some(Staging::new(&gpu, batches[0].len(), first_skill_words, max_skill_bytes)?);
    let mut next = Some(build(batches[0], staging.as_mut().map(|s| s.words_mut())));
    let mut prev: Option<gpu_run::Lanes> = None;
    let mut probe_split: Option<Vec<(&str, Duration)>> = None;
    // The probes' time (building their kernels, uploading their copies, running them): not part of end to end.
    let mut probing = Duration::ZERO;
    for (b, _) in batches.iter().enumerate() {
        let (laid_out, built) = next.take().unwrap();
        setup += built;
        // --profile: SkillsSecond split into its walk, its dormancy tests and its updates, on copies of the first batch
        // (the probes change the races, so they run apart from the timed ones).
        if args.profile && b == 0 {
            let t = Instant::now();
            let mut parts = Vec::new();
            for (label, spirv) in [
                ("the walk, with the sleep distances read 32 at a time", shaders::PROBE_SKILLS_WALK),
                ("the full dormancy tests (of the skills not below their sleep distance)", shaders::PROBE_SKILLS_DORMANT),
            ] {
                let probe = Runner::with(&gpu, &[("skills_second", spirv)])?;
                let copy = match &laid_out {
                    Built::Staged(st) => probe.upload_staged(staging.as_ref().expect("staged without a buffer"), st, None)?,
                    Built::Prepared(p) => probe.upload_prepared(p)?,
                };
                let per = probe.profile(&copy, &params, 200)?;
                parts.push((label, per.iter().find(|x| x.0 == "skills_second").map_or(Duration::ZERO, |x| x.1)));
            }
            probe_split = Some(parts);
            probing += t.elapsed();
        }
        let t = Instant::now();
        let dev = match &laid_out {
            Built::Staged(st) => runner.upload_staged(staging.as_ref().expect("staged without a buffer"), st, prev.take())?,
            Built::Prepared(p) => {
                // The staging buffer for the next batches, as large as this one.
                drop(staging.take());
                staging = Some(Staging::new(&gpu, p.lanes.max(batch), p.skill_words, max_skill_bytes)?);
                runner.upload_prepared(p)?
            }
        };
        upload += t.elapsed();
        if b == 0 {
            let sw = dev.skill_words;
            println!(
                "Lane memory: {} KB race state + {} KB skill state ({} MB for a batch of {})\n",
                layout::STATE_PLANES as usize * 4 / 1024,
                sw * 4 / 1024,
                (layout::LANE_PLANES as usize + sw) * 4 * dev.lanes >> 20,
                dev.lanes
            );
        }
        drop(laid_out);
        let out = staging.as_mut().map(|s| s.words_mut());
        thread::scope(|sc| -> Result<(), String> {
            let pending = batches.get(b + 1).map(|&nb| sc.spawn(move || build(nb, out)));
            let t = Instant::now();
            let mut pace = Duration::ZERO;
            let mut done_steps = 0u64;
            // The batch in chunks of 200 steps. With --profile the first batch has three of them timed kernel by
            // kernel (a timestamp after every kernel; they count as steps of the batch): the work changes along a
            // race, the skills' above all.
            const WINDOWS: [u64; 4] = [0, 600, 1200, 1600];
            let profiled = args.profile && b == 0;
            let mut table: Vec<(u64, Vec<(&str, Duration)>)> = Vec::new();
            // (first step, timed by kernel, wall ms per step, races still running after it)
            let mut chunks: Vec<(u64, bool, f64, usize)> = Vec::new();
            loop {
                let start = done_steps;
                let wall = Instant::now();
                let window = profiled && WINDOWS.contains(&start);
                if window {
                    let per = runner.profile(&dev, &params, 200)?;
                    gpu_time += per.iter().map(|p| p.1).sum::<Duration>();
                    table.push((start, per));
                } else {
                    gpu_time += runner.steps_paced(&dev, &params, 200, Duration::from_millis(250), &mut pace)?;
                }
                let ms = wall.elapsed().as_secs_f64() * 1e3 / 200.0;
                done_steps += 200;
                let done = dev.count_done(&gpu)?;
                chunks.push((start, window, ms, dev.lanes - done));
                // The last races of a batch still running (the batch waits for them): which they are.
                if done < dev.lanes && dev.lanes - done <= 16 {
                    let plane = dev.read_planes(&gpu, layout::R_RACE_DONE.race(), 1)?;
                    for l in (0..dev.lanes).filter(|&l| plane[l] == 0) {
                        match stragglers.iter_mut().find(|x| x.0 == b * batch + l) {
                            Some(x) => x.1 = done_steps,
                            None => stragglers.push((b * batch + l, done_steps, Vec::new(), 0)),
                        }
                    }
                }
                if done == dev.lanes {
                    break;
                }
                if done_steps > 100_000 {
                    return Err("a race did not end in 100000 steps".into());
                }
            }
            if profiled {
                let us = |d: Duration| d.as_secs_f64() * 1e6 / 200.0;
                println!("GPU time per step (µs) of {} lanes, over 200 steps from step:", dev.lanes);
                print!("  {:<14}", "");
                for (start, _) in &table {
                    print!(" {start:>9}");
                }
                println!();
                for (k, (name, _)) in table[0].1.iter().enumerate() {
                    print!("  {name:<14}");
                    for (_, per) in &table {
                        print!(" {:>9.1}", us(per[k].1));
                    }
                    println!();
                }
                print!("  {:<14}", "all");
                for (_, per) in &table {
                    print!(" {:>9.1}", us(per.iter().map(|p| p.1).sum()));
                }
                println!("\n");
                if let Some(parts) = &probe_split {
                    // Each probe does more than the one before; the last part is the rest of the real kernel.
                    let full = table[0].1.iter().find(|x| x.0 == "skills_second").map_or(Duration::ZERO, |x| x.1);
                    println!("SkillsSecond per step over the first 200, from probes on copies of the batch:");
                    let mut before = Duration::ZERO;
                    for (label, d) in parts {
                        println!("  {:>8.1} µs  {label}", us(d.saturating_sub(before)));
                        before = *d;
                    }
                    println!("  {:>8.1} µs  the updates of the skills that are not dormant\n", us(full.saturating_sub(before)));
                }
                // The whole batch as the clock saw it: the tail, where a few long races keep the batch going, and
                // whatever a submission costs beyond its kernels.
                println!("The first batch by 200 steps: first step, ms per step on the clock, races still running after");
                for (start, window, ms, running) in &chunks {
                    println!("  {start:>6} {ms:>8.2} {running:>8}{}", if *window { "   (timed by kernel)" } else { "" });
                }
                println!();
            }
            steps += t.elapsed();
            batch_steps.push((done_steps, t.elapsed()));
            max_steps = max_steps.max(done_steps);
            // Only the planes the results come from.
            let t = Instant::now();
            let m = layout::MAX_HORSES;
            let order = dev.read_planes(&gpu, layout::H_FINISH_ORDER.horse(0), m)?;
            let time = dev.read_planes(&gpu, layout::H_FINISH_TIME_SCALED.horse(0), m)?;
            let fault = dev.read_planes(&gpu, layout::R_GPU_FAULT.race(), 1)?;
            readback += t.elapsed();
            let lane_results = |l: usize| -> Vec<(i32, u32)> {
                (0..input.horses.len()).map(|h| (order[h * dev.lanes + l] as i32, time[h * dev.lanes + l])).collect()
            };
            let first = sample.partition_point(|&k| k < b * batch);
            for (j, &k) in sample.iter().enumerate().skip(first).take_while(|x| *x.1 < b * batch + dev.lanes) {
                let l = k - b * batch;
                let g = lane_results(l);
                if fault[l] == 0 && g == cpu[j] {
                    same += 1;
                } else if first_bad.is_none() {
                    first_bad = Some(format!("seed number {k} ({}): CPU {:?}, GPU {:?}", inputs[k].random_seed, cpu[j], g));
                }
            }
            for x in stragglers.iter_mut().filter(|x| x.0 >= b * batch && x.0 < b * batch + dev.lanes) {
                x.2 = lane_results(x.0 - b * batch);
                x.3 = fault[x.0 - b * batch];
            }
            flagged += fault.iter().filter(|&&f| f != 0).count();
            next = pending.map(|h| h.join().expect("builder panicked"));
            Ok(())
        })?;
        prev = Some(dev);
    }
    let total = t_gpu.elapsed().saturating_sub(probing);
    let probes = if probing.is_zero() { String::new() } else { format!("; not counting {:.2} s of --profile probes", probing.as_secs_f64()) };
    println!("CPU, {} threads      {}   {:.2} s", args.threads, rate(checked, cpu_time), cpu_time.as_secs_f64());
    println!("GPU, end to end       {}   {:.2} s (the next batch builds while the GPU runs one{probes})", rate(n, total), total.as_secs_f64());
    println!("  build and lay out   {}   {:.2} s (on {builders} CPU threads; the first batch before the GPU starts)", rate(n, setup), setup.as_secs_f64());
    println!("  upload              {}   {:.2} s", rate(n, upload), upload.as_secs_f64());
    println!("  steps               {}   {:.2} s ({:.2} s in submissions, up to {max_steps} steps per batch)", rate(n, steps), steps.as_secs_f64(), gpu_time.as_secs_f64());
    if batch_steps.len() > 1 {
        let each: Vec<String> = batch_steps.iter().map(|(n, d)| format!("{:.2} s for {n} steps", d.as_secs_f64())).collect();
        println!("    by batch: {}", each.join(", "));
    }
    println!("  read back           {}   {:.2} s", rate(n, readback), readback.as_secs_f64());
    // The races the batches waited for, against the CPU: how long the CPU's race is, and its results.
    let mut late_ok = true;
    if !stragglers.is_empty() {
        println!("\nThe last races running in their batch (seed number, still running after step, the CPU's steps, results):");
        for (k, after, g, fault) in stragglers.iter().take(16) {
            let (c, cpu_steps) = cpu_race(&inputs[*k]);
            let ok = &c == g && *fault == 0;
            late_ok &= ok;
            let what = if *fault != 0 { format!("flagged by a kernel (gpu_fault {fault})") } else if ok { "identical".into() } else { "DIFFER".into() };
            println!("  {k:>7} {after:>6} {cpu_steps:>6}  {what}");
        }
    }
    if flagged > 0 {
        // GpuSim runs these on the CPU; here they only count.
        println!("\n{flagged} of {n} races flagged by a kernel (gpu_fault): the entry point runs such races on the CPU");
    }
    let of = if checked < n { format!(" ({checked} spread over the seeds compared)") } else { String::new() };
    println!("\nResults: {same} of {checked} races identical{of} (finish order and time of every runner)");
    if let Some(e) = &first_bad {
        println!("  first difference: {e}");
    }
    Ok(same == checked && late_ok)
}
