//! Checks `gpu::GpuSim`, the app's entry point: every result field of every race against `sim::simulate`, bit for
//! bit, over many varied synthetic lobbies (`synth::lobby_varied`: teams, race types, alternative Wit, ...) in one
//! call. The races are handed over with the lobbies interleaved, so the grouping by lobby is checked too, and some
//! that must go to the CPU (a horse with a muted skill) are mixed in. With few seeds of many lobbies this is the
//! broadest check there is: 1024 lobbies take the CPU half a minute. A race that differs is named by its lobby and
//! seed number, and the line to check it step by step with `gpu_racecheck` is printed.
//!
//! cargo run --release --features gpu --bin gpu_results -- [--lobbies L] [--seeds N] [--seed S] [--batch B]
use std::time::Instant;

use uma_race_sim::api::{HorseResult, RaceInput};
use uma_race_sim::data::{DataEra, GameData};
use uma_race_sim::gpu::{Gpu, GpuSim};
use uma_race_sim::{arena, sim, synth};

#[global_allocator]
static ALLOCATOR: arena::ArenaAllocator = arena::ArenaAllocator;

fn same(a: &HorseResult, b: &HorseResult) -> bool {
    a.finish_order == b.finish_order
        && a.finish_time_raw.to_bits() == b.finish_time_raw.to_bits()
        && a.finish_time_scaled.to_bits() == b.finish_time_scaled.to_bits()
        && a.finish_diff_time.to_bits() == b.finish_diff_time.to_bits()
        && a.start_delay_time.to_bits() == b.start_delay_time.to_bits()
        && a.last_spurt_start_distance.to_bits() == b.last_spurt_start_distance.to_bits()
        && a.guts_order == b.guts_order
        && a.wiz_order == b.wiz_order
        && a.running_style == b.running_style
        && a.defeat == b.defeat
}

/// `--outcomes`: `GpuSim::outcomes_with_report` against `simulate::cpu_outcome` for every race: the results, and every
/// horse's skill counts, rushed seconds and positioning bits.
fn check_outcomes(gs: &GpuSim, data: &GameData, inputs: &[RaceInput]) -> Result<(), String> {
    let t = Instant::now();
    let (got, report) = gs.outcomes_with_report(inputs)?;
    println!(
        "{} races: {} on the GPU ({} lobbies), {} on the CPU, {} flagged; {:.2} s",
        inputs.len(),
        report.gpu_races,
        report.lobbies,
        report.cpu_races,
        report.faulted,
        t.elapsed().as_secs_f64()
    );
    let hooked = inputs.iter().filter(|x| x.horses.iter().any(|h| !h.observed_skills.is_empty() || h.track_positioning)).count();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = inputs.len().div_ceil(threads);
    let want: Vec<uma_race_sim::gpu::simulate::RaceOutcome> = std::thread::scope(|s| {
        let workers: Vec<_> =
            inputs.chunks(chunk).map(|c| s.spawn(move || c.iter().map(|x| uma_race_sim::gpu::simulate::cpu_outcome(x, data)).collect::<Vec<_>>())).collect();
        workers.into_iter().flat_map(|w| w.join().unwrap()).collect()
    });
    let (mut bad, mut fired, mut rushed, mut ahead) = (0usize, 0u64, 0usize, 0usize);
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        let results_same = g.results.len() == w.results.len() && g.results.iter().zip(&w.results).all(|(a, b)| same(a, b));
        let horses_same = g.horses.len() == w.horses.len()
            && g.horses.iter().zip(&w.horses).all(|(a, b)| {
                a.skills == b.skills && a.rushed_seconds.to_bits() == b.rushed_seconds.to_bits() && a.positioning_bits == b.positioning_bits
            });
        if !(results_same && horses_same) {
            if bad < 5 {
                println!("  DIFFERS race {k}: results {results_same}, outcomes {horses_same}");
                for (h, (a, b)) in g.horses.iter().zip(&w.horses).enumerate() {
                    if a != b {
                        let diff: Vec<_> = a.skills.iter().zip(&b.skills).filter(|(x, y)| x != y).take(3).collect();
                        println!("    horse {h}: GPU rushed {} bits {} / CPU rushed {} bits {}; skills {:?}", a.rushed_seconds, a.positioning_bits, b.rushed_seconds, b.positioning_bits, diff);
                    }
                }
            }
            bad += 1;
        }
        for o in &w.horses {
            fired += o.skills.iter().map(|c| c.spans as u64).sum::<u64>();
            rushed += (o.rushed_seconds > 0.0) as usize;
            ahead += (o.positioning_bits != 0) as usize;
        }
    }
    println!(
        "Outcomes: {} of {} races identical ({hooked} with analysis hooks; {fired} effect spans, {rushed} horses rushed, {ahead} horses ahead entering a phase)",
        inputs.len() - bad,
        inputs.len()
    );
    if bad == 0 { Ok(()) } else { Err(format!("{bad} races differ")) }
}

fn main() -> Result<(), String> {
    let mut lobbies = 4usize;
    let mut seeds = 1024usize;
    let mut batch = None;
    let mut seed = 1u64;
    let mut outcomes = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--lobbies" => lobbies = val()?.parse().map_err(|_| "--lobbies L")?,
            "--seeds" => seeds = val()?.parse().map_err(|_| "--seeds N")?,
            "--batch" => batch = Some(val()?.parse().map_err(|_| "--batch B")?),
            "--seed" => seed = val()?.parse().map_err(|_| "--seed S")?,
            "--outcomes" => outcomes = true,
            _ => return Err("usage: gpu_results [--lobbies L] [--seeds N] [--seed S] [--batch B] [--outcomes]".into()),
        }
    }
    let data = GameData::load(std::path::Path::new(uma_race_sim::data::DATA_DIR), DataEra::current())?;
    let instances = synth::race_instances(&data);
    // `seeds` races of each lobby (the lobbies and race seeds of gpu_racecheck --seed S --seeds N), handed over seed
    // by seed so that consecutive races are of different lobbies; one in 97 has a muted skill (the CPU's).
    let bases: Vec<RaceInput> =
        (0..lobbies).map(|l| synth::lobby_varied(&data, &instances, seed.wrapping_mul(1_000_003).wrapping_add(l as u64), 0)).collect();
    let mut inputs: Vec<RaceInput> = Vec::new();
    let mut names: Vec<(usize, usize)> = Vec::new();
    for k in 0..seeds {
        for (l, base) in bases.iter().enumerate() {
            let mut x = base.clone();
            x.random_seed = (base.random_seed as u32).wrapping_add((k as u32).wrapping_mul(0x9E37_79B9)) as i32;
            if inputs.len() % 97 == 13 {
                if let Some(s) = x.horses[0].skills.first().map(|s| s.skill_id) {
                    x.horses[0].muted_skills.push(s);
                }
            }
            names.push((l, k));
            inputs.push(x);
        }
    }
    // And one race no lobby is like: a runner with every skill there is. Its skill state is several times any other's
    // (the staging buffer has to grow), and it starts with more modifiers than a lane holds if enough of them are
    // passive (the race then cannot be packed and goes to the CPU).
    let mut every_skill = bases[0].clone();
    let mut ids: Vec<i32> = data.skills.keys().copied().collect();
    ids.sort();
    every_skill.horses[0].skills = ids.into_iter().map(|skill_id| uma_race_sim::api::SkillInput { skill_id, level: 1 }).collect();
    names.push((0, 0));
    inputs.push(every_skill);
    let gpu = Gpu::new()?;
    println!("Device  {}", gpu.info.name);
    let t = Instant::now();
    let mut gs = GpuSim::new(&gpu, &data)?;
    gs.batch = batch;
    println!("Kernels built in {:.1} s", t.elapsed().as_secs_f64());
    if outcomes {
        return check_outcomes(&gs, &data, &inputs);
    }
    let t = Instant::now();
    let (got, report) = gs.results_with_report(&inputs)?;
    let gpu_time = t.elapsed();
    println!(
        "{} races of {lobbies} lobbies: {} on the GPU ({} lobbies, {} batches of up to {}), {} on the CPU, {} flagged and run again on the CPU",
        inputs.len(),
        report.gpu_races,
        report.lobbies,
        report.batches,
        report.batch,
        report.cpu_races,
        report.faulted
    );
    println!(
        "  {:.2} s ({:.0} races/s; building {:.2} s, stepping {:.2} s)",
        gpu_time.as_secs_f64(),
        inputs.len() as f64 / gpu_time.as_secs_f64(),
        report.build.as_secs_f64(),
        report.steps.as_secs_f64()
    );
    let t = Instant::now();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = inputs.len().div_ceil(threads);
    let want: Vec<Vec<HorseResult>> = std::thread::scope(|s| {
        let hs: Vec<_> = inputs
            .chunks(chunk)
            .map(|c| {
                let data = &data;
                s.spawn(move || {
                    let _arena = arena::ThreadArena::attach();
                    c.iter()
                        .map(|x| {
                            // SAFETY: the results are copied out of the scope before it ends.
                            let _scope = unsafe { arena::open_scope() };
                            let out = sim::simulate(x, data);
                            arena::outside(|| out.results.clone())
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    println!("  the CPU: {:.2} s on {threads} threads", t.elapsed().as_secs_f64());
    let mut bad = 0usize;
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        if g.len() != w.len() || g.iter().zip(w).any(|(a, b)| !same(a, b)) {
            if bad < 5 {
                let h = (0..w.len().min(g.len())).find(|&h| !same(&g[h], &w[h])).unwrap_or(0);
                let (l, n) = names[k];
                println!("  DIFFERS lobby {l}, race seed number {n}, runner {h}:\n    GPU {:?}\n    CPU {:?}", g.get(h), w.get(h));
                if k + 1 < inputs.len() {
                    println!("    step by step: gpu_racecheck --seed {seed} --first {l} --races 1 --seeds {} --explain", n + 1);
                } else {
                    println!("    (the race with every skill)");
                }
            }
            bad += 1;
        }
    }
    println!("Results: {} of {} races identical (every result field of every runner)", inputs.len() - bad, inputs.len());
    if bad == 0 { Ok(()) } else { Err(format!("{bad} races differ")) }
}
