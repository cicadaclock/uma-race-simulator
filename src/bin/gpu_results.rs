//! Checks `gpu::GpuSim`, the app's entry point: every result field of every race against `sim::simulate`, bit for
//! bit, over several synthetic lobbies in one call, with some races that must go to the CPU (a horse with a muted
//! skill) mixed in.
//!
//! cargo run --release --features gpu --bin gpu_results -- [--lobbies L] [--seeds N] [--batch B]
use std::time::Instant;

use uma_race_sim::api::{HorseResult, RaceInput};
use uma_race_sim::data::{DataEra, GameData};
use uma_race_sim::gpu::{Gpu, GpuSim};
use uma_race_sim::{sim, synth};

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

fn main() -> Result<(), String> {
    let mut lobbies = 4usize;
    let mut seeds = 1024usize;
    let mut batch = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--lobbies" => lobbies = val()?.parse().map_err(|_| "--lobbies L")?,
            "--seeds" => seeds = val()?.parse().map_err(|_| "--seeds N")?,
            "--batch" => batch = Some(val()?.parse().map_err(|_| "--batch B")?),
            _ => return Err("usage: gpu_results [--lobbies L] [--seeds N] [--batch B]".into()),
        }
    }
    let data = GameData::load(std::path::Path::new(uma_race_sim::data::DATA_DIR), DataEra::current())?;
    let instances = synth::race_instances(&data);
    // `seeds` races of each lobby; every 97th has a muted skill (the CPU's).
    let mut inputs: Vec<RaceInput> = Vec::new();
    for l in 0..lobbies {
        let base = synth::lobby(&data, &instances, 1_000_003 + l as u64, 0);
        for k in 0..seeds {
            let mut x = base.clone();
            x.random_seed = (base.random_seed as u32).wrapping_add((k as u32).wrapping_mul(0x9E37_79B9)) as i32;
            if k % 97 == 13 {
                if let Some(s) = x.horses[0].skills.first().map(|s| s.skill_id) {
                    x.horses[0].muted_skills.push(s);
                }
            }
            inputs.push(x);
        }
    }
    let gpu = Gpu::new()?;
    println!("Device  {}", gpu.info.name);
    let t = Instant::now();
    let mut gs = GpuSim::new(&gpu, &data)?;
    gs.batch = batch;
    println!("Kernels built in {:.1} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let (got, report) = gs.results_with_report(&inputs)?;
    let gpu_time = t.elapsed();
    println!(
        "{} races ({lobbies} lobbies): {} on the GPU in {} batches, {} on the CPU, {} flagged and run again on the CPU",
        inputs.len(),
        report.gpu_races,
        report.batches,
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
        let hs: Vec<_> = inputs.chunks(chunk).map(|c| s.spawn(|| c.iter().map(|x| sim::simulate(x, &data).results).collect::<Vec<_>>())).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    println!("  the CPU: {:.2} s on {threads} threads", t.elapsed().as_secs_f64());
    let mut bad = 0usize;
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        if g.len() != w.len() || g.iter().zip(w).any(|(a, b)| !same(a, b)) {
            if bad == 0 {
                println!("  first difference, race {k}: GPU {:?}\n    CPU {:?}", g.first(), w.first());
            }
            bad += 1;
        }
    }
    println!("Results: {} of {} races identical (every result field of every runner)", inputs.len() - bad, inputs.len());
    if bad == 0 { Ok(()) } else { Err(format!("{bad} races differ")) }
}
