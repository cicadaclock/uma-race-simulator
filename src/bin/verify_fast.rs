//! Bit-exact verification and throughput benchmark for CPU optimizations.
//!   cargo run --release --bin verify_fast -- --record target/ref_hashes.txt
//!   cargo run --release --bin verify_fast -- --check target/ref_hashes.txt

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::time::Instant;

use uma_race_sim::api::{HorseInput, RaceInput, SkillInput, WizAlt};
use uma_race_sim::arena::{self, ArenaAllocator, ThreadArena};
use uma_race_sim::data::course::lane_path_name;
use uma_race_sim::data::{DATA_DIR, DataEra, GameData};
use uma_race_sim::sim::race;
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

fn synth_lobby(data: &GameData, instances: &[(i32, i32)], seed: u64, horses: usize, varied: bool) -> RaceInput {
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
    let mut x = RaceInput {
        random_seed: r.u64() as i32,
        course_set_id,
        ground_condition: r.range(1, 4),
        weather: r.range(1, 4),
        season: r.range(1, 4),
        time,
        race_type: 8,
        horses: (0..n)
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
            .collect(),
        race_instance_id,
    };
    if varied {
        let mut rv = Rng(seed ^ 0x7661_7269_6564);
        if rv.range(0, 2) != 0 {
            for (idx, h) in x.horses.iter_mut().enumerate() {
                h.team_id = (idx / 3) as i32 + 1;
                h.team_member_id = rv.range(1, 4);
                h.team_rank = *rv.pick(&[0, 1, 20, 60, 120]);
                h.final_grade = rv.range(0, 12) * 1500;
                h.single_mode_win_count = rv.range(0, 30);
                h.fan_count = rv.range(0, 8) * 40_000;
                if rv.range(0, 3) == 0 {
                    h.wiz_alt = Some(WizAlt { wiz: rv.range(300, 1500), mechanics: rv.range(1, 255) as u8 });
                }
            }
        }
        if rv.range(0, 1) == 1 {
            let watcher = rv.range(0, n as i32 - 1) as usize;
            if let Some(s) = x.horses[watcher].skills.first().map(|s| s.skill_id) {
                x.horses[watcher].observed_skills.push(s);
            }
            let other = (watcher + 1) % n;
            if let Some(s) = x.horses[other].skills.first().map(|s| s.skill_id) {
                x.horses[other].muted_skills.push(s);
            }
        }
    }
    x
}

fn race_hash(x: &RaceInput, data: &GameData) -> u64 {
    let mut r = race::init(x, data);
    r.record_frames = false;
    tick::start(&mut r);
    let mut steps = 0u32;
    while !tick::step(&mut r) {
        steps += 1;
    }
    tick::finish(&mut r);
    let mut hasher = DefaultHasher::new();
    steps.hash(&mut hasher);
    r.rng.draws().hash(&mut hasher);
    r.distance_diff_max.to_bits().hash(&mut hasher);
    r.recorder.events.len().hash(&mut hasher);
    for e in &r.recorder.events {
        (e.time.to_bits(), e.kind, &e.params).hash(&mut hasher);
    }
    for h in &r.horses {
        (
            h.finish_order,
            h.finish_time_raw.to_bits(),
            h.finish_time_scaled.to_bits(),
            h.finish_time_diff_from_prev_horse.to_bits(),
            h.hp.to_bits(),
            h.distance.to_bits(),
            h.lane_distance.to_bits(),
            h.defeat,
            h.guts_order,
            h.wiz_order,
        )
            .hash(&mut hasher);
    }
    hasher.finish()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(|s| s.as_str()).unwrap_or("--bench");
    let path = args.get(1).map(|s| s.as_str()).unwrap_or("target/ref_hashes.txt");

    let data = GameData::load(Path::new(DATA_DIR), DataEra::default()).unwrap();
    let instances = race_instances(&data);

    // Build test suite: 64 seeds of lobby 0 + 128 varied lobbies = 192 races
    let mut inputs = Vec::with_capacity(192);
    let base0 = synth_lobby(&data, &instances, 0, 10, false);
    for k in 0..64 {
        let mut x = base0.clone();
        x.random_seed = 1 + k;
        inputs.push(x);
    }
    for l in 0..128u64 {
        inputs.push(synth_lobby(&data, &instances, 1000 + l, 0, true));
    }

    let _arena = ThreadArena::attach();
    let t0 = Instant::now();
    let hashes: Vec<u64> = inputs
        .iter()
        .map(|x| {
            let _scope = unsafe { arena::open_scope() };
            race_hash(x, &data)
        })
        .collect();
    let dt = t0.elapsed().as_secs_f64();
    println!("192 verification races (1 thread): {:.2} ms/race ({:.1} races/s)", dt * 1e3 / 192.0, 192.0 / dt);

    if mode == "--record" {
        let text: String = hashes.iter().map(|h| format!("{h:016x}\n")).collect();
        std::fs::write(path, text).unwrap();
        println!("Recorded {} reference hashes to {path}", hashes.len());
    } else if mode == "--check" {
        let expected: Vec<u64> = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|l| u64::from_str_radix(l.trim(), 16).unwrap())
            .collect();
        assert_eq!(expected.len(), hashes.len());
        let mut bad = 0;
        for (i, (&e, &g)) in expected.iter().zip(hashes.iter()).enumerate() {
            if e != g {
                if bad < 10 {
                    println!("MISMATCH race {i}: expected {e:016x}, got {g:016x}");
                }
                bad += 1;
            }
        }
        println!("Verification: {}/{} bit-identical (mismatches={bad})", hashes.len() - bad, hashes.len());
        assert_eq!(bad, 0, "BIT-EXACT MISMATCH DETECTED");
    }

    // Multi-thread throughput on lobby 0 (512 seeds)
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let n_mt = 512usize;
    let t0 = Instant::now();
    std::thread::scope(|sc| {
        let per = n_mt.div_ceil(threads);
        for t in 0..threads {
            let start = t * per;
            let end = (start + per).min(n_mt);
            let base = &base0;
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
    println!("Lobby 0 ({n_mt} seeds, {threads} CPU threads): {:.1} races/s ({:.2} s)", n_mt as f64 / dt_mt, dt_mt);
}
