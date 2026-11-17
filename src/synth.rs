//! Synthetic lobbies for differential tests (the GPU port against `sim::`) and fuzzing. Not game data: random
//! stats, styles, aptitudes and skills from the era's skill table, on race instances whose course files are present.

use crate::api::{HorseInput, RaceInput, SkillInput, WizAlt};
use crate::data::GameData;
use crate::data::course::lane_path_name;

/// A small deterministic generator (splitmix64), independent of the race's own RNG.
pub struct Rng(pub u64);

impl Rng {
    pub fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in lo..=hi.
    pub fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.u64() % (hi - lo + 1) as u64) as i32
    }
    pub fn pick<'a, T>(&mut self, v: &'a [T]) -> &'a T {
        &v[(self.u64() % v.len() as u64) as usize]
    }
}

/// Race instances (id, course set id) whose course path and event parameters are in `data`, sorted.
pub fn race_instances(data: &GameData) -> Vec<(i32, i32)> {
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

/// One random lobby. `instances` from [`race_instances`]; `horses` = 0 picks 9..=18.
pub fn lobby(data: &GameData, instances: &[(i32, i32)], seed: u64, horses: usize) -> RaceInput {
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

/// [`lobby`] with the inputs it leaves at their defaults varied too, by lobby: teams (of three as in a Champions
/// Meeting, of uneven sizes, or one horse alone), team ranks, the race type and time of day, final grades, win and
/// fan counts, newspaper marks, more than one player horse, and for some horses an alternative Wit. The skill
/// conditions, targets and ability values that read them run on no plain lobby. About one lobby in four stays plain.
/// About half also have the analysis hooks: a horse watching extra skills (observed and muted), one or two observed
/// skills that are not silent, a muted skill, and tracked positioning.
pub fn lobby_varied(data: &GameData, instances: &[(i32, i32)], seed: u64, horses: usize) -> RaceInput {
    let mut x = lobby(data, instances, seed, horses);
    // A generator of its own, so that the plain lobby of a seed stays what it was.
    let mut r = Rng(seed ^ 0x7661_7269_6564);
    let n = x.horses.len();
    let teams = r.range(0, 3);
    if teams != 0 {
        // 1: teams of three. 2: teams of 1 to 5. 3: as 2, and some horses in no team.
        let mut team = 1;
        let mut left = 0;
        for h in x.horses.iter_mut() {
            if left == 0 {
                team += 1;
                left = if teams == 1 { 3 } else { r.range(1, 5) };
            }
            left -= 1;
            h.team_id = if teams == 3 && r.range(0, 3) == 0 { 0 } else { team };
            // Member ids repeat now and then (the member sort then meets ties).
            h.team_member_id = r.range(1, 4);
            h.team_rank = *r.pick(&[0, 0, 1, 20, 60, 120, 400]);
        }
        // Teams need not be in gate order.
        for i in (1..n).rev() {
            let j = (r.u64() % (i as u64 + 1)) as usize;
            let (a, b) = (x.horses[i].team_id, x.horses[j].team_id);
            x.horses[i].team_id = b;
            x.horses[j].team_id = a;
        }
    }
    if r.range(0, 1) == 1 {
        x.race_type = *r.pick(&[1, 3, 5, 6, 7, 10, 13, 14, 16]);
    }
    if r.range(0, 1) == 1 {
        x.time = r.range(1, 4);
    }
    let extras = r.range(0, 2);
    for h in x.horses.iter_mut() {
        if extras != 0 {
            h.final_grade = r.range(0, 12) * 1500;
            h.single_mode_win_count = r.range(0, 30);
            h.fan_count = r.range(0, 8) * 40_000;
            h.popularity_mark_rank = vec![r.range(0, n as i32), r.range(0, n as i32), r.range(0, n as i32)];
            if r.range(0, 5) == 0 {
                h.viewer_id = r.range(1, 3) as i64;
            }
        }
        if extras == 2 && r.range(0, 2) == 0 {
            h.wiz_alt = Some(WizAlt { wiz: r.range(300, 1500), mechanics: r.range(1, 255) as u8 });
        }
    }
    if r.range(0, 3) == 0 {
        // One or two horses with 33 to 44 skills: the GPU's skill walk reads 32 skills' sleep distances at a time,
        // and its previous-details set has a bit for every skill from 31 on.
        let before = x.horses.clone();
        let mut skill_ids: Vec<i32> = data.skills.keys().copied().collect();
        skill_ids.sort();
        for _ in 0..r.range(1, 2) {
            let h = &mut x.horses[r.range(0, n as i32 - 1) as usize];
            let want = r.range(33, 44) as usize;
            for _ in 0..200 {
                if h.skills.len() >= want {
                    break;
                }
                let id = *r.pick(&skill_ids);
                if !h.skills.iter().any(|s| s.skill_id == id) {
                    h.skills.push(SkillInput { skill_id: id, level: r.range(1, 5) });
                }
            }
        }
        // Kept only if the race still fits a GPU lane: passive skills add modifiers at the start, and a lane holds 24
        // (8 one-time ones) per horse.
        let mut race = crate::sim::race::init(&x, data);
        race.record_frames = false;
        crate::sim::tick::start(&mut race);
        let fits = race.horses.iter().all(|h| {
            let m = &h.skill_modifier_receiver;
            m.modifier.iter().map(|(_, l)| l.len()).sum::<usize>() <= 24
                && m.one_time_skill_modifier.iter().map(|(_, l)| l.len()).sum::<usize>() <= 8
        });
        drop(race);
        if !fits {
            x.horses = before;
        }
    }
    if r.range(0, 1) == 1 {
        add_analysis_hooks(data, &mut x, &mut r);
    }
    x
}

/// The analysis hooks of [`lobby_varied`]: a horse with 10 to 60 extra skills that it only watches (observed and
/// muted), one or two of its own skills observed but not muted, one muted skill on another horse (an upgrade's
/// replaced tier is muted so), and positioning tracked on one to three horses.
fn add_analysis_hooks(data: &GameData, x: &mut RaceInput, r: &mut Rng) {
    let n = x.horses.len();
    let mut skill_ids: Vec<i32> = data.skills.iter().filter(|(_, s)| s.is_general_skill == 1).map(|(&id, _)| id).collect();
    skill_ids.sort();
    let watcher = r.range(0, n as i32 - 1) as usize;
    let h = &mut x.horses[watcher];
    for _ in 0..r.range(1, 2) {
        if let Some(s) = h.skills.get(r.range(0, h.skills.len() as i32 - 1).max(0) as usize).map(|s| s.skill_id) {
            if !h.observed_skills.contains(&s) {
                h.observed_skills.push(s);
            }
        }
    }
    let want = h.skills.len() + r.range(10, 60) as usize;
    for _ in 0..400 {
        if h.skills.len() >= want {
            break;
        }
        let id = *r.pick(&skill_ids);
        if !h.skills.iter().any(|s| s.skill_id == id) {
            h.skills.push(SkillInput { skill_id: id, level: 1 });
            h.observed_skills.push(id);
            h.muted_skills.push(id);
        }
    }
    let other = r.range(0, n as i32 - 1) as usize;
    if other != watcher {
        if let Some(s) = x.horses[other].skills.first().map(|s| s.skill_id) {
            x.horses[other].muted_skills.push(s);
        }
    }
    for _ in 0..r.range(1, 3) {
        x.horses[r.range(0, n as i32 - 1) as usize].track_positioning = true;
    }
}
