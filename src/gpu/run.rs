//! Whole races on the GPU. The CPU builds each race (`race::init`, `tick::start`: the skill windows and lots drawn
//! at construction, the zero-DT first frame) and packs it into a lane ([`LaneInput`]). Then every step is the ten
//! kernels of [`STEP_KERNELS`] in a row, recorded as one submission per chunk of steps. A lane whose race has ended
//! (`race_done`, set by the end_step kernel) is left alone by every kernel, so a batch runs until its longest race
//! ends.
//!
//! Only the July 2026 courses on: the pre-July-2026 pacemaker (EndOfFrame) is not ported, and the Field kernel
//! assumes the later order.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use super::context::Result;
use super::layout::{self, LaneState};
use super::{Buffer, Gpu, Kernel, KernelStats, as_bytes, pack, shaders, skills};
use crate::sim::race::{DT, Race};

/// One step (`tick::step`), fused into 4 lean kernels (4 barriers instead of 9):
/// * `pre_step`: begin_step + pre_update
/// * `skills_second`: priority-0 skill triggers & activations
/// * `update_horses`: AI decisions, movement, HP, overtake, timers, finish check
/// * `post_step`: field + post_update + order/finish + end_of_frame + end_step
pub const STEP_KERNELS: [(&str, &[u8]); 4] = [
    ("pre_step", shaders::STAGE_PRE_STEP),
    ("skills_second", shaders::STAGE_SKILLS_SECOND),
    ("update_horses", shaders::STAGE_UPDATE_HORSES),
    ("post_step", shaders::STAGE_POST_STEP),
];

/// Every kernel's buffers: state, params, course blocks, skill programs, skill state, lobby data.
pub const KERNEL_BUFFERS: usize = 6;
/// Push constants: lanes, dt, lane_offset.
pub const KERNEL_PUSH_BYTES: u32 = 12;

/// Names a race's course block: lanes with the same key share one block.
pub fn course_key(race: &Race) -> String {
    let cs = &race.info.race_course_set;
    format!("{} {} {} {} {}", cs.id, cs.race_track_id, cs.distance, cs.ground, cs.inout)
}

/// The course blocks and skill programs of the lanes, each kept once: the seeds of one lobby share both, and a
/// lane is otherwise mostly these two (a program is about 90 KB, a course 60 KB). Usable from several threads.
#[derive(Default)]
pub struct Shared {
    courses: Mutex<HashMap<String, Arc<Vec<u32>>>>,
    /// By a hash of their words (equal programs compared in full).
    programs: Mutex<HashMap<u64, Vec<Arc<Vec<u32>>>>>,
    /// By a hash of their words (equal lobby data blocks compared in full).
    lobbies: Mutex<HashMap<u64, Vec<Arc<Vec<u32>>>>>,
}

impl Shared {
    /// The race's course block (built the first time a course is seen).
    pub fn course(&self, race: &Race) -> Arc<Vec<u32>> {
        let key = course_key(race);
        if let Some(c) = self.courses.lock().unwrap().get(&key) {
            return c.clone();
        }
        let words = Arc::new(pack::course_words(race));
        self.courses.lock().unwrap().entry(key).or_insert(words).clone()
    }

    /// The kept program equal to `words`, or a new one.
    pub fn program(&self, words: &[u32]) -> Arc<Vec<u32>> {
        Self::dedup(&self.programs, words)
    }

    /// The kept lobby data block equal to `words`, or a new one.
    pub fn lobby(&self, words: &[u32]) -> Arc<Vec<u32>> {
        Self::dedup(&self.lobbies, words)
    }

    fn dedup(map: &Mutex<HashMap<u64, Vec<Arc<Vec<u32>>>>>, words: &[u32]) -> Arc<Vec<u32>> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        words.hash(&mut h);
        let mut kept = map.lock().unwrap();
        let same = kept.entry(h.finish()).or_default();
        if let Some(p) = same.iter().find(|p| p.as_slice() == words) {
            return p.clone();
        }
        let p = Arc::new(words.to_vec());
        same.push(p.clone());
        p
    }
}

/// One race packed for the GPU.
pub struct LaneInput {
    pub state: LaneState,
    pub course: Arc<Vec<u32>>,
    pub program: Arc<Vec<u32>>,
    pub lobby: Arc<Vec<u32>>,
    pub skill_state: Vec<u32>,
    /// A name for each skill state word (empty unless asked for).
    pub skill_labels: Vec<String>,
}

impl LaneInput {
    /// Packs the race as it stands (between two steps). `labels`: name the skill state words (slower).
    pub fn new(race: &Race, labels: bool, shared: &Shared) -> LaneInput {
        let state = pack::pack(race);
        let skills = if labels { skills::pack_skills(race) } else { skills::pack_skills_unlabeled(race) };
        LaneInput::assemble(race, &state, &skills, shared)
    }

    /// From a packed state and skill pack (`pack::pack`, `skills::pack_skills`): the caller can build those in a
    /// scratch arena and assemble the lane outside it, so only what the lane keeps is allocated there.
    pub fn assemble(race: &Race, state: &LaneState, skills: &skills::SkillPack, shared: &Shared) -> LaneInput {
        let mut state = state.clone();
        state.bool(layout::R_FRAME_ALL_FINISHED.race(), false);  // as ready_state
        let lobby = shared.lobby(&state.lobby);
        LaneInput {
            state,
            course: shared.course(race),
            program: shared.program(&skills.program),
            lobby,
            skill_state: skills.state.clone(),
            skill_labels: skills.labels.clone(),
        }
    }
}

/// A packed lane's state as a batch runs it: `frame_all_finished` cleared (the GPU's end of step reads it) and its
/// course block, skill program, and lobby data at `course_base` / `skill_base` / `lobby_base` ([`BatchWriter::place`]).
pub fn ready_state(state: &mut LaneState, course_base: u32, skill_base: u32, lobby_base: u32) {
    state.bool(layout::R_FRAME_ALL_FINISHED.race(), false);
    state.u32(layout::R_COURSE_BASE.race(), course_base);
    state.u32(layout::R_SKILL_BASE.race(), skill_base);
    state.u32(layout::R_LOBBY_BASE.race(), lobby_base);
}

/// Lane-fastest planes: word w of lane l at `w * lanes + l`, from each lane's `words` long slice (shorter ones
/// padded with zeros). On every thread, in blocks of 512 lanes by 4 words: each block writes 2 KB runs and reads 16
/// bytes of each lane, which stay in cache for the next block (3 times faster than 64 lanes by 16 words).
fn interleave<'a>(lanes: &[&'a [u32]], words: usize) -> Vec<u32> {
    let mut out = vec![0u32; words * lanes.len()];
    interleave_into(lanes, words, &mut out);
    out
}

/// [`interleave`] into `out` (`words * lanes` long), writing every word.
fn interleave_into<'a>(lanes: &[&'a [u32]], words: usize, out: &mut [u32]) {
    let n = lanes.len();
    assert_eq!(out.len(), words * n);
    if n == 0 || words == 0 {
        return;
    }
    let threads = thread::available_parallelism().map_or(1, |t| t.get());
    let per = words.div_ceil(threads).max(1);
    thread::scope(|s| {
        for (c, chunk) in out.chunks_mut(per * n).enumerate() {
            s.spawn(move || {
                let w0 = c * per;
                let rows = chunk.len() / n;
                const WB: usize = 4;
                const LB: usize = 512;
                for l0 in (0..n).step_by(LB) {
                    for r0 in (0..rows).step_by(WB) {
                        for (l, src) in lanes.iter().enumerate().skip(l0).take(LB) {
                            for r in r0..(r0 + WB).min(rows) {
                                chunk[r * n + l] = src.get(w0 + r).copied().unwrap_or(0);
                            }
                        }
                    }
                }
            });
        }
    });
}

/// A batch of lanes laid out for the device, on the CPU ([`prepare`]): no GPU work, so it can be built on another
/// thread while the GPU runs the previous batch.
pub struct Prepared {
    pub lanes: usize,
    /// The race state planes and the skill state, lane fastest.
    pub state: Vec<u32>,
    pub skill_state: Vec<u32>,
    pub skill_words: usize,
    /// Each distinct course block, skill program, and lobby data block once.
    pub courses: Vec<u32>,
    pub programs: Vec<u32>,
    pub lobbies: Vec<u32>,
}

/// Lays out the lanes: each distinct course block, skill program, and lobby data block once.
/// Sets each input's `course_base`, `skill_base`, and `lobby_base`.
pub fn prepare(inputs: &mut [LaneInput]) -> Prepared {
    let (courses, programs, lobbies) = shared_blocks(inputs);
    let lanes = inputs.len();
    let skill_words = skill_words(inputs);
    let states: Vec<&[u32]> = inputs.iter().map(|x| x.state.words.as_slice()).collect();
    // The scratch planes after the state come out as zeros (the lane slices are shorter).
    let state = interleave(&states, layout::LANE_PLANES as usize);
    let skill: Vec<&[u32]> = inputs.iter().map(|x| x.skill_state.as_slice()).collect();
    let skill_state = interleave(&skill, skill_words);
    Prepared { lanes, state, skill_state, skill_words, courses, programs, lobbies }
}

/// A batch laid out in a [`Staging`] by [`prepare_into`] or a [`BatchWriter`].
pub struct Staged {
    pub lanes: usize,
    pub skill_words: usize,
    pub courses: Vec<u32>,
    pub programs: Vec<u32>,
    pub lobbies: Vec<u32>,
}

/// Host buffers a batch is laid out in, kept from batch to batch ([`Runner::upload_staged`] copies them to the
/// device): the race state planes and the skill state apart, each well under the 4 GB a device may allocate at once.
pub struct Staging<'g> {
    pub state: Buffer<'g>,
    pub skill: Buffer<'g>,
    pub lanes: usize,
    pub skill_words: usize,
    /// The most bytes its skill state may grow to ([`skill_state_bytes`]).
    pub max_skill_bytes: u64,
}

impl<'g> Staging<'g> {
    /// Room for `lanes` lanes of `skill_words` skill state words, of at most `max_skill_bytes` in all
    /// ([`skill_state_bytes`]). Err past that: a "past the device's limit" error, on which the batch is halved.
    pub fn new(gpu: &'g Gpu, lanes: usize, skill_words: usize, max_skill_bytes: u64) -> Result<Staging<'g>> {
        let skill_bytes = (skill_words.max(1) * lanes * 4) as u64;
        if skill_bytes > max_skill_bytes {
            return Err(format!("a skill state of {skill_bytes} bytes is past the device's limit of {max_skill_bytes} bytes"));
        }
        let state = gpu.host_buffer((layout::LANE_PLANES as usize * lanes * 4) as u64)?;
        let skill = gpu.host_buffer(skill_bytes)?;
        Ok(Staging { state, skill, lanes, skill_words: skill_words.max(1), max_skill_bytes })
    }

    /// The two buffers' words: (race state planes, skill state).
    pub fn words_mut(&mut self) -> (&mut [u32], &mut [u32]) {
        (self.state.words_mut().expect("a host buffer"), self.skill.words_mut().expect("a host buffer"))
    }
}

/// [`prepare`] into a staging buffer's words (`state_out`, `skill_out`): no allocation of the batch's size. Err(the
/// skill state words it needs per lane) if they do not fit.
pub fn prepare_into(inputs: &mut [LaneInput], state_out: &mut [u32], skill_out: &mut [u32]) -> std::result::Result<Staged, usize> {
    let lanes = inputs.len();
    let skill_words = skill_words(inputs);
    let state_words = layout::LANE_PLANES as usize * lanes;
    if state_out.len() < state_words || skill_out.len() < skill_words * lanes {
        return Err(skill_words);
    }
    let (courses, programs, lobbies) = shared_blocks(inputs);
    let states: Vec<&[u32]> = inputs.iter().map(|x| x.state.words.as_slice()).collect();
    interleave_into(&states, layout::LANE_PLANES as usize, &mut state_out[..state_words]);
    let skill: Vec<&[u32]> = inputs.iter().map(|x| x.skill_state.as_slice()).collect();
    interleave_into(&skill, skill_words, &mut skill_out[..skill_words * lanes]);
    Ok(Staged { lanes, skill_words, courses, programs, lobbies })
}

/// Writes a batch's lanes straight into a staging buffer's words ([`Runner::upload_staged`]), from several threads,
/// in blocks of [`BatchWriter::BLOCK`] consecutive lanes: each block writes one 64-byte run per word, and a lane needs
/// nothing kept of its own (laying out kept lanes is quick; freeing 50 thousand allocations of 50 KB took 3 s per
/// batch on Windows). Lanes whose skill state is longer than the buffer allows make [`BatchWriter::finish`] fail.
pub struct BatchWriter {
    state_out: *mut u32,
    skill_out: *mut u32,
    lanes: usize,
    skill_cap: usize,
    blocks: Mutex<BatchBlocks>,
    too_long: std::sync::atomic::AtomicUsize,
    skill_max: std::sync::atomic::AtomicUsize,
}

#[derive(Default)]
struct BatchBlocks {
    courses: Vec<u32>,
    course_at: HashMap<usize, u32>,
    programs: Vec<u32>,
    program_at: HashMap<usize, u32>,
    lobbies: Vec<u32>,
    lobby_at: HashMap<usize, u32>,
}

// SAFETY: the writes go to disjoint lanes (each block once, from one thread), within the slice `new` borrowed.
unsafe impl Send for BatchWriter {}
unsafe impl Sync for BatchWriter {}

impl BatchWriter {
    pub const BLOCK: usize = 16;

    /// A writer for `lanes` lanes into a staging buffer's words (borrowed until [`BatchWriter::finish`]). None if
    /// the race state planes do not fit or there is no room for skill state.
    pub fn new(state_out: &mut [u32], skill_out: &mut [u32], lanes: usize) -> Option<BatchWriter> {
        if lanes == 0 || state_out.len() < layout::LANE_PLANES as usize * lanes || skill_out.len() < lanes {
            return None;
        }
        let skill_cap = skill_out.len() / lanes;
        let blocks = Mutex::new(BatchBlocks { programs: vec![0], ..Default::default() });
        Some(BatchWriter {
            state_out: state_out.as_mut_ptr(),
            skill_out: skill_out.as_mut_ptr(),
            lanes,
            skill_cap,
            blocks,
            too_long: 0.into(),
            skill_max: 1.into(),
        })
    }

    /// The offsets of a lane's course block, skill program, and lobby data in the batch's buffers (each block once).
    /// It allocates what the batch keeps: under an arena (crate::arena), call it in `arena::outside`.
    pub fn place(&self, course: &Arc<Vec<u32>>, program: &Arc<Vec<u32>>, lobby: &Arc<Vec<u32>>) -> (u32, u32, u32) {
        let mut b = self.blocks.lock().unwrap();
        let b = &mut *b;
        let c = *b.course_at.entry(Arc::as_ptr(course) as usize).or_insert_with(|| {
            let at = b.courses.len() as u32;
            b.courses.extend_from_slice(course);
            at
        });
        let p = *b.program_at.entry(Arc::as_ptr(program) as usize).or_insert_with(|| {
            let at = b.programs.len() as u32;
            b.programs.extend_from_slice(program);
            at
        });
        let l = *b.lobby_at.entry(Arc::as_ptr(lobby) as usize).or_insert_with(|| {
            let at = b.lobbies.len() as u32;
            b.lobbies.extend_from_slice(lobby);
            at
        });
        (c, p, l)
    }

    /// Lanes `first..first + lanes.len()` (`first` a multiple of BLOCK, at most BLOCK lanes): each (race state words,
    /// skill state words). Missing words are written as zeros, the scratch planes too.
    pub fn put_block(&self, first: usize, lanes: &[(&[u32], &[u32])]) {
        use std::sync::atomic::Ordering::Relaxed;
        assert!(first % Self::BLOCK == 0 && lanes.len() <= Self::BLOCK && first + lanes.len() <= self.lanes);
        let n = self.lanes;
        let longest = lanes.iter().map(|l| l.1.len()).max().unwrap_or(0);
        if longest > self.skill_cap {
            self.too_long.fetch_max(longest, Relaxed);
            return;
        }
        self.skill_max.fetch_max(longest, Relaxed);
        let put = |out: *mut u32, words: usize, parts: &[&[u32]]| {
            for w in 0..words {
                // SAFETY: w * n + first + j is within the slice (checked in new / above), and only this call writes
                // these lanes.
                let row = unsafe { out.add(w * n + first) };
                for (j, part) in parts.iter().enumerate() {
                    unsafe { row.add(j).write(part.get(w).copied().unwrap_or(0)) };
                }
            }
        };
        let states: Vec<&[u32]> = lanes.iter().map(|l| l.0).collect();
        let skills: Vec<&[u32]> = lanes.iter().map(|l| l.1).collect();
        put(self.state_out, layout::LANE_PLANES as usize, &states);
        put(self.skill_out, self.skill_cap, &skills);
    }

    /// The batch, once every lane has been put. Err(the skill state words per lane needed) if some lane's did not
    /// fit.
    pub fn finish(self) -> std::result::Result<Staged, usize> {
        let long = self.too_long.into_inner();
        if long > 0 {
            return Err(long);
        }
        let b = self.blocks.into_inner().unwrap();
        // The planes past the longest skill state hold zeros (written up to the capacity).
        Ok(Staged {
            lanes: self.lanes,
            skill_words: self.skill_max.into_inner(),
            courses: b.courses,
            programs: b.programs,
            lobbies: if b.lobbies.is_empty() { vec![0] } else { b.lobbies },
        })
    }
}

fn skill_words(inputs: &[LaneInput]) -> usize {
    inputs.iter().map(|x| x.skill_state.len()).max().unwrap_or(0).max(1)
}

/// Each distinct course block, skill program, and lobby data block once; sets each input's bases.
fn shared_blocks(inputs: &mut [LaneInput]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    assert!(!inputs.is_empty(), "no lanes");
    let mut courses: Vec<u32> = Vec::new();
    let mut course_at: HashMap<*const Vec<u32>, u32> = HashMap::new();
    let mut programs: Vec<u32> = vec![0];
    let mut program_at: HashMap<*const Vec<u32>, u32> = HashMap::new();
    let mut lobbies: Vec<u32> = Vec::new();
    let mut lobby_at: HashMap<*const Vec<u32>, u32> = HashMap::new();
    for x in inputs.iter_mut() {
        let cb = *course_at.entry(Arc::as_ptr(&x.course)).or_insert_with(|| {
            let at = courses.len() as u32;
            courses.extend_from_slice(&x.course);
            at
        });
        let sb = *program_at.entry(Arc::as_ptr(&x.program)).or_insert_with(|| {
            let at = programs.len() as u32;
            programs.extend_from_slice(&x.program);
            at
        });
        let lb = *lobby_at.entry(Arc::as_ptr(&x.lobby)).or_insert_with(|| {
            let at = lobbies.len() as u32;
            lobbies.extend_from_slice(&x.lobby);
            at
        });
        x.state.u32(layout::R_COURSE_BASE.race(), cb);
        x.state.u32(layout::R_SKILL_BASE.race(), sb);
        x.state.u32(layout::R_LOBBY_BASE.race(), lb);
    }
    if lobbies.is_empty() {
        lobbies.push(0);
    }
    (courses, programs, lobbies)
}

/// A batch of lanes on the device.
pub struct Lanes<'g> {
    pub lanes: usize,
    pub state: Buffer<'g>,
    pub courses: Buffer<'g>,
    pub programs: Buffer<'g>,
    pub skill_state: Buffer<'g>,
    pub lobbies: Buffer<'g>,
    /// Skill state words per lane (the largest race's).
    pub skill_words: usize,
}

impl Lanes<'_> {
    /// The race state planes (`layout::STATE_PLANES` of `lanes` words, lane fastest).
    pub fn read_state(&self, gpu: &Gpu) -> Result<Vec<u32>> {
        gpu.read(&self.state, layout::STATE_PLANES as usize * self.lanes)
    }
    /// The skill state (word w of lane l at `w * lanes + l`).
    pub fn read_skill_state(&self, gpu: &Gpu) -> Result<Vec<u32>> {
        gpu.read(&self.skill_state, self.skill_words * self.lanes)
    }
    /// Whether each lane's race has ended, from a read state.
    pub fn done(&self, state: &[u32]) -> Vec<bool> {
        (0..self.lanes).map(|l| state[layout::R_RACE_DONE.race() as usize * self.lanes + l] != 0).collect()
    }
    /// `count` planes from plane `first` of the race state (word `(p - first) * lanes + lane`).
    pub fn read_planes(&self, gpu: &Gpu, first: u32, count: u32) -> Result<Vec<u32>> {
        gpu.read_at(&self.state, first as usize * self.lanes, count as usize * self.lanes)
    }
    /// How many lanes' races have ended (reads one plane).
    pub fn count_done(&self, gpu: &Gpu) -> Result<usize> {
        Ok(self.active_range(gpu)?.0)
    }

    /// Reads `R_RACE_DONE` (one plane) and returns `(done_count, lane_offset, active_groups)` covering the
    /// tightest 64-lane workgroup span `[first_active_wg ..= last_active_wg]` of unfinished lanes.
    pub fn active_range(&self, gpu: &Gpu) -> Result<(usize, u32, u32)> {
        let plane: Vec<u32> = gpu.read_at(&self.state, layout::R_RACE_DONE.race() as usize * self.lanes, self.lanes)?;
        let mut done = 0usize;
        let mut first_active = usize::MAX;
        let mut last_active = 0usize;
        for (l, &v) in plane.iter().enumerate() {
            if v != 0 {
                done += 1;
            } else {
                if first_active == usize::MAX {
                    first_active = l;
                }
                last_active = l;
            }
        }
        if done == self.lanes {
            return Ok((done, 0, 0));
        }
        let first_wg = (first_active as u32) / 64;
        let last_wg = (last_active as u32) / 64;
        Ok((done, first_wg * 64, last_wg - first_wg + 1))
    }
}

/// How many lanes of `skill_words` skill state words a batch should have on this device: as many as fit in 60 % of
/// the device memory this process can still have and, for the staging buffer, half of the system memory the device
/// can see ([`Gpu::memory_available`]), in multiples of 4096, from 4096 to 65536, and no more than a buffer can hold
/// ([`max_lanes`], with `max_skill_bytes` of skill state from [`skill_state_bytes`]). More lanes hide memory latency: on
/// the RX 7900 XT the GPU steps 2208 races/s with 16384 lanes, 3494 with 32768 and 3809 with 65536, where the largest
/// kernels have as many waves as their registers allow.
pub fn batch_lanes(gpu: &Gpu, skill_words: usize, max_skill_bytes: u64) -> usize {
    let per_lane = ((layout::LANE_PLANES as usize + skill_words) * 4) as u64;
    let (device, host) = gpu.memory_available();
    let fit = (device / 10 * 6).min(host / 2) / per_lane;
    ((fit as usize) / 4096 * 4096).clamp(4096, 131072).min(max_lanes(gpu, skill_words, max_skill_bytes))
}

/// The most bytes of skill state a batch of races with observed skills holds. On the RX 7900 XT (driver 26.8.1) such
/// batches came back wrong past 2^31 bytes of skill state (the words of observed skills placed there: a superset of
/// silent candidates, or a live skill's slot), and a kernel looping on such a word lost the device; batches without
/// observed skills were right with 3.5 GB of it. The cause is not known.
pub const MAX_SKILL_STATE_BYTES: u64 = 1 << 31;

/// The most bytes of skill state a batch may hold: [`MAX_SKILL_STATE_BYTES`] when a race has observed skills
/// (`observed`), else as much as a buffer can.
pub fn skill_state_bytes(gpu: &Gpu, observed: bool) -> u64 {
    if observed { gpu.info.max_buffer_bytes.min(MAX_SKILL_STATE_BYTES) } else { gpu.info.max_buffer_bytes }
}

/// The most lanes of `skill_words` skill state words whose state buffers a kernel can address
/// (`DeviceInfo::max_buffer_bytes`: 4 GB at most) and whose skill state fits `max_skill_bytes`, in whole waves. A lobby
/// of 18 runners with many skills has twice the skill state of one of 10, and 65536 lanes of it would not fit a buffer.
pub fn max_lanes(gpu: &Gpu, skill_words: usize, max_skill_bytes: u64) -> usize {
    let state = gpu.info.max_buffer_bytes / (layout::LANE_PLANES as u64 * 4);
    let skill = max_skill_bytes.min(gpu.info.max_buffer_bytes) / (skill_words.max(1) as u64 * 4);
    (state.min(skill) as usize / 64 * 64).max(64)
}

/// A step kernel's own subgroup size, unless UMA_GPU_WAVE sets one for all (0: the device's default for kernels).
/// The skill kernels run 10 % faster in 64-lane subgroups on the RX 7900 XT, the others faster in 32-lane ones
/// (their scalar work, program reads and loops over skills and terms, is shared by twice the lanes).
pub fn preferred_wave(gpu: &Gpu, _kernel: &str) -> u32 {
    if gpu.wave_from_env {
        return 0;
    }
    // Wave32 for all kernels: doubles VGPR occupancy on RDNA3 for skill kernels (from 5 to 10 waves/SIMD)
    // and halves wave divergence across independent seeds & diverse lobbies!
    32
}

/// The step kernels of one device.
pub struct Runner<'g> {
    gpu: &'g Gpu,
    kernels: Vec<Kernel<'g>>,
}

impl<'g> Runner<'g> {
    pub fn new(gpu: &'g Gpu) -> Result<Runner<'g>> {
        Self::with(gpu, &[])
    }

    /// The step kernels with some replaced by name (`replace`: name, SPIR-V), e.g. a probe that times part of one.
    pub fn with(gpu: &'g Gpu, replace: &[(&str, &[u8])]) -> Result<Runner<'g>> {
        Self::with_options(gpu, replace, false)
    }

    /// [`Runner::with`], built with live slots when `live` is set: for lanes that may hold a live skill
    /// (`gpu::skills::PR_FLAG_LIVE`). Such kernels run other lanes right too, slower.
    pub fn with_options(gpu: &'g Gpu, replace: &[(&str, &[u8])], live: bool) -> Result<Runner<'g>> {
        let list: Vec<(&[u8], usize, u32)> = STEP_KERNELS
            .iter()
            .map(|&(name, spirv)| {
                let spirv = replace.iter().find(|r| r.0 == name).map_or(spirv, |r| r.1);
                (spirv, KERNEL_BUFFERS, KERNEL_PUSH_BYTES)
            })
            .collect();
        let waves: Vec<u32> = STEP_KERNELS.iter().map(|&(name, _)| preferred_wave(gpu, name)).collect();
        let kernels = gpu.kernels_specialized(&list, &waves, live)?;
        Ok(Runner { gpu, kernels })
    }

    /// Each step kernel's name and the driver's register and scratch use, where the driver reports them.
    pub fn kernel_stats(&self) -> Vec<(&'static str, Option<KernelStats>)> {
        STEP_KERNELS.iter().map(|&(name, _)| name).zip(self.kernels.iter().map(|k| k.stats())).collect()
    }

    /// Uploads the lanes ([`prepare`], then [`Runner::upload_prepared`]).
    pub fn upload(&self, inputs: &mut [LaneInput]) -> Result<Lanes<'g>> {
        self.upload_prepared(&prepare(inputs))
    }

    /// Copies prepared lanes to the device.
    pub fn upload_prepared(&self, p: &Prepared) -> Result<Lanes<'g>> {
        Ok(Lanes {
            lanes: p.lanes,
            state: self.gpu.upload(&p.state)?,
            courses: self.gpu.upload(&p.courses)?,
            programs: self.gpu.upload(&p.programs)?,
            skill_state: self.gpu.upload(&p.skill_state)?,
            lobbies: self.gpu.upload(&p.lobbies)?,
            skill_words: p.skill_words,
        })
    }

    /// Copies a batch from `staging` ([`prepare_into`]) to the device, into `reuse`'s buffers when they are large
    /// enough (they are dropped otherwise).
    pub fn upload_staged(&self, staging: &Staging, s: &Staged, reuse: Option<Lanes<'g>>) -> Result<Lanes<'g>> {
        let state_bytes = (layout::LANE_PLANES as usize * s.lanes * 4) as u64;
        let skill_bytes = (s.skill_words * s.lanes * 4) as u64;
        let (state, skill_state) = match reuse {
            Some(l) if l.state.size >= state_bytes && l.skill_state.size >= skill_bytes => (l.state, l.skill_state),
            _ => (self.gpu.device_buffer(state_bytes)?, self.gpu.device_buffer(skill_bytes)?),
        };
        self.gpu.copy(&[(&staging.state, 0, &state, 0, state_bytes), (&staging.skill, 0, &skill_state, 0, skill_bytes)])?;
        Ok(Lanes {
            lanes: s.lanes,
            state,
            courses: self.gpu.upload(&s.courses)?,
            programs: self.gpu.upload(&s.programs)?,
            skill_state,
            lobbies: self.gpu.upload(&s.lobbies)?,
            skill_words: s.skill_words,
        })
    }

    /// Runs `n` steps of every lane (ended races stay as they are) in one submission.
    pub fn steps(&self, lanes: &Lanes, params: &Buffer, n: u32) -> Result<Duration> {
        self.steps_range(lanes, params, n, 0, (lanes.lanes as u32).div_ceil(64))
    }

    /// Runs `n` steps over the active workgroup slice `[lane_offset .. lane_offset + groups * 64)`.
    pub fn steps_range(&self, lanes: &Lanes, params: &Buffer, n: u32, lane_offset: u32, groups: u32) -> Result<Duration> {
        if n == 0 || groups == 0 {
            return Ok(Duration::ZERO);
        }
        let kernels: Vec<&Kernel> = self.kernels.iter().collect();
        let push: [u32; 3] = [lanes.lanes as u32, DT.to_bits(), lane_offset];
        let buffers = [&lanes.state, params, &lanes.courses, &lanes.programs, &lanes.skill_state, &lanes.lobbies];
        self.gpu.dispatch_sequence(&kernels, &buffers, as_bytes(&push), groups, n)
    }

    /// Runs `n` steps (in submissions of up to 20) with a timestamp after every kernel; returns each step kernel's
    /// name and GPU time over the `n` steps.
    pub fn profile(&self, lanes: &Lanes, params: &Buffer, n: u32) -> Result<Vec<(&'static str, Duration)>> {
        self.profile_range(lanes, params, n, 0, (lanes.lanes as u32).div_ceil(64))
    }

    /// [`Runner::profile`] restricted to an active workgroup slice.
    pub fn profile_range(&self, lanes: &Lanes, params: &Buffer, n: u32, lane_offset: u32, groups: u32) -> Result<Vec<(&'static str, Duration)>> {
        let kernels: Vec<&Kernel> = self.kernels.iter().collect();
        let push: [u32; 3] = [lanes.lanes as u32, DT.to_bits(), lane_offset];
        let buffers = [&lanes.state, params, &lanes.courses, &lanes.programs, &lanes.skill_state, &lanes.lobbies];
        let mut total = vec![Duration::ZERO; kernels.len()];
        let mut left = n;
        while left > 0 {
            let k = left.min(20);
            let per = self.gpu.profile_sequence(&kernels, &buffers, as_bytes(&push), groups, k)?;
            for (t, p) in total.iter_mut().zip(per) {
                *t += p;
            }
            left -= k;
        }
        Ok(STEP_KERNELS.iter().map(|&(name, _)| name).zip(total).collect())
    }

    /// Runs `n` steps in as many submissions as it takes to keep each near `budget` (Windows resets a GPU that
    /// stays busy for 2 s). `pace` carries the measured time per step from call to call (start it at zero).
    pub fn steps_paced(&self, lanes: &Lanes, params: &Buffer, n: u32, budget: Duration, pace: &mut Duration) -> Result<Duration> {
        self.steps_paced_range(lanes, params, n, budget, pace, 0, (lanes.lanes as u32).div_ceil(64))
    }

    /// [`Runner::steps_paced`] restricted to an active workgroup slice.
    pub fn steps_paced_range(
        &self,
        lanes: &Lanes,
        params: &Buffer,
        n: u32,
        budget: Duration,
        pace: &mut Duration,
        lane_offset: u32,
        groups: u32,
    ) -> Result<Duration> {
        if groups == 0 {
            return Ok(Duration::ZERO);
        }
        let mut total = Duration::ZERO;
        let mut left = n;
        while left > 0 {
            let k = if pace.is_zero() { 1 } else { ((budget.as_secs_f64() / pace.as_secs_f64()) as u32).clamp(1, left) };
            let k = k.min(left);
            let t = self.steps_range(lanes, params, k, lane_offset, groups)?;
            *pace = t / k;
            total += t;
            left -= k;
        }
        Ok(total)
    }
}
