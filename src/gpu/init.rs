//! GPU-side race initialization: build one CPU template per distinct lobby (`LobbyTemplate`), upload only the
//! templates and per-lane `(seed, template_idx)`, and execute `race::init` draws + `field::init_before_start` +
//! `first_frame` (`dt = 0.0`) directly on the GPU. Produces bit-identical `RaceState` and `SkillState` to CPU
//! `race::init` + `tick::start` + `pack` + `pack_skills_opts(..., false)`.

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::context::Result;
use super::layout;
use super::run::{KERNEL_BUFFERS, KERNEL_PUSH_BYTES, Lanes, Shared};
use super::{Buffer, Gpu, Kernel, as_bytes, pack, shaders, skills};
use crate::api::RaceInput;
use crate::data::GameData;
use crate::sim::{race, tick};

/// Static per-horse metadata that does not vary across seeds of a lobby.
#[derive(Clone, Debug)]
pub struct HorseStaticMeta {
    pub running_style: i32,
    pub skill_ids: Vec<i32>,
}

/// Pre-`tick::start` template for one distinct lobby, built once on the CPU and cloned per seed on the GPU.
pub struct LobbyTemplate {
    /// Pre-`tick::start` mutable lane state words (`STATE_PLANES` long).
    pub state: Vec<u32>,
    /// Pre-`tick::start` skill state words.
    pub skill_state: Vec<u32>,
    /// Skill state labels (non-empty only when requested with `labels = true`).
    pub skill_labels: Vec<String>,
    /// Shared course block.
    pub course: Arc<Vec<u32>>,
    /// Shared skill program with the `PR_INIT` construct tape appended.
    pub program: Arc<Vec<u32>>,
    /// Shared read-only `LobbyData` built post-`tick::start` (has post-`init_base_status_adjust` base stats,
    /// `precomp_*`, `template_perm_*`, `bts_phase`, `cp_base_power_stat`).
    pub lobby: Arc<Vec<u32>>,
    /// Whether any horse has a priority-1 skill (requiring `stage_skills_first` during `first_frame`).
    pub has_prio1: bool,
    /// Per-horse static metadata for `HorseResult` / `HorseOutcome` readback.
    pub horse_meta: Vec<HorseStaticMeta>,
}

impl LobbyTemplate {
    /// Builds a GPU-init template for `input`'s lobby. Returns `None` if the lobby has items, fails `pack::fits`,
    /// or panics during CPU init/start (the caller routes such lanes to the CPU).
    pub fn build(input: &RaceInput, data: &GameData, labels: bool, shared: &Shared) -> Option<LobbyTemplate> {
        if input.horses.iter().any(|h| !h.item_ids.is_empty()) {
            return None;
        }
        catch_unwind(AssertUnwindSafe(|| {
            let mut pre = race::init(input, data);
            pre.record_frames = false;
            if !pack::fits(&pre) {
                return None;
            }
            let mut post = pre.clone();
            tick::start(&mut post);
            if !pack::fits(&post) {
                return None;
            }
            let mut pre_state = pack::pack(&pre);
            pre_state.bool(layout::R_FRAME_ALL_FINISHED.race(), false);
            let pre_skills = skills::pack_skills_for_init(&pre, labels);
            let post_state = pack::pack(&post);
            let has_prio1 = pre.horses.iter().any(|h| h.skill_manager.skills.iter().any(|s| s.priority == 1));
            let horse_meta = pre
                .horses
                .iter()
                .map(|h| HorseStaticMeta {
                    running_style: h.horse_data.running_style as i32,
                    skill_ids: h.skill_manager.skills.iter().map(|s| s.id).collect(),
                })
                .collect();
            Some(LobbyTemplate {
                state: pre_state.words,
                skill_state: pre_skills.state,
                skill_labels: pre_skills.labels,
                course: shared.course(&pre),
                program: shared.program(&pre_skills.program),
                lobby: shared.lobby(&post_state.lobby),
                has_prio1,
                horse_meta,
            })
        }))
        .ok()
        .flatten()
    }
}

/// Sentinel template index for padding or skipped lanes (`R_RACE_DONE = 1`, skipped by init & step kernels).
pub const NO_TEMPLATE: u32 = u32::MAX;

/// Cached GPU kernels for initializing a batch of lanes directly on the device.
pub struct GpuInitializer<'g> {
    gpu: &'g Gpu,
    construct: Kernel<'g>,
    gate: Kernel<'g>,
    start: Kernel<'g>,
    pre_update: Kernel<'g>,
    skills_first: Kernel<'g>,
    skills_second: Kernel<'g>,
    update_horses: Kernel<'g>,
    tail: Kernel<'g>,
}

impl<'g> GpuInitializer<'g> {
    pub fn new(gpu: &'g Gpu) -> Result<GpuInitializer<'g>> {
        let wave = if gpu.wave_from_env { 0 } else { 32 };
        let list: [(&[u8], usize, u32); 8] = [
            (shaders::STAGE_INIT_CONSTRUCT, KERNEL_BUFFERS + 1, KERNEL_PUSH_BYTES),
            (shaders::STAGE_INIT_GATE, KERNEL_BUFFERS, KERNEL_PUSH_BYTES),
            (shaders::STAGE_INIT_START, KERNEL_BUFFERS, KERNEL_PUSH_BYTES),
            (shaders::STAGE_PRE_UPDATE, KERNEL_BUFFERS, KERNEL_PUSH_BYTES),
            (shaders::STAGE_SKILLS_FIRST, KERNEL_BUFFERS, KERNEL_PUSH_BYTES),
            (shaders::STAGE_SKILLS_SECOND, KERNEL_BUFFERS, KERNEL_PUSH_BYTES),
            (shaders::STAGE_UPDATE_HORSES, KERNEL_BUFFERS, KERNEL_PUSH_BYTES),
            (shaders::STAGE_INIT_TAIL, KERNEL_BUFFERS, KERNEL_PUSH_BYTES),
        ];
        let waves = [wave; 8];
        let mut ks = gpu.kernels_specialized(&list, &waves, false)?.into_iter();
        Ok(GpuInitializer {
            gpu,
            construct: ks.next().unwrap(),
            gate: ks.next().unwrap(),
            start: ks.next().unwrap(),
            pre_update: ks.next().unwrap(),
            skills_first: ks.next().unwrap(),
            skills_second: ks.next().unwrap(),
            update_horses: ks.next().unwrap(),
            tail: ks.next().unwrap(),
        })
    }

    /// Allocates (or reuses) device state buffers, uploads the templates and `(seed, template_idx)` table, and runs
    /// the GPU init pipeline (`init_construct` → `init_gate` → `init_start` → `first_frame` → `init_tail`).
    ///
    /// Returns `(lanes_on_device, per_template_(course_base, skill_base, lobby_base), gpu_init_time)`.
    pub fn init_batch(
        &self,
        templates: &[Option<LobbyTemplate>],
        lane_specs: &[(i32, Option<usize>)],
        params: &Buffer,
        max_skill_bytes: u64,
        reuse: Option<Lanes<'g>>,
    ) -> Result<(Lanes<'g>, Vec<(u32, u32, u32)>, Duration)> {
        let lanes = lane_specs.len();
        assert!(lanes > 0, "empty batch");

        // Deduplicate shared course, program, and lobby blocks across all present templates.
        let mut courses: Vec<u32> = Vec::new();
        let mut course_at: HashMap<*const Vec<u32>, u32> = HashMap::new();
        let mut programs: Vec<u32> = vec![0];
        let mut program_at: HashMap<*const Vec<u32>, u32> = HashMap::new();
        let mut lobbies: Vec<u32> = Vec::new();
        let mut lobby_at: HashMap<*const Vec<u32>, u32> = HashMap::new();

        let mut bases: Vec<(u32, u32, u32)> = vec![(0, 0, 0); templates.len()];
        let mut skill_words = 1usize;
        let mut any_prio1 = false;

        for (tidx, opt) in templates.iter().enumerate() {
            let Some(t) = opt else { continue };
            skill_words = skill_words.max(t.skill_state.len());
            any_prio1 |= t.has_prio1;
            let cb = *course_at.entry(Arc::as_ptr(&t.course)).or_insert_with(|| {
                let at = courses.len() as u32;
                courses.extend_from_slice(&t.course);
                at
            });
            let sb = *program_at.entry(Arc::as_ptr(&t.program)).or_insert_with(|| {
                let at = programs.len() as u32;
                programs.extend_from_slice(&t.program);
                at
            });
            let lb = *lobby_at.entry(Arc::as_ptr(&t.lobby)).or_insert_with(|| {
                let at = lobbies.len() as u32;
                lobbies.extend_from_slice(&t.lobby);
                at
            });
            bases[tidx] = (cb, sb, lb);
        }
        if courses.is_empty() {
            courses.push(0);
        }
        if lobbies.is_empty() {
            lobbies.push(0);
        }

        let state_bytes = (layout::LANE_PLANES as usize * lanes * 4) as u64;
        let skill_bytes = (skill_words * lanes * 4) as u64;
        if skill_bytes > max_skill_bytes {
            return Err(format!("a skill state of {skill_bytes} bytes is past the device's limit of {max_skill_bytes} bytes"));
        }

        // Pack InitData buffer:
        // [0] state_words, [1] skill_words, [2] lane_meta_off, [3] templates_off
        // lane_meta: lanes * 2 words = [seed, tidx]
        // templates: templates.len() * 6 words = [st_off, sk_off, sk_len, cb, sb, lb]
        // payload: concatenated template state + skill_state words
        let state_words = layout::STATE_PLANES as usize;
        let lane_meta_off = 4usize;
        let templates_off = lane_meta_off + lanes * 2;
        let payload_off = templates_off + templates.len() * 6;
        let total_payload: usize = templates
            .iter()
            .filter_map(|o| o.as_ref())
            .map(|t| state_words + t.skill_state.len())
            .sum();
        let mut init_words: Vec<u32> = Vec::with_capacity(payload_off + total_payload);
        init_words.extend([state_words as u32, skill_words as u32, lane_meta_off as u32, templates_off as u32]);
        for &(seed, opt_t) in lane_specs {
            let tidx = match opt_t {
                Some(t) if templates[t].is_some() => t as u32,
                _ => NO_TEMPLATE,
            };
            init_words.push(seed as u32);
            init_words.push(tidx);
        }
        init_words.resize(payload_off, 0);
        for (tidx, opt) in templates.iter().enumerate() {
            let Some(t) = opt else { continue };
            let st_off = init_words.len() as u32;
            debug_assert_eq!(t.state.len(), state_words);
            init_words.extend_from_slice(&t.state);
            let sk_off = init_words.len() as u32;
            let sk_len = t.skill_state.len() as u32;
            init_words.extend_from_slice(&t.skill_state);
            let (cb, sb, lb) = bases[tidx];
            let td = templates_off + tidx * 6;
            init_words[td..td + 6].copy_from_slice(&[st_off, sk_off, sk_len, cb, sb, lb]);
        }

        // Allocate or reuse device buffers (no host Staging buffer!).
        let (state, skill_state) = match reuse {
            Some(l) if l.state.size >= state_bytes && l.skill_state.size >= skill_bytes => (l.state, l.skill_state),
            _ => (self.gpu.device_buffer(state_bytes)?, self.gpu.device_buffer(skill_bytes)?),
        };
        let courses_buf = self.gpu.upload(&courses)?;
        let programs_buf = self.gpu.upload(&programs)?;
        let lobbies_buf = self.gpu.upload(&lobbies)?;
        let init_buf = self.gpu.upload(&init_words)?;

        let groups = (lanes as u32).div_ceil(64);
        let push_zero: [u32; 3] = [lanes as u32, 0.0f32.to_bits(), 0];
        let t0 = Instant::now();
        self.construct.dispatch(
            &[&state, params, &courses_buf, &programs_buf, &skill_state, &lobbies_buf, &init_buf],
            as_bytes(&push_zero),
            groups,
        )?;
        let mut seq: Vec<&Kernel> = Vec::with_capacity(7);
        seq.push(&self.gate);
        seq.push(&self.start);
        seq.push(&self.pre_update);
        if any_prio1 {
            seq.push(&self.skills_first);
        }
        seq.push(&self.skills_second);
        seq.push(&self.update_horses);
        seq.push(&self.tail);
        self.gpu.dispatch_sequence(
            &seq,
            &[&state, params, &courses_buf, &programs_buf, &skill_state, &lobbies_buf],
            as_bytes(&push_zero),
            groups,
            1,
        )?;
        let init_time = t0.elapsed();

        Ok((
            Lanes {
                lanes,
                state,
                courses: courses_buf,
                programs: programs_buf,
                skill_state,
                lobbies: lobbies_buf,
                skill_words,
            },
            bases,
            init_time,
        ))
    }
}
