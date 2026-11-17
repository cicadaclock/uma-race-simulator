# GPU backend (Vulkan GLSL)

Runs whole races on the GPU, one race per lane, with every result bit for bit the CPU's (`sim::simulate`). The CPU
sim stays the reference: every kernel is checked against it, and a race the GPU cannot run or flags is run on the CPU.

**Status.** Every stage of the race step is ported and whole races run on the GPU. On an RX 7900 XT (driver 26.8.1)
the self-test, the stage checks, the lockstep race check and the entry point's check all pass, and 131072 seeds of a
lobby give the CPU's results at 4740 races/s of stepping, 3660 end to end, against 680 on the CPU's 12 threads.

Not ported, by decision (see "Decisions"): items, the pre-July-2026 pacemaker, and the analysis hook
`muted_mechanics`. `GpuSim` runs such races on the CPU. The analysis hooks `observed_skills`, `muted_skills` and
`track_positioning` are ported (see "Analysis outputs").

## Using it from the app

```rust
let gpu = uma_race_sim::gpu::Gpu::new()?;
let sim = uma_race_sim::gpu::GpuSim::new(&gpu, &data)?; // builds the kernels (from the pipeline cache after the first time)
let results = sim.results(&inputs)?;                    // per race, per runner: sim::simulate(x, &data).results
```

`GpuSim::results` (`src/gpu/simulate.rs`) gives every race's results (`HorseResult`, all fields) in input order.
`results_with_report` also says what ran where (`Report`: GPU races, batches, lobbies, CPU races, flagged races, the
time building and stepping).

- **Give it many seeds of few lobbies.** The lanes of a subgroup (32 or 64) share each pass of the skill kernels only
  if they have the same skill program. `GpuSim` groups the races by lobby (everything but the seed) whatever order they
  come in, and puts lobbies of similar course length in the same batch, since a batch runs until its longest race
  ends. A call with a different lobby in every race still gives the right results, with the skill stages many times
  slower. Races that differ only in one observed skill that is not silent (a skill trial's added skill) share a
  program all the same: that skill is kept in the lane's state (see "The live skill").
- **Use the arena allocator.** Building the races (`race::init`, `tick::start`, packing) is the CPU's share, and it
  is five times faster when the program's global allocator is `arena::ArenaAllocator`
  (`#[global_allocator] static A: ArenaAllocator = ArenaAllocator;`, as in `gpu_bench` and `gpu_results`): each race
  is then built in one region and released at once. Without it the results are the same.
- **Batches** are as large as fit (`run::batch_lanes`: 60 % of the device memory this process can still have, from
  `VK_EXT_memory_budget`, and half the host memory, 4096 to 65536 lanes, and no more than fit a buffer a kernel
  can address, 4 GB at most, and 2 GB of skill state when a race has observed skills (`run::MAX_SKILL_STATE_BYTES`:
  larger such batches came back wrong on the RX 7900 XT, cause unknown): `run::max_lanes`; `GpuSim::batch` sets
  one). A call with a live skill runs on kernels built for it (`UMA_LIVE_SLOTS`, see "The live skill"). A batch that
  runs out of memory all the same is halved and run again. The CPU builds batch b + 1 (all threads but one) while
  the GPU runs batch b.
- **A race never comes back wrong.** These run on the CPU: races the GPU does not have (`gpu::needs_cpu`), races a
  kernel flags (`gpu_fault`: a pool or list overflow, a skill state access out of range, a division refinement that
  did not settle), races that cannot be packed (for example more skill modifiers at the start than the pool holds),
  and races still running after 18000 steps. A flagged race ends at its next step (end_step), so its batch does not
  wait for it.
- A `Gpu` can be shared by threads (its queue and pools are locked), but two `GpuSim` calls at once share the
  device's memory, so they should set `batch` themselves.

## Analysis outputs

`GpuSim::outcomes_with_report` gives each race's results and, per horse, what a skill analysis scores
(`RaceOutcome`): every skill with its skill events and effect spans (each activation of a detail, and of a detail
that activates the skill), the total length of its rushed spans, and with `HorseInput::track_positioning` a bit per
phase it entered ahead of every other horse of its running style (`sim::positioning`, which the CPU keeps too).
`simulate::cpu_outcome` is the same from a CPU race, and `gpu_results --outcomes` compares the two on every race.

- *Counters.* Each skill has two state words (`SC`), and a lane's counters lead its skill state in horse and skill
  order, so one read of the leading words of the skill buffer finds them in every lane.
- *Observed skills* draw from their own generator, packed in the skill state (`PS_OWN_RNG`): the skill kernels keep
  `rng_stream` on it while the skill updates (`skill::on_skill_stream`), and the random reservation gives each one a
  coin of its own. A *silent* skill (observed and muted) is absent to the rest of the race: it adds no
  previous-frame detail, no used id or activation count, no holder to `same_skill_horse_count`, and takes no pick
  from the race. A *muted* skill stops before its effects, except types 36 / 37. An observed skill that wins its coin
  takes the place of the race's last pick, so the silent skills toss theirs after the others: otherwise the pick
  replaced could be a silent skill's, and the race's own pick would stay (one skill race in 300 when a horse held
  both, `skill::update_random_activate_skill_id_list`).
- *Positioning and rushed spans* are horse fields: the test before the step in begin_step, the entered phases and
  the rushed spans (`record::record_spans`) in end_step.

What the checks reach: `synth::lobby_varied` gives about half its lobbies the hooks (a horse watching 10 to 60 extra
skills, observed skills that are not silent, a muted skill, tracked positioning), so every check covers them.

The skill races of a skill survey differ only in the skill under test, which is each lane's live skill, so the races
of one variation (seed, gates and conditions) share a program. On the RX 7900 XT the 187832 skill races of a survey
(Taiki Shuttle, the 16 dirt courses of the team trial pool) take 42.4 s, every one identical to the CPU's, where
they took 262 s with a program per race (164 s of it laying out and uploading 187832 programs of 72 KB). The CPU,
which resumes skill races from stops of a shared race, takes 76 to 92 s for the whole survey. Its watching races
(190 skills watched on one horse, 1600 races) take 3.6 s there and 49 s on the GPU: too few lanes, each with a
large skill state.

## Design

**Parallel across races, never within one.** Each lane runs one whole race in the CPU's order: entry order, one
`System.Random` per race, the .NET introsort. Nothing is double-buffered and no generator is split, so a GPU race
matches `sim::` seed for seed. A step is ten kernels in a row (`run::STEP_KERNELS`: begin_step, the eight stages of
`tick::Stage`, end_step), each one dispatch over all lanes.

| Kernel | What it does |
|---|---|
| begin_step | the race clock |
| pre_update | scan view, near / visible / duel-candidate lists, blocking, lane space, modifier timers |
| skills_first, skills_second | the per-frame skill update for priority-1 and priority-0 skills: condition terms, preconditions, cooldowns, activation, the target types, ability values and durations, additional activations, time extensions, the random reservation (ability types 36 / 37) |
| update_horses | min / max / target speed, acceleration, HP, position keep, rushing, overtaking, lane planning and moves, last spurt, downhill mode, conserve power, the course path, block and order timers, the finish time, `skill::clear_skills` at the finish |
| field | the field update, including the pacemaker (July 2026 courses on) |
| post_update | the per-horse bookkeeping after the field |
| order | the order sort, the last frame's finish order and defeat reasons |
| end_of_frame | the skill caches (`prev_activated_skills`, the heal history) |
| end_step | the distance spread, the course events (ground, straights, corners, lane width, slopes), `race_done` |

**Buffers.** 0: the race state, one plane of `lanes` words per value with the lane fastest, so a wave reads
consecutive words; scratch planes follow it. 1: the race parameters. 2: per-course blocks (the lane animation, the
overrun animation, the goal frame). 3: skill programs. 4: the skill state. Courses and programs are kept once per
batch (`run::Shared`), and each lane points at its own.

**The state layout** lives in `src/gpu/layout_spec.rs`, one line per field. `build.rs` generates the GLSL accessors
(`race_state.glsl`: `h_distance(h)`, `set_h_distance(h, v)`, ...) and the Rust plane constants (`gpu::layout`) from
it; `gpu::pack` fills a lane from a `Race`, and the stage check stops if any field was left out. The skill records
are in `src/gpu/skill_spec.rs`, generated the same way. A lane of a 10-runner lobby holds about 46 KB of race state
and 53 KB of skill state.

**Float semantics** are handled in four places:

| Where | What |
|---|---|
| `src/gpu/spirv.rs` | At load time, every float op in the SPIR-V gets `NoContraction` (no fused multiply-add), and the entry point gets the float-controls modes the device supports: denormals preserved, signed zero / Inf / NaN preserved, round to nearest even. This does not depend on writing `precise` in the GLSL. |
| `shaders/lib/exact.glsl` | The `sim::util` helpers with the game's NaN and signed-zero behaviour, and `/` and `sqrt` in f32 and f64 (`div_rn32`, `div_rn64`, `sqrt_rn32`, `sqrt_rn64`), correctly rounded for every input, subnormals and specials included. Vulkan only promises 2.5 ulp for `/`; the RX 7900 XT misrounds 30 % of f32 quotients, 26 % of f64 quotients and 15 % of f32 roots, and is far off for subnormals. So the hardware result is only a starting guess: an f32 guess that doesn't settle is replaced by the device's f64 quotient or root and refined with exact f64 residuals; overflow is decided exactly beforehand. The f64 guess is multiplied by 1 + 2^-52 before rounding, so that no compiler can narrow `float(double(a) / double(b))` back to the f32 division (the AMD driver did, and 329 subnormal divisions failed). A refinement that still doesn't settle, which a device within Vulkan's precision cannot produce, sets `FAULT_EXACT` in the lane. |
| `Gpu::new` | Probes whether `fma()` rounds once. Vulkan allows two roundings, and lavapipe does round twice. The answer goes to every kernel as specialization constants: with a fused fma the refinements use fma residuals; without, exact f64 residuals (f32) and Dekker products (f64). |
| `gpu_selftest` | Runs all of the above on the device and compares bit for bit with the Rust functions the CPU sim uses. |

`Mathf.Pow` / `Mathf.Log10` (`shaders/lib/transcend.glsl`) are computed in double-double (about 2^-96), so the f64
value before the final rounding is the correctly rounded one. Every input comes from a stat clamped to [1, 2000], so
`gpu_mathcheck` tries all 92 M f32 stats at each of the 8 call sites against the CPU's libm (on lavapipe against
glibc, all 735 M match). The HP formula's `Pow(x, 2)` is `x * x` on the GPU, checked against the CPU's for every f32
in [-256, 256].

**The race RNG** is part of the race state (seed array, `inext`, `inextp`, draw count), so a stage that draws a
different number of times, or in a different order, shows up as a mismatch.

**Skill modifiers** (`shaders/lib/modifiers.glsl`). The Rust keeps one list per parameter. The GPU keeps one pool per
horse ordered by parameter, with each parameter's entries in list order, the only order any operation depends on.
The pool holds 24 entries (14 is the most in 963 replays); overflow sets `gpu_fault`. A mask per horse (`mod_mask`)
makes a lookup of a parameter the pool lacks, most of them, a single read.

**The course path** (`shaders/lib/course_path.glsl`) reproduces `lanes::calc_world_transform` bit for bit, including
the f64 `%` of the overrun loop.

**Skills.** The skill program is built on the CPU once per race and never changes: the parsed condition terms, the
abilities with their value and duration tables, the runners' fixed data, and where each piece of state lives. The
skill state is what changes: per detail (`is_activated`, time left, cooldown, the wake), per ability (the value on
activation, additional activations, the modifier ids it pushed, as runs of consecutive ids), per stateful term, and
the lists (used ids, active details, last frame's details, reserved ids, the heal history). Whatever the CPU decides
while building a skill (parsing, the windows and lots drawn at construction, the zero-DT first frame) stays on the
CPU and is packed.

- *The wake.* The CPU skips skills and conditions that cannot fire yet: each condition collection has a wake
  (`trigger::Wake`: the phase and distance below which it is false, and a sentinel, the term that failed last time),
  recomputed after every update, and a skill whose collections are all asleep is skipped (`is_dormant`). The GPU
  keeps the same wake in the detail's state and recomputes it the CPU's way, so the checks compare it word for word.
  In a 10-runner lobby 81 % of the per-frame skill updates are dormant.
- *What a wave updates.* A wave runs a skill's update when any of its lanes needs it, and the lanes differ: over 64
  seeds of the benchmark lobby, 27 % of a lane's skill updates are not dormant early in the race and 54 % late, but
  39 % and 69 % of a wave's were. So which updates run is the GPU's own test (`skill_dormant`,
  `skills_update_group`); it may skip any update that would leave the state as it is. Three things differ from the
  CPU's walk:
  - The CPU updates every skill of a horse that has previous-frame details or reserved skills. On a dormant skill
    that update only takes the skill's own details off the list, or activates the skill if it is reserved, so the
    GPU skips it unless the list holds the skill or the horse has reserved skills.
  - A collection that only its sentinel keeps asleep is not tested apart (a second copy of the condition terms
    made the kernel 40 % larger and took a quarter of its waves per SIMD on RADV). Its skill goes into the update,
    which reaches the sentinel's test with nothing read or stored on the way: the dormancy test hands over what it
    read (`SkillRead`). The updates that do more than that are 16 % of a wave's early in the race and 50 % late,
    up to half of them a cooldown counting down, which is one store.
  - Nothing is read of a detail without conditions (the unused second detail of most skills), nor of a
    precondition a detail doesn't have: 6 state words for most skills, where it was 14.
- *The sleep distance.* Each skill also has one word the CPU doesn't keep: the distance below which it is dormant
  (`skill_sleep_distance`; `skills::sleep_distance` packs it from the CPU's state). It folds the dormancy tests
  into one number: -inf while a cooldown runs or a detail is active, +inf once the skill is disabled, otherwise the
  least, over the details, of the next collection's wake as a distance, max(the start of the wake's phase, the
  wake's distance). That is safe because a horse's phase is that of its distance before its last move: below the
  start of phase p its phase is below p. A skill's update changes only its own skill's state, and nothing else does
  but `clear_skills` at the finish; both compute the word again. The words of a horse's skills sit next to each
  other, so the walk reads them 32 at a time and a wave waits for memory once per horse instead of once per skill;
  only the skills not below their sleep distance take the full test. Since the packer computes the same word from
  the CPU's state, every check compares it like any other.
- *The walk* is by priority, from two lists in the program. Every skill in the current data has priority 0, so
  skills_first has nothing to do.
- *Once per program.* The two skill kernels run once per distinct skill program among the lanes of a subgroup (a
  loop on `subgroupBroadcastFirst`). With one lobby in the subgroup that is once, and every read of the program and
  every branch on it is the same in every lane. This is why `GpuSim` groups races by lobby.
- *The live skill.* A horse's last observed skill that is not silent (`skills::live_skill`) has its records (skill,
  details, terms, abilities, tables) and its state in a slot of `LIVE_SLOT_WORDS` words after the rest of the skill
  state, at program offsets tagged with `LIVE_TAG`: `P` reads a tagged offset from the lane's state, and `ps` gives the
  slot's record for that skill (`PH_LIVE_SKILL`, `PH_LIVE_PS`). The rest of the program, and every state offset in
  it, is then the same whichever skill is live, so the races of a skill trial share one program; the observation
  word is in the state too, so that the tier a trial mutes leaves the program as it is. Reads of the live skill's
  records are per lane, and lanes with different live skills diverge in its update, as they must. A skill larger than
  its slot is packed into the program like the others (the general skills of a survey use 181 to 370 words). The
  live paths are compiled only into the kernels of calls with a live skill (specialization constant
  `UMA_LIVE_SLOTS`): a program read that can return a lane's word makes every program read vary by lane to the
  compiler, and skills_second took 40 % longer on races without live skills.
- *Out-of-range accesses* to the skill buffers are not stored at once: they set a flag, and each kernel ends by
  raising `FAULT_SKILLS` if it is set.

**Subgroup size.** Each kernel asks for its subgroup size where the device allows it
(`VK_EXT_subgroup_size_control`, `run::preferred_wave`): 32 lanes, but 64 for the two skill kernels, whose scalar
work is then shared by twice the lanes. `UMA_GPU_WAVE` sets one size for every kernel (0: the driver's choice). The
AMD driver's pipeline statistics say "subgroup 64" whatever was asked, so `gpu_selftest` builds a probe kernel at
each size and prints the `gl_SubgroupSize` it really runs with.

**Submissions.** `Runner::steps` records any number of steps as one submission with a barrier after each dispatch;
`steps_paced` keeps a submission near 250 ms, well under the 2 s after which Windows resets a busy GPU. Once
end_step sets `race_done`, every kernel returns at once for that lane, so each lane stops in the CPU's final state
while the batch runs on to its longest race.

**Building.** `ash` loads `vulkan-1.dll` at run time, so building needs no Vulkan SDK. `build.rs` compiles
`shaders/*.comp` with `glslangValidator` when it finds one (`GLSLANG_VALIDATOR`, `%VULKAN_SDK%\Bin`, or `PATH`);
otherwise it uses `shaders/prebuilt/*.spv` and prints a warning. Regenerate those after editing a shader or a layout:
`UMA_UPDATE_PREBUILT=1 cargo build --release --features gpu`. The kernels compile on one thread each into a pipeline
cache kept between runs (`UMA_GPU_PIPELINE_CACHE`: a path, or `off`; by default in the temp directory): 261 s the
first time on the RX 7900 XT, nothing after. `UMA_GPU=<index|name>` chooses the device (`gpu_selftest -- --list`).

## Running the checks

`scripts/gpu_report.sh` (Git Bash) runs all of the below on this machine and writes `target/gpu_report.txt`;
`scripts/gpu_report.sh bench` runs only the benchmarks. The checks draw new lobbies on every run (the seed is printed;
`UMA_SEED=N` repeats a run), and `UMA_CORPUS="path/to/Saved races"` adds the stage check on saved races.

```sh
cargo run --release --features gpu --bin gpu_selftest                 # arithmetic, RNG, subgroup sizes
cargo run --release --features gpu --bin gpu_selftest -- --no-fma     # also the non-fma paths
cargo run --release --features gpu --bin gpu_mathcheck                # Pow / Log10 at every call site, every stat
cargo run --release --features gpu --bin gpu_stagecheck -- --perturb  # each stage against the CPU
cargo run --release --features gpu --bin gpu_stagecheck -- --stage skills_second --explain  # every value of the first bad sample
cargo run --release --features gpu --bin gpu_stagecheck -- --races 0 --corpus "path/to/Saved races"
cargo run --release --features gpu --bin gpu_stagecheck -- --coverage # which skill paths the races reach (CPU only)
cargo run --release --features gpu --bin gpu_racecheck                # whole races, compared with the CPU every step
cargo run --release --features gpu --bin gpu_racecheck -- --races 20 --seeds 64 --chunk 100  # 64 seeds per lobby
cargo run --release --features gpu --bin gpu_results -- --lobbies 4 --seeds 4096             # the app's entry point
cargo run --release --features gpu --bin gpu_bench -- --seeds 131072 --profile --check 16384
cargo run --release --features gpu --bin gpu_bench -- --race "path/to/a race.json" --seeds 65536
cargo test --release --features gpu --lib gpu::                       # SPIR-V patch, CPU copies of the exact paths
```

| Check | What it compares |
|---|---|
| `gpu_selftest` | The exact arithmetic, the helpers and `System.Random` on the device against Rust, bit for bit. Rows with subnormal inputs or results are counted separately. Exit status 0: every required row passed. |
| `gpu::exact_ref` (a test) | A CPU copy of the division and square-root code, with and without a fused fma, on simulated devices whose `/` and `sqrt` are only as accurate as Vulkan requires (garbage for subnormals): 3.6 M full-range cases. Lavapipe's `/` and `sqrt` are exact and its `fma()` is not fused, so the fused paths and the fallbacks need this or a real GPU. |
| `gpu_stagecheck` | Plays each race on the CPU. At the stage under test it packs the state just before the stage into a GPU lane, runs the stage there, and compares every value of the lane, race state and skill state, with the CPU state just after. A mismatch names the race, the step, the field and both values. `--perturb` also checks one sampled frame in eight on a copy changed to reach a rare path (a horse put on top of another for Field; for UpdateHorses a rush starting, a position-keep check or mode, another pacemaker, a rare skill modifier, a last-spurt recompute, Oonige). |
| `gpu_racecheck` | Steps GPU lanes and CPU copies of the same races in lockstep and compares every value of every lane every `--chunk` steps (default 1). `--seeds N` puts N seeds of each lobby next to each other. |
| `gpu_results` | `GpuSim::results` against `sim::simulate`: every field of every runner of every race, over several lobbies handed over interleaved, with races the GPU must give to the CPU mixed in (a muted skill; a race that cannot be packed). A difference prints the `gpu_racecheck` line that reproduces it. |
| `gpu_bench` | Throughput of one lobby with many seeds on the CPU (every thread, arena allocator) and on the GPU, and the results of `--check N` races, spread over the seeds, against the CPU. `--profile` times each kernel over 200 steps from steps 0, 600, 1200 and 1600 (the work changes along a race), splits skills_second with two probe kernels (the walk with the sleep distances; that and the full dormancy tests; their time is left out of end to end), and prints the first batch 200 steps at a time with the races still running and the last of them against the CPU. |

Races come from `synth::lobby_varied`: random stats, styles, aptitudes and 6 to 30 skills on any race instance whose
course files are present, with teams (none, threes, uneven, some runners without), race types, times of day, grades,
win and fan counts, newspaper marks, several player horses, an alternative Wit on some runners, and in some lobbies
one or two runners with 33 to 44 skills (when the race still fits a lane). `gpu_bench` uses
the plain `synth::lobby`. With `--corpus`, saved races are added, each with its era's data; a stage a race's era
does not have on the GPU is skipped for it.

To port or change a stage: add the fields it reads or writes to `layout_spec.rs` and `gpu::pack`, port the Rust to
`shaders/lib/<stage>.glsl` (rules below) with a `shaders/stage_<name>.comp` kernel, add it to `PORTED` in
`gpu_stagecheck.rs` and to `gpu::shaders`. A kernel that reaches a path it doesn't implement sets `r_gpu_fault`.

## What the checks reach

A stage that passes proves little about code no race reached. Two tools measure that.

**Coverage** (`gpu_stagecheck --coverage`, CPU only) counts, for each feature of a skill detail (trigger kind,
ability type, target type, value and time usage, preconditions, OR-groups), the details that have it and their
activations in a step. Over 400 synthetic races every target type, value usage and time usage in the data activates.
Never activated in a step: the passive kinds (weather, season, ground condition, post number, `IsDirtGrade`, `Time`,
...) and ability type 10 (the start delay), which are settled by `tick::start` on the CPU, before the GPU's first
step. Ability types 6 and 501 to 503 are empty slots: neither side builds an ability for them.

**Planted bugs.** When a stage passes, plant a bug in each new path and check that the stage check reports it. A
miss means the path is unreached or the change is harmless, and each has been looked at:

| Area | Planted | Caught | The misses |
|---|---|---|---|
| UpdateHorses | 130 | all | |
| Skills | 37 | 29 | No skill uses `random_lot_other_activate` or `change_order`, none has rarity 6; `same_skill_horse_count` counts in the zero-DT first frame; `ActivateAnySkill`'s own-detail case cannot occur; `all_corner_random`'s windows are ascending |
| Skill wake and dormancy | 30 | 18 | The threshold of a strict `>` (no `phase` or `distance_rate` term uses it); four that only make a skill wake earlier than needed, which costs time and nothing else; five that take a pending precondition's wake from the condition or the reverse (the 1900 details with a precondition in 100 races never tell them apart); a detail with its own cooldown (none in the data); a dormant skill skipped although the previous-details list holds it (a skill on the list is never dormant) |
| Sleep distances | 16 | 13 | A skipped refresh in `clear_skills` (a detail is only active after its skill fired, which starts the skill's cooldown, so the word is -inf before and after); a `<=` for `<` in the fast test (a distance equal to a threshold); a dormant skill skipped although the previous-details list holds it (as above) |
| Team paths, on varied lobbies | 9 | 5 | Target type 11, value usage 17 and the `activate_count_all_team` condition are not in the data; the alternative Wit is read by UpdateHorses (caught there), not by the skills; a teammate counted in `other_activate_advantage` (too rare in 40 races; the code matches the CPU's by reading) |
| Arrays in scratch planes | 12 | 8 | A candidate list not shifted after a pick (types 19 / 20 never pick two); the order of type 12 and the duplicate test of types 5 / 23 (never matter); sort keys all shifted alike |
| End of the step | 14 | 9 | Five that change nothing on the current courses (straights don't overlap; every event has its corner or slope) |
| Exact division | 2 | 2 | (one by the self-test, one by `gpu::exact_ref` on the simulated devices) |

These lines are never reached, so a bug in them would go unseen:

- `last_spurt.glsl`: the fallback to the last candidate when every candidate fails its Wit check.
- `course_path.glsl`: the extrapolation past the goal on a course without an overrun path (every course in `data/`
  has one), and a key time of exactly 1000.
- `temptation.glsl`: the Null rush mode of Senko and Oikomi (their percentages add up to 100).
- `skills.glsl`: target type 11, value usage 17, `activate_count_all_team`, `random_lot_other_activate`,
  `change_order`, rarity 6, and details with their own cooldown (the `is_activate_other_skill_detail` condition:
  the second pass of `skill_update`). They are ported from the Rust line by line; a data update that starts using
  one should be followed by a stage check on lobbies that have it.

The stage check is also what finds driver bugs. Lavapipe (Mesa 25.2.8) returned the wrong case from a 90-way
dispatch with a `return` per case (the SPIR-V was correct), so run the checks on every driver you use.

## Performance

On the RX 7900 XT, 10 runners, 12 CPU threads, every checked result identical to the CPU's:

| Run | CPU | GPU steps | GPU end to end |
|---|---|---|---|
| 131072 seeds, batches of 65536 (the default there) | 676 races/s | 4740 races/s | 3660 races/s |

(End to end is from the run before; the last one counted the `--profile` probes, now left out.) End to end adds
building the races on the CPU (3.2 s for the first batch, before the GPU has anything to run; later batches are
built while it runs), the upload and reading the result planes.

The races of the benchmark lobby last 1800 to 2050 steps on that machine's data, and the clock's time per step is
the kernels' (5.93 ms against 5.89 at the start): nothing is lost between submissions, and the last steps of a
batch, where some lanes have ended, cost little. GPU time per step of 65536 lanes (µs), over 200 steps from three
points of the race (`gpu_bench --profile`; the clock says 7.75 to 8.14 ms per step from step 1400 to 1800):

| Kernel | step 0 | step 600 | step 1200 |
|---|---|---|---|
| skills_second | 2589 | 2800 | 3276 |
| update_horses | 1840 | 2735 | 2601 |
| pre_update | 644 | 444 | 543 |
| order | 455 | 434 | 442 |
| end_of_frame | 149 | 145 | 146 |
| post_update, field, skills_first, end_step, begin_step | 209 | 191 | 203 |
| all | 5886 | 6748 | 7211 |

In the first 200 steps skills_second is 0.05 ms of walk, 1.04 ms of dormancy tests and 1.50 ms of updates (before
the sleep distances above, which the next report measures).

What the measurements taught, in the order they were found:

1. **The first uploads were CPU work**, not transfer: every lane carried its own copy of the program and course
   (2.4 GB a batch). Sharing them per batch and laying lanes out in blocks took the upload from 20 s to 0.3 s.
2. **Skipping more skills per lane saved almost nothing** (the CPU's wake against a fixed one): a wave runs an
   update when any of its lanes needs it, so 81 % dormant lane updates are only 50 to 69 % dormant wave updates.
3. **Registers.** The skill kernels and UpdateHorses spilled thousands of registers (RADV: 1614 and 9407 spilled
   VGPRs, 91 and 181 KB of scratch per wave). The causes were private arrays (target selection, the introsort),
   which a compiler keeps in registers for the whole kernel, and the exact division, whose every call site inlined a
   complete f64 division. The arrays are now scratch planes (`scr_get` / `scr_set`, per-lane words after the race
   state that are never packed or compared) and the f32 division refines from the device's f64 result. No kernel
   spills now, and the largest have half the instructions. `scripts/radv_stats.sh` prints each kernel's register use
   on RDNA3 from Mesa's compiler, without the card.
4. **Subgroups of 32** made update_horses 17 % and pre_update 15 % faster than the driver's 64; 64 is 10 % faster
   for the skill kernels.
5. **Freeing lanes cost more than building them** on Windows: 2.9 s per batch of 16384 for 50 thousand 50 KB
   allocations. Each lane is now built in the arena and written straight into a mapped staging buffer, 16 lanes at a
   time (`run::BatchWriter`), so nothing is kept or freed.
6. **The kernels wait on memory, so more lanes help**: 2208 races/s of stepping with 16384 lanes, 3494 with 32768,
   3809 with 65536, where the largest kernels have as many waves as their registers allow. Hence the large default
   batches. Every buffer is `restrict`, and the dormancy test issues all its reads before it uses any.
7. **PreUpdate's around table** (6 gaps for every pair of horses) grew with the lanes one for one. The gaps are now
   computed where read, from the scan-view snapshot, which took 1944 planes (7.6 KB a lane) out of the state.

8. **A wave updates what any lane needs.** By the CPU's rule a wave ran 39 to 69 % of its skill updates. Skipping
   the updates that change nothing (see "What a wave updates") took skills_second from 3.53 to 2.65 ms and the
   stepping from 3963 to 4696 races/s.
9. **A probe measures its own races.** The dormancy probe had shown 0.45 ms. Its races never update a skill, so the
   skills activated at the start stayed on the previous-details list, and the old test was skipped for every horse
   that had one. The test costs 1.05 ms.
10. **The planes' spacing is not the problem.** With 65536 lanes every plane is a power of two bytes from the next,
   which could put a wave's words of every plane in the same cache sets. 64 x 1023 lanes run at the same speed
   (4659 against 4696 races/s).
11. **Carrying the dormancy test's reads into the update pays**, a little: an update that reads detail 0's state
   again ran 2661 µs against 2589.
12. **One register can cost a quarter of the waves.** RDNA3 allocates registers 24 at a time for a wave of 64, so
   the skill kernel at 97 registers would run 12 waves a SIMD where it runs 16 at 96 (RADV's compiler). Keeping
   one more value per lane alive through the updates (a second word of the previous-details set) was enough.
   `scripts/radv_stats.sh` shows it before the card does.

The CPU's share caps the speedup: building a race takes about 300 µs (`race::init`, `tick::start`) plus 170 µs of
packing on one thread, against 10 ms for the whole race, so about 20 times all the CPU threads however fast the GPU.

## Porting rules for the race kernels

- One expression in Rust becomes one expression in GLSL, with the same f32 / f64 casts.
- Every `/` becomes `div_rn32` / `div_rn64`, and every `sqrt` becomes `sqrt_rn32` / `sqrt_rn64`. Never use bare `/`, `sqrt`, or `fma()` in sim code.
- Use only the `mathf_*`, `f32_to_i32`, `f64_to_i32` and `floor_to_int` helpers, never GLSL `min`, `max`, `clamp`, `round` or `int()` on values that may be out of range.
- Write constants that aren't exactly representable as bits (`uintBitsToFloat(0x3F19999Au)` for `0.6f32`). GLSL literal parsing may round differently.
- `Mathf.Pow(x, 2)` becomes `mathf_pow2` (exact). The other `Mathf.Pow` / `Log10` calls take stat values. Precompute them on the CPU per runner where the stats are fixed; otherwise port an f64 routine and test it exhaustively over the stat range.
- Don't reorder anything: no parallel reductions, the same draw order, the same loop order.
- Keep each submission well under 2 s. Windows resets a GPU that stays busy longer (TDR).
- Keep private arrays out of large kernels: put them in scratch planes (`scr_get` / `scr_set`; `sort.glsl` with
  `SORT_SCRATCH`).
- Call a large function from one place. The driver inlines every call, so each call site is a full copy. Giving
  `value_lh` and `push_modifier` one call site each cut lavapipe's compile from 100 s to 7 s per skill kernel and
  its memory from 3 GB to 0.6 GB. The growth only shows after inlining: to estimate it, multiply each function's
  size in `spirv-dis` output by its copies (the product of the `OpFunctionCall` counts along every path from `main`).
- GLSL has no recursion: write recursive Rust (like the introsort) with an explicit stack, in the same order.
- Give a long dispatch one exit: a result variable, `break`, and one `return` at the end (the lavapipe bug above).
- A probe kernel that cuts work short must leave the state as the full kernel would; one that skipped the skill
  updates left every collection awake and measured nothing useful.

## Decisions

- Vulkan GLSL compute, through `ash`, with the SPIR-V patched at load time.
- Items are not simulated: they only change the gates, the field and the mood, which the race data already holds.
- The pre-July-2026 pacemaker rules are not ported; such races run on the CPU.
- Muted mechanics are not ported; such races run on the CPU. Observed and muted skills are (see "Analysis
  outputs").

## Next

1. skills_second's updates (1.5 ms at the start, more later in the race): mostly a few lanes of a wave activating
   or ending a skill, or counting down a cooldown.
2. update_horses (1.8 to 2.7 ms, and the later race is the dearest: 8 ms a step from step 1400).
3. The CPU's idle time: while the GPU runs a batch (14 s) the CPU builds the next one in about 3 s. The rest of
   that time its threads could run races of their own, about a tenth more races per second end to end.
