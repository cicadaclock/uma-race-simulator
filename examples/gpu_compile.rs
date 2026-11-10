// Builds the step kernels, each one alone, or one SPIR-V file, and nothing else: for a driver's shader statistics
// (scripts/radv_stats.sh). `cargo run --release --features gpu --example gpu_compile -- [kernel | file.spv]`
fn main() {
    let mut gpu = uma_race_sim::gpu::Gpu::new().unwrap();
    gpu.capture_stats = true;
    eprintln!("device {}", gpu.info.name);
    let only = std::env::args().nth(1);
    if let Some(path) = only.as_deref().filter(|p| p.ends_with(".spv")) {
        let bytes = std::fs::read(path).unwrap();
        eprintln!("=== KERNEL {path}");
        let k = gpu.kernel(&bytes, 5, 8);
        eprintln!("=== built: {}", k.is_ok());
        std::process::exit(0);
    }
    if only.as_deref() == Some("runner") {
        // The step kernels as gpu::run builds them (each kernel's own subgroup size).
        let runner = uma_race_sim::gpu::run::Runner::new(&gpu).unwrap();
        for (name, s) in runner.kernel_stats() {
            eprintln!("=== {name}: subgroup {:?}", s.and_then(|s| s.subgroup_size));
        }
        std::process::exit(0);
    }
    for (name, spirv) in uma_race_sim::gpu::run::STEP_KERNELS {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        eprintln!("=== KERNEL {name}");
        let k = gpu.kernel(spirv, 5, 8);
        eprintln!("=== built {name}: {}", k.is_ok());
        if let Some(s) = k.ok().and_then(|k| k.stats()) {
            eprintln!("=== stats {name}: subgroup {:?}, {:?}", s.subgroup_size, s.values);
        }
    }
    // Skip the device teardown: the null device has nothing to wait for.
    std::process::exit(0);
}
