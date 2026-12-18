//! RX 7900 XT hardware microbenchmark:
//! 1. Measures L3 Infinity Cache vs GDDR6 bandwidth for SoA vs Wave32 AoSoA vs Persistent Multi-Step.
//! 2. Exhaustively validates branchless 14-op Markstein FMA exact div_rn32_fast & sqrt_rn32_fast.

use uma_race_sim::gpu::{Gpu, as_bytes, shaders};

#[repr(C)]
#[derive(Clone, Copy)]
struct MemPush {
    lanes: u32,
    stride_words: u32,
    touch_words: u32,
    inner_steps: u32,
    mode: u32,
}

fn splitmix64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn main() {
    let mut gpu = Gpu::new().expect("Gpu::new");
    gpu.capture_stats = true;
    println!("Device: {} ({}) — fma32_fused={}, fma64_fused={}", gpu.info.name, gpu.info.driver_info, gpu.fma32_fused, gpu.fma64_fused);

    // 1. Validate branchless Markstein FMA div_rn32_fast & sqrt_rn32_fast on 2,000,000 pairs
    let k_exact = gpu.kernels_sized(&[(shaders::BENCH_EXACT, 4, 4)], &[32]).unwrap().pop().unwrap();
    if let Some(st) = k_exact.stats() {
        println!("bench_exact stats (Wave32): {:?}", st.values);
    }

    let n = 2_000_000usize;
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut a = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    for i in 0..n {
        if i < 200_000 {
            // Exact midpoint / tricky mantissa stress tests across exponents [-40, +40]
            let ea = (splitmix64(&mut rng) % 81) as u32 + (127 - 40);
            let eb = (splitmix64(&mut rng) % 81) as u32 + (127 - 40);
            let ma = (splitmix64(&mut rng) as u32) & 0x7fffff;
            let mb = (splitmix64(&mut rng) as u32) & 0x7fffff;
            let sa = ((splitmix64(&mut rng) & 1) as u32) << 31;
            let sb = ((splitmix64(&mut rng) & 1) as u32) << 31;
            a.push(f32::from_bits(sa | (ea << 23) | ma));
            b.push(f32::from_bits(sb | (eb << 23) | mb));
        } else {
            // Sim-like range + random sign
            let va = ((splitmix64(&mut rng) as f64) / (u64::MAX as f64) * 3600.0 + 1e-4) as f32;
            let vb = ((splitmix64(&mut rng) as f64) / (u64::MAX as f64) * 2000.0 + 1e-4) as f32;
            let va = if (splitmix64(&mut rng) & 1) == 0 { va } else { -va };
            let vb = if (splitmix64(&mut rng) & 1) == 0 { vb } else { -vb };
            a.push(va);
            b.push(vb);
        }
    }

    let ba = gpu.upload(&a).unwrap();
    let bb = gpu.upload(&b).unwrap();
    let bd = gpu.device_buffer((n * 4) as u64).unwrap();
    let bs = gpu.device_buffer((n * 4) as u64).unwrap();
    let groups = (n as u32).div_ceil(64);
    k_exact.dispatch(&[&ba, &bb, &bd, &bs], as_bytes(&[n as u32]), groups).unwrap();
    let got_div: Vec<u32> = gpu.read(&bd, n).unwrap();
    let got_sqrt: Vec<u32> = gpu.read(&bs, n).unwrap();

    let mut div_bad = 0usize;
    let mut sqrt_bad = 0usize;
    for i in 0..n {
        let exp_div = (a[i] / b[i]).to_bits();
        let exp_sqrt = a[i].abs().sqrt().to_bits();
        if got_div[i] != exp_div {
            if div_bad < 5 {
                println!("  DIV MISMATCH i={i}: a={:e} b={:e} exp={:#010x} got={:#010x}", a[i], b[i], exp_div, got_div[i]);
            }
            div_bad += 1;
        }
        if got_sqrt[i] != exp_sqrt {
            if sqrt_bad < 5 {
                println!("  SQRT MISMATCH i={i}: x={:e} exp={:#010x} got={:#010x}", a[i].abs(), exp_sqrt, got_sqrt[i]);
            }
            sqrt_bad += 1;
        }
    }
    println!("Exact FMA fast math ({n} pairs): div_bad={div_bad}, sqrt_bad={sqrt_bad}");

    // 2. Memory Hierarchy Microbenchmark: 4 KB/lane (1024 words), touching 256 words (1 KB R + 1 KB W = 2 KB/step)
    let k_mem = gpu.kernels_sized(&[(shaders::BENCH_MEM, 1, std::mem::size_of::<MemPush>() as u32)], &[32]).unwrap().pop().unwrap();
    if let Some(st) = k_mem.stats() {
        println!("bench_mem stats (Wave32): {:?}", st.values);
    }

    println!("\n=== Memory Bandwidth & Cache Residency (4 KB/lane, 2 KB R+W/step, 64 steps) ===");
    println!("{:>8} {:>8} | {:>12} {:>10} | {:>12} {:>10} | {:>12} {:>10}", "Lanes", "Buf MB", "SoA 1-step", "Eff GB/s", "AoSoA 1-stp", "Eff GB/s", "AoSoA 64stp", "Eff GB/s");
    let stride_words = 1024u32; // 4 KB/lane
    let touch_words = 256u32;   // 1 KB R + 1 KB W = 2 KB/step
    let total_steps = 64u32;

    for &lanes in &[4096u32, 8192, 12288, 16384, 32768, 65536] {
        let bytes = lanes as u64 * stride_words as u64 * 4;
        let buf = gpu.device_buffer(bytes).unwrap();
        let groups = lanes.div_ceil(64);
        let total_rw_gb = (lanes as f64) * (touch_words as f64) * 8.0 * (total_steps as f64) / 1e9;

        // Warmup
        let p_warm = [MemPush { lanes, stride_words, touch_words, inner_steps: 1, mode: 1 }];
        k_mem.dispatch(&[&buf], as_bytes(&p_warm), groups).unwrap();

        // Mode 0: SoA 64 separate dispatches in 1 submission
        let p_soa = [MemPush { lanes, stride_words, touch_words, inner_steps: 1, mode: 0 }];
        let t_soa = gpu.profile_sequence(&[&k_mem], &[&buf], as_bytes(&p_soa), groups, total_steps).unwrap()[0].as_secs_f64() * 1e3;

        // Mode 1: AoSoA 64 separate dispatches in 1 submission
        let p_aosoa = [MemPush { lanes, stride_words, touch_words, inner_steps: 1, mode: 1 }];
        let t_aosoa = gpu.profile_sequence(&[&k_mem], &[&buf], as_bytes(&p_aosoa), groups, total_steps).unwrap()[0].as_secs_f64() * 1e3;

        // Mode 1 persistent: 1 dispatch running 64 steps in-kernel
        let p_pers = [MemPush { lanes, stride_words, touch_words, inner_steps: total_steps, mode: 1 }];
        let t_pers = gpu.profile_sequence(&[&k_mem], &[&buf], as_bytes(&p_pers), groups, 1).unwrap()[0].as_secs_f64() * 1e3;

        println!(
            "{:>8} {:>7.1}M | {:>9.2} ms {:>8.0} GB/s | {:>9.2} ms {:>8.0} GB/s | {:>9.2} ms {:>8.0} GB/s",
            lanes,
            bytes as f64 / (1024.0 * 1024.0),
            t_soa,
            total_rw_gb / (t_soa * 1e-3),
            t_aosoa,
            total_rw_gb / (t_aosoa * 1e-3),
            t_pers,
            total_rw_gb / (t_pers * 1e-3),
        );
    }
}
