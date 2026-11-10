#!/bin/bash
# Register use of the step kernels on RDNA3 (Navi 31) without the card: Mesa's RADV compiles for a null device
# (RADV_FORCE_FAMILY) and prints each shader's statistics. Linux, with Mesa's Vulkan drivers installed. The null
# device cannot run anything, so the fma probe is skipped (UMA_GPU_NO_PROBE) and the kernels are only built, each in
# its own process (a skill kernel takes about 2.6 GB). The proprietary driver allocates differently; these numbers
# show where the pressure is, not its exact size.
#   scripts/radv_stats.sh [kernel ...]
set -e
cd "$(dirname "$0")/.."
cargo build --release --features gpu --example gpu_compile
kernels="${*:-begin_step pre_update skills_first skills_second update_horses field post_update order end_of_frame end_step}"
printf '%-14s %6s %8s %8s %8s %6s %8s\n' kernel VGPRs spillV spillS scratch waves instr
for k in $kernels; do
    VK_ICD_FILENAMES=${RADV_ICD:-/usr/share/vulkan/icd.d/radeon_icd.json} RADV_FORCE_FAMILY=navi31 \
    RADV_DEBUG=shaderstats MESA_SHADER_CACHE_DISABLE=true UMA_GPU_PIPELINE_CACHE=off UMA_GPU_NO_PROBE=1 \
        target/release/examples/gpu_compile "$k" 2>&1 | awk -v k="$k" '
        /^VGPRs:/ { v = $2 } /^Spilled VGPRs:/ { sv = $3 } /^Spilled SGPRs:/ { ss = $3 }
        /^Scratch size:/ { sc = $3 } /^Subgroups per SIMD:/ { w = $4 } /^Instructions:/ { n = $2 }
        END { printf "%-14s %6s %8s %8s %8s %6s %8s\n", k, v, sv, ss, sc, w, n }'
done
