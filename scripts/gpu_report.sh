#!/usr/bin/env bash
# Runs the GPU checks and benchmarks on this machine and writes all of their output to target/gpu_report.txt, so it
# can be read back without copying it from the terminal. From the repository (Git Bash):
#   scripts/gpu_report.sh          # everything (about 10 minutes on an RX 7900 XT)
#   scripts/gpu_report.sh bench    # only the benchmarks
set -u
cd "$(dirname "$0")/.."
mkdir -p target
out=target/gpu_report.txt
run() {
    echo
    echo "\$ $*"
    "$@" 2>&1
    echo "(exit status $?)"
}
gpu() { run cargo run --release --features gpu --bin "$@"; }
{
    echo "GPU report, $(date)"
    run cargo build --release --features gpu --bins
    if [ "${1:-}" != bench ]; then
        gpu gpu_selftest
        gpu gpu_stagecheck -- --races 20 --perturb
        gpu gpu_racecheck -- --races 50
        run cargo test --release
        gpu gpu_results -- --lobbies 4 --seeds 4096
    fi
    # Batches as large as fit (run::batch_lanes), then 16384 lanes as in earlier reports (the first races compared
    # with the CPU).
    gpu gpu_bench -- --seeds 131072 --profile --check 16384
    gpu gpu_bench -- --seeds 65536 --batch 16384 --profile --check 8192
    echo
    echo "Done, $(date)"
} 2>&1 | tee "$out"
