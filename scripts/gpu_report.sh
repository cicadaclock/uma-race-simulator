#!/usr/bin/env bash
# Runs the GPU checks and benchmarks on this machine and writes all of their output to target/gpu_report.txt, so it
# can be read back without copying it from the terminal. From the repository (Git Bash):
#   scripts/gpu_report.sh          # everything (about 10 minutes on an RX 7900 XT)
#   scripts/gpu_report.sh bench    # only the benchmarks
# The checks draw new lobbies on every run (the seed is the date and hour, printed in the report; UMA_SEED=N repeats
# a run). UMA_CORPUS="path/to/Saved races" also checks every stage on those races.
set -u
cd "$(dirname "$0")/.."
mkdir -p target
out=target/gpu_report.txt
seed=${UMA_SEED:-$(date +%y%m%d%H)}
run() {
    echo
    echo "\$ $*"
    "$@" 2>&1
    echo "(exit status $?)"
}
gpu() { run cargo run --release --features gpu --bin "$@"; }
{
    echo "GPU report, $(date), seed $seed"
    run cargo build --release --features gpu --bins
    if [ "${1:-}" != bench ]; then
        gpu gpu_selftest
        gpu gpu_stagecheck -- --races 20 --perturb --seed "$seed"
        if [ -n "${UMA_CORPUS:-}" ]; then
            gpu gpu_stagecheck -- --races 0 --corpus "$UMA_CORPUS"
        fi
        gpu gpu_racecheck -- --races 50 --seed "$seed"
        run cargo test --release
        # The app's entry point: a few lobbies with many seeds each, then many lobbies with a few (every result of
        # every race against the CPU's).
        gpu gpu_results -- --lobbies 4 --seeds 4096 --seed "$seed"
        gpu gpu_results -- --lobbies 1024 --seeds 8 --seed "$seed"
    fi
    # Batches as large as fit (run::batch_lanes: 65536 lanes on an RX 7900 XT), the first races compared with the
    # CPU.
    gpu gpu_bench -- --seeds 131072 --profile --check 16384
    echo
    echo "Done, $(date)"
} 2>&1 | tee "$out"
