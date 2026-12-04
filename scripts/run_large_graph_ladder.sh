#!/usr/bin/env bash
# Run from the repository root in the locked weekly-large-graphs environment.
set -euo pipefail
out=${2:?usage: run_large_graph_ladder.sh full|hosted OUTPUT_DIR}
case "$1" in
    full) marker=rare; floor=15 ;;
    hosted) marker='rare and not big_memory'; floor=10 ;;
    *) echo "expected full or hosted" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1 TORCHLENS_RUN_LARGE_GRAPHS=1
export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:-} -n 0 -p no:randomly"
mkdir -p "$out"
printf 'large-graphs.junit.xml %s 0 --min-passed %s\n' "$floor" "$floor" > "$out/legs.floor"
python scripts/run_pytest_per_file_sharded.py tests/test_large_graphs.py \
    --marker "$marker" --max-batch-size 1 --junit-dir "$out/per-test" \
    --combined-junit "$out/large-graphs.junit.xml"
python scripts/check_ci_executed_tests.py --legs "$out"
