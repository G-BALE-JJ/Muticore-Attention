set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
work="$root/experiment/results/prefill_default_20261204/work"
mkdir -p "$work"
shape=$1
variant=$2
opts=()
if test "$variant" = fixed; then opts+=(--ltcm fixed); fi
HYBRID_BUILD_DIRECTORY="$work/build" \
HYBRID_REPLAY_IMAGE="$root/experiment/results/ltcm_exchange_window_20261129/s$shape-reused/program.bin" \
LD_LIBRARY_PATH="/local/packages/dramsim3${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
GOLEM_LTCM_SAMPLE_OCCUPANCY=1 PYTHONPATH="$root/experiment" \
python3 -c 'from pathlib import Path; import run; run.network_libraries = lambda: [Path("build/hybrid-elements/src/sst/elements").resolve() / name / ".libs" for name in ("merlin", "memHierarchy")]; from prefill_optimized import main; main()' \
--prompt "$shape" --decode 0 --compact-artifacts \
--source "$root/experiment/results/ltcm_prefill_only_20261127/s$shape-source" \
--out "$work/$shape-$variant" "${opts[@]}"
