#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
    printf 'Usage: bash stage2/run_euler.sh STAGE2_RESOURCES EULER_PYTHON POLICY_PYTHON BACKBONE_SNAPSHOT\n' >&2
    exit 2
fi
resources=$(realpath "$1")
euler_python=$(realpath -s "$2")
policy_python=$(realpath -s "$3")
backbone=$(realpath "$4")
output="$resources/stage-d"
export MUJOCO_GL=${MUJOCO_GL:-egl} PYTHONNOUSERSITE=1
cd "$(dirname "$0")/.."

"$euler_python" -m stage2.euler_probe "$resources/all" \
    --task open_the_middle_drawer_of_the_cabinet --task put_the_bowl_on_the_plate \
    --backend euler --output "$output/euler-probe.json"

# Preserve the diagnostic traces even when a change of solver changes a demo's result.
"$euler_python" -m stage2.replay candidate "$resources/goal" \
    --physics-backend euler --output "$output/euler-replay" || {
    replay_status=$?
    if [[ "$replay_status" != 3 ]]; then
        exit "$replay_status"
    fi
}
"$euler_python" -m stage2.replay compare "$resources/replay-candidate" "$output/euler-replay" \
    --output "$output/euler-replay-vs-cpu.json"

task_list=$("$euler_python" - "$resources/standard-seed0-reference/report.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    tasks = json.load(stream)["tasks"]
if len(set(tasks)) != 40 or len(tasks) != 40:
    raise ValueError("Expected the existing four-suite, 40-task evaluation")
print("\n".join(tasks))
PY
)
tasks=()
while IFS= read -r task; do
    tasks+=(--task "$task")
done <<< "$task_list"

for seed in 0 1; do
    if [[ "$seed" == 0 ]]; then
        bundle="$resources/all"
    else
        bundle="$resources/standard-seed1"
    fi
    closed="$output/euler-seed$seed"
    "$euler_python" -m stage2.evaluate candidate "$bundle" \
        --physics-backend euler --output "$closed" --policy-python "$policy_python" \
        --checkpoint "$resources/smolvla" --backbone "$backbone" --trials 1 \
        --policy-seed "$seed" --initial-offset "$seed" --resume "${tasks[@]}"
    "$euler_python" -m stage2.paired_report "$resources/standard-seed$seed-candidate" \
        "$closed" "$output/euler-vs-cpu-seed$seed.json"
done
