#!/bin/sh
set -u

PYTHON=${PYTHON:-/private/tmp/sketchgen-venv/bin/python}
RUNS=${RUNS:-results/research_question_experiments/remaining_ablation_complete}
OUTPUT=${OUTPUT:-results/research_question_experiments/metrics_remaining_ablation/shards}
COUNT=${COUNT:-100}
START=${1:-${START:-0}}
END=${2:-${END:-$COUNT}}

mkdir -p "$OUTPUT"
i=$START
while [ "$i" -lt "$END" ] && [ "$i" -lt "$COUNT" ]; do
  shard=$(printf '%03d' "$i")
  destination="$OUTPUT/shard_$shard"
  if [ ! -s "$destination/per_image_metrics.csv" ]; then
    "$PYTHON" scripts/evaluate_comparison_metrics.py \
      --runs-dir "$RUNS" \
      --output-dir "$destination" \
      --device cpu \
      --shard-count "$COUNT" \
      --shard-index "$i" \
      --dataset-manifest data/fscoco_heldout_n100_seed2026/prompt_map.json \
      --dataset-manifest data/fgs_bench/ChairV2_n30_seed2026/prompt_map.json \
      --prompt-map data/fscoco_heldout_n100_seed2026/prompt_map.json \
      --prompt-map data/fgs_bench/ChairV2_n30_seed2026/prompt_map.json \
      --bootstrap-samples 10 \
      --skip-grid || true
  fi
  expected=$(( (1704 + COUNT - 1 - i) / COUNT ))
  actual=$(awk 'END { print NR - 1 }' "$destination/per_image_metrics.csv" 2>/dev/null || echo 0)
  if [ "$actual" -ne "$expected" ]; then
    echo "shard $((i + 1)) incomplete: expected $expected rows, found $actual" >&2
    exit 1
  fi
  echo "shard $((i + 1))/$COUNT complete"
  sleep 5
  i=$((i + 1))
done
