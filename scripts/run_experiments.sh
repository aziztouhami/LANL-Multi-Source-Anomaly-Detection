#!/usr/bin/env bash
# Train, score and evaluate a set of experiments (Kaggle or Apple GPU). Each run = one --method-name with --set overrides.
#
#   bash scripts/run_experiments.sh                 # group "main": the full multi-source model only
#   bash scripts/run_experiments.sh fusion single   # several groups
#   EPOCHS=5 bash scripts/run_experiments.sh loo    # fewer epochs for the ablations
#
# Groups: main | ref (the full model again as "full_short": run it with the same EPOCHS as the ablations) | fusion (mean, attention) | single (one encoder each) | loo (leave one source out) | pair (the scorer also reads the pair's past connections; not in "all") | all
# A run whose scores already exist (data/scores/<name>/meta.json) is skipped, so the script can be re-run after a
# Kaggle session stops. Training resumes from last.pt when a run has one but no best score yet.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
OUT_DATA=${LANL_OUTPUT_ROOT:-data}
# case functions instead of associative arrays, so that macOS bash 3.2 works too
overrides() {
  case "$1" in
    multi_source|full_short) echo "" ;;
    fusion_mean)      echo "model.fusion.strategy=mean" ;;
    fusion_attention) echo "model.fusion.strategy=attention" ;;
    only_auth)        echo "model.sources=[auth]" ;;
    only_proc)        echo "model.sources=[proc]" ;;
    only_flows)       echo "model.sources=[flows]" ;;
    only_dns)         echo "model.sources=[dns]" ;;
    no_auth)          echo "model.sources=[proc,flows,dns]" ;;
    no_proc)          echo "model.sources=[auth,flows,dns]" ;;
    no_flows)         echo "model.sources=[auth,proc,dns]" ;;
    no_dns)           echo "model.sources=[auth,proc,flows]" ;;
    pair_history)     echo "model.edge_scorer.pair_dim=3" ;;
  esac
}

selected=()
[[ $# -gt 0 ]] || set -- main
for g in "$@"; do
  case "$g" in
    main)   selected+=(multi_source) ;;
    ref)    selected+=(full_short) ;;
    fusion) selected+=(fusion_mean fusion_attention) ;;
    single) selected+=(only_auth only_proc only_flows only_dns) ;;
    loo)    selected+=(no_auth no_proc no_flows no_dns) ;;
    pair)   selected+=(pair_history) ;;
    all)    selected+=(multi_source fusion_mean fusion_attention only_auth only_proc only_flows only_dns
                       no_auth no_proc no_flows no_dns) ;;
    *)      echo "unknown group: $g (main ref fusion single loo pair all)"; exit 2 ;;
  esac
done

for name in "${selected[@]}"; do
  if [[ -f "$OUT_DATA/scores/$name/meta.json" ]]; then
    echo "=== $name: scores exist, skipping"; continue
  fi
  if [[ -f "checkpoints/$name/.trained" ]]; then
    echo "=== $name: already trained"
  else
    override=$(overrides "$name")
    train_args=(--method-name "$name")
    [[ -z "$override" ]] || train_args+=(--set "$override")
    [[ -z "${EPOCHS:-}" ]] || train_args+=(--epochs "$EPOCHS")
    [[ ! -f "checkpoints/$name/last.pt" ]] || train_args+=(--resume)
    echo "=== $name: train ${override:-(defaults)}"
    "$PY" src/train/train.py "${train_args[@]}"
    touch "checkpoints/$name/.trained"
  fi
  echo "=== $name: score"
  "$PY" src/train/score.py --method-name "$name"
done

echo "=== evaluate (every method with scores) and compare"
"$PY" src/eval/evaluate.py
"$PY" src/eval/compare.py
"$PY" src/eval/compare.py --variant excl_C17693
