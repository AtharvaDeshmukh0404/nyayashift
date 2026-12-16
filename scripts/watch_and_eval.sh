#!/usr/bin/env bash
# Wait for an Adaption training run to finish, then download it and run the full test suite.
# Usage: bash scripts/watch_and_eval.sh <run_id> <name>     e.g. bash scripts/watch_and_eval.sh 3b8b... run7
# Polls every 5 minutes, gives up after 8 hours. Never cancels the run.
set -u
RUN=$1; NAME=$2
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
M=Qwen/Qwen3.5-2B
for i in $(seq 1 96); do
  ST=$(python scripts/adaption_train.py status "$RUN" 2>&1 | grep '"status"' | head -1 | sed 's/.*: "\(.*\)".*/\1/')
  echo "$(date -u +%H:%M) status=$ST"
  [ "$ST" = "succeeded" ] && break
  if [ "$ST" = "failed" ] || [ "$ST" = "cancelled" ]; then echo "RUN ENDED: $ST"; python scripts/adaption_train.py status "$RUN"; exit 1; fi
  sleep 300
done
[ "$ST" = "succeeded" ] || { echo "GAVE UP: still $ST after 8 hours"; exit 2; }

python scripts/adaption_train.py status "$RUN" | grep -E 'best_win_rate|completed_at'
python scripts/adaption_train.py download "$RUN" "models/$NAME" 2>&1 | tail -1
A="--model $M --adapter models/$NAME --batch 16"; L="results/${NAME}_eval.log"; : > "$L"
python -u scripts/run_hf.py $A --questions data/robust_v3.jsonl --out "results/v3_$NAME.jsonl" >> "$L" 2>&1
python -u scripts/run_hf.py $A --out "results/qwen_$NAME.jsonl" >> "$L" 2>&1
for t in test_bnss test_bsa robust_laws; do
  python -u scripts/run_hf.py $A --questions "data/$t.jsonl" --out "results/${t}_$NAME.jsonl" >> "$L" 2>&1
done
python -u scripts/run_hf.py $A --max-new-tokens 200 --questions data/robust_messy_v2.jsonl --out "results/messy2_$NAME.jsonl" >> "$L" 2>&1
python -u scripts/run_hf.py $A --no-system --max-new-tokens 150 --questions data/general_qs.jsonl --out "results/general_$NAME.jsonl" >> "$L" 2>&1
python -u scripts/run_hf.py $A --no-system --max-new-tokens 512 --questions data/general_eval.jsonl --out "results/geval_$NAME.jsonl" >> "$L" 2>&1
grep -E "Traceback" "$L" | head -3

echo "=== V3 (fresh, all laws)"; python scripts/evaluate_law.py data/robust_v3.jsonl "results/v3_run6.jsonl" "results/v3_$NAME.jsonl" | grep -E "==|overall"
echo "=== BNS MAIN"; python scripts/evaluate.py "results/qwen_$NAME.jsonl" | tail -5
for t in test_bnss test_bsa robust_laws; do echo "=== $t"; python scripts/evaluate_law.py "data/$t.jsonl" "results/${t}_$NAME.jsonl" | grep -E "overall"; done
echo "=== MESSY V2 (seen)"; python scripts/score_robustness.py messy2 "results/messy2_$NAME.jsonl" | tail -1
echo "=== GENERAL20"; python scripts/score_robustness.py general "results/general_$NAME.jsonl" | grep -E "BAD|correct"
echo "=== GENERAL150"; python scripts/judge_general.py results/geval_base.jsonl results/geval_run6.jsonl "results/geval_$NAME.jsonl"
echo "DONE"
