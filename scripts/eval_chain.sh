#!/bin/zsh
# Phase 7 background chain (Dec 8, 2026): the NVIDIA key is throttled, so everything runs at 10 calls/min, one job at a time.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export RATE_PER_MINUTE=10
RUN2_QIDS="Q01,Q03,Q05,Q08,Q11,Q13,Q17,Q19,Q21,Q22,Q25,Q28,Q31,Q33,Q36,Q40,Q43,Q44,Q46,Q49"   # 20: every type
L=data/eval/runs/run_guarded.log
python -W ignore scripts/eval_run.py --runs guarded:run1 >> $L 2>&1
python -W ignore scripts/eval_run.py --runs guarded:run2 --only $RUN2_QIDS >> $L 2>&1
echo "== retry input-rail failures" >> $L
python -W ignore scripts/eval_run.py --runs guarded:run1 --retry-rail-failures >> $L 2>&1
python -W ignore scripts/eval_run.py --runs guarded:run2 --only $RUN2_QIDS --retry-rail-failures >> $L 2>&1
python -W ignore scripts/eval_retrieval.py > data/eval/retrieval.log 2>&1
echo "== CHAIN DONE" >> $L
