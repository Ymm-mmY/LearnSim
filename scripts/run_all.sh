#!/usr/bin/env bash
# All experiments of the paper, in order. Units that are already done are skipped, so running the script again continues
# an interrupted run and retries failed units.
#
#   bash scripts/run_all.sh          the full test run
#   bash scripts/run_all.sh smoke    three development anchors per experiment, to try the pipeline out
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = smoke ]; then
  export LEARNSIM_RUNS="${LEARNSIM_RUNS:-smoke}"
  S=(--split dev --limit 3); RQ1=("${S[@]}"); TUTOR=("${S[@]}")
else
  S=(--split test); RQ1=(--split test --limit 30); TUTOR=(--split test --limit 60)
fi
x() { echo "== $*"; python -m "experiments.$@"; }

# RQ1: are cards executed faithfully?  RQ2: do the predicted effects appear?  RQ3: does the student learn less like an LLM?
x rq1 run judge analyze "${RQ1[@]}"
x rq2 run judge analyze "${S[@]}"
x rq3 run-a judge-a "${S[@]}"
x rq3 run-b --protocols single,probe "${S[@]}"
x rq3 run-b --protocols tutor "${TUTOR[@]}"
x rq3 judge-b analyze "${S[@]}"

# Later additions and analyses of the appendix
x ablations run judge analyze "${S[@]}"
x controls run analyze "${S[@]}"
x long_sequences run judge analyze "${S[@]}"
x further forced not-covered tutor operators "${S[@]}"
x reliability judges "${S[@]}"
x prespecified test "${S[@]}"
if [ "${1:-}" != smoke ]; then x other_feedback check run analyze; fi

x tables all "${S[@]:0:2}"
x figures figure2 figure3 "${S[@]:0:2}"      # Figure 3 also needs the second student model
