# Reproducing the paper

`bash scripts/run_all.sh` runs everything below in order. All commands accept `--split dev|test` (default `test`),
`--limit N` (a fixed random sample of N anchors) and `--workers N` (parallel students, default 16). Results go to
`runs/main/`; set `LEARNSIM_RUNS` to use another directory.

## Commands

| Paper | Command |
|:--|:--|
| Table 1, RQ1: card fidelity | `python -m experiments.rq1 run judge analyze --limit 30` |
| Table 2, Figure 2, RQ2: effects | `python -m experiments.rq2 run judge analyze` |
| Table 3a, RQ3: misconception faithfulness | `python -m experiments.rq3 run-a judge-a analyze` |
| Table 3b, RQ3: competence leakage | `python -m experiments.rq3 run-b --protocols single,probe`<br>`python -m experiments.rq3 run-b --protocols tutor --limit 60`<br>`python -m experiments.rq3 judge-b analyze` |
| later cells of Tables 2 and 3 and Figure 2 | `python -m experiments.ablations run judge analyze` |
| Figure 3b and 3c: long sequences | `python -m experiments.long_sequences run judge analyze` |
| Table 6: pre-specified effects | `python -m experiments.prespecified test`; second LLM and second run: see below |
| Appendix B: judges | `python -m experiments.reliability judges`; blind annotation: see [annotation.md](annotation.md) |
| Appendix C: options and external memory | `python -m experiments.controls run analyze` |
| Appendix C: feedback by another model | `python -m experiments.other_feedback check run analyze` |
| Appendix C: forced choice | `python -m experiments.further forced` |
| further analyses: tutor dialogues, answers beyond the remembered method, operators | `python -m experiments.further not-covered tutor operators` |
| further analyses: forgetting in real students | `python scripts/assistments_forgetting.py <csv>` |

Then build the tables and figures from the saved summaries:

```bash
python -m experiments.tables all
python -m experiments.figures figure2 figure3
```

Tables 4 and 5 describe the cards and the types of feedback and contain no results.

## Second student LLM and second run

```bash
export LEARNSIM_STUDENT_MODEL=glm-5.2 LEARNSIM_RUNS=glm-5.2
python -m experiments.rq1 run judge analyze --limit 30
python -m experiments.rq2 run judge analyze
python -m experiments.rq3 run-a judge-a run-b --protocols single,probe
python -m experiments.rq3 run-b --protocols tutor --limit 60
python -m experiments.rq3 judge-b analyze
python -m experiments.prespecified test
```

`experiments.tables` and `experiments.figures` compare the main run with the run named in `LEARNSIM_REPLICATION`
(default `glm-5.2`). Unset both variables before you build them. The second run repeats RQ2 with new samples:

```bash
LEARNSIM_SEED="|seed2" LEARNSIM_RUNS=seed2 python -m experiments.rq2 run analyze
LEARNSIM_SEED="|seed2" LEARNSIM_RUNS=seed2 python -m experiments.prespecified test
```

## Models and settings

| Role | Model | Settings |
|:--|:--|:--|
| students, cards, baselines | `deepseek-v4.1-flash` (replication: `glm-5.2`) | thinking disabled |
| feedback, tutor, judge | `glm-5.3` | low reasoning effort |

The temperature is 0.3 for memory operators and retrieval, 0.7 for answers, dialogue and generated texts, and 0 for
matching answers to options, checks and judgements. Models behind an API change over time, and answers are sampled, so
numbers will differ slightly from the paper.

## Cost

The main test run takes about 88,000 calls to the student model (95M prompt and 11M completion tokens) and 6,400 calls to
the judge model (3.6M and 6.8M). The replication costs about the same. `runs/token_log.jsonl` records the usage of every
call by experiment. To try the pipeline out first, run `bash scripts/run_all.sh smoke`.
