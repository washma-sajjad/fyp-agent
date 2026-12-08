# FAIReR curation agent

One LLM orchestrator, 4 tools, 3 human checkpoints (see `../CLAUDE.md` and `prompts/system.md`).

| Part | Status |
|---|---|
| `agent/llm.py`: OpenAI-compatible client, 429 backoff | built |
| `agent/orchestrator.py`: tool loop, checkpoints 1–3 | built, not yet run against a live model |
| Tool 1 `find` | stub |
| Tool 2 `stage` | **built, tested on M007** |
| Tool 3 `run_verify` | stub |
| Tool 4 `package` | stub |
| `eval/score.py` | built. Baseline on M003/M009/M013: 12/22 scorable fields (55%); M007 control 6/6 |

## Eval
`eval/answer_key.csv` is the curation tracker's "Model Registry" sheet (TSV export,
banner row dropped). The first data row is the sheet's worked example and is skipped.
```bash
.venv/bin/python -I eval/score.py --ids M003 M009 M013 --csv eval/score_3rows.csv
```

## How to run the Stage evaluation
Run from `agent/` after Setup (below). Stage needs network access but no `LLM_API_KEY`.

1. Stage each model and save its output to `eval/runs/` (`< /dev/null` leaves checkpoint 1 as `pending`, so the run doesn't wait for go/no-go):
```bash
.venv/bin/python -m agent.tools.stage --paper 10.1145/3773656.3773682 --repo https://github.com/Saiful185/AMR-EnsembleNet --json eval/runs/M003.json < /dev/null > eval/runs/M003.report.txt
.venv/bin/python -m agent.tools.stage --paper 10.7717/peerj.10555 --repo https://github.com/BigDataBiology/macrel --json eval/runs/M009.json < /dev/null > eval/runs/M009.report.txt
.venv/bin/python -m agent.tools.stage --paper 10.1016/j.cels.2020.06.010 --repo https://github.com/openvax/mhcflurry --json eval/runs/M013.json < /dev/null > eval/runs/M013.report.txt
.venv/bin/python -m agent.tools.stage --paper 10.1038/s41467-024-51651-9 --repo https://github.com/danielchang2002/GMWI2 --json eval/runs/M007.json < /dev/null > eval/runs/M007.report.txt
```
2. Score them against the answer key (M007 is the control, so score it separately):
```bash
.venv/bin/python -I eval/score.py --ids M003 M009 M013 --csv eval/score_3rows.csv
.venv/bin/python -I eval/score.py --ids M007
```
With the committed `eval/runs/` outputs, the result is 17/22 scorable fields (77%) on M003/M009/M013 and 6/6 on M007. You can skip step 1 to re-score those committed outputs without any network access.

## Setup
```bash
~/.local/bin/uv venv .venv --python 3.12
~/.local/bin/uv pip install --python .venv/bin/python -r requirements.txt
export LLM_API_KEY=...        # shell only, never in a file
# optional: LLM_MODEL (default: gemini-3.8-flash)
# optional: LLM_BASE_URL (default: Gemini OpenAI endpoint), GITHUB_TOKEN (higher API rate limit)
```

## Stage on its own (checkpoint 1 asks go/no-go)
```bash
.venv/bin/python -m agent.tools.stage --paper 10.1038/s41467-024-51651-9 \
    --repo https://github.com/danielchang2002/GMWI2
```
Downloads go to `staging/<owner>__<repo>__<sha7>/` with `SHA256SUMS` and `stage_report.json`.
They are stored read-only and never executed, unpickled or unzipped. Every run writes
`logs/<run_id>.jsonl`.

## Stage: which release is used
When the weights or data come from GitHub releases, Stage picks the release that matches the paper:
1. A release whose tag is named in the paper's code/data availability statement. The text comes from Europe PMC open-access full text, and the whole text is searched if it has no such section.
2. Otherwise, the last release published on or before the paper's publication date (Crossref; a month-only date counts as the end of that month). Confidence is at most medium.
3. Otherwise, the newest release, with confidence **low** and the reason given in the gate's `reason` field.

The other candidate releases are always listed in the report notes. Files at the pinned repo
commit are used instead when they score at least as well as any release asset.

## Scorer categories
`match`, `MISMATCH`, `SAME-FILE-DIFF-RELEASE` (the same file from a different release than the
answer key; it is not a match and counts against accuracy), and `n/a`. A field is `n/a` when the key
says Unclear, Partial or TBD.

## Checkpoints
1. After `stage`: the gate report (weights, data, licence, published).
2. After `run_verify`: the reproduction status and findings.
3. Before `package`: approve what gets packaged.

With no terminal attached, a checkpoint is recorded as `pending` and the run stops.
