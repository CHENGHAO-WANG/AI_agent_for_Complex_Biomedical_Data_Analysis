# bioagent: an AI agent for complex biomedical data analysis

Given a biomedical dataset and a free-text objective, the agent inspects the data, identifies the
analytical challenges, maps the objective onto analysis goals, writes a locked analysis plan from a
registry of package-based tools, executes it against baselines, evaluates the results against
pre-registered criteria and writes a report. It combines three earlier course agents: dimension
reduction (dr-agent), generative models (genagent) and multimodal representation learning (mmrl).

The agent is a Claude Code plugin (`/bioagent:run`); Claude makes the decisions, and a deterministic
Python toolkit (`bioagent`) does every computation.

## Install

```bash
python -m uv sync            # Python 3.12, torch cu130 (Windows/Linux), all tool packages
```

Data for the two built-in datasets (`pbmc_multiome`: 10x Multiome PBMC 10k RNA+ATAC;
`roco`: ROCOv2 radiology images + captions subset) is read from `BIOAGENT_DATA_CACHE`, or downloaded
on first use.

## Run (one command)

```bash
python -m uv run python -m bioagent.launch --data pbmc_multiome \
  --objective "Identify and characterize major PBMC populations, ..." --export generated_report_1
python -m uv run python -m bioagent.launch --data roco \
  --objective "Evaluate image-caption correspondence, ..." --export generated_report_2
```

This runs Claude Code headless with the plugin, no questions, and a 25-minute execution budget, and
copies the deliverables to `outputs/<name>/`: the report (`<name>.md/.html/.pdf`),
`analysis_plan.md`, `methods_summary.md`, `evaluation/` (comparisons, criteria, step metrics),
`figures/`, and the run records needed to audit or replay it.

Interactive use inside Claude Code: `claude --plugin-dir .` then
`/bioagent:run <dataset> "<objective>"`. Any `.h5mu`, `.h5ad`, 10x `.h5`, `.npz`, `.csv/.tsv/.parquet`
file, folder of `.h5ad` files or folder of images (+ `captions.csv`) works as a dataset.

## Toolkit

`bioagent <command>`: `init` (load, profile, detect challenges), `registry` (eligible tools),
`plan` (validate + lock), `execute` (isolated subprocess per step, comparisons, criteria), `show`,
`revise` (one round), `note` (decision log with evidence keys), `report`, `replay` (re-run without
the agent), `smoke` (smoke-test tools). See `docs/overview.md`.

## Tests

```bash
python -m uv run pytest -q            # add -m "not slow" for the quick set
python -m uv run bioagent smoke       # 2-minute smoke test of every registered tool
```
