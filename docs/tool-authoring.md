# Writing a bioagent tool family

Status: Current

This guide is for anyone adding registered tools to `src/bioagent/tools/`. The agent (Claude, at run
time) only *selects* tools and sets their parameters; every tool is written ahead of time and wraps
an established package wherever one exists.

## Contract

Read `src/bioagent/core.py` (artifact types, `ToolContext`, `ToolResult`, `@tool`),
`src/bioagent/registry.py` (capability record schema, goals/tasks vocabulary, stages, `requires`
predicates) and `src/bioagent/invoke.py` (how a tool is called; `quick_context`, `data_artifact`).
The worked example is `tools/common.py` + `registry/common.yaml`.

One family = one module `tools/<family>.py` + one record file `registry/<family>.yaml` + one test
file `tests/test_<family>.py`. Do not edit shared files (`core.py`, `registry.py`, `invoke.py`,
`data.py`, `features.py`, `utils.py`, other families' files); if the contract is missing something,
say so in your report instead.

## Rules

- **Fit on training rows** (`ctx.train_idx`) unless the record says `transductive: true`; outputs always
  cover all samples in dataset order.
- **Labels are audit-only.** A tool that calls `ctx.labels()` must declare `uses_labels: true`. Such tools are
  allowed for prediction/label-transfer tasks and for audit tools (stage `describe`); the validator
  forbids them as selection evaluators elsewhere. Label-free tools never read labels.
- **Respect `ctx.deadline`** in training loops (stop when `ctx.deadline.expired()`), seed everything with
  `ctx.seed`, DataLoader `num_workers=0` (Windows), call `torch.cuda.empty_cache()` after GPU work.
- **Fail with `ToolError("what to change")`** for expected misuse (wrong modality, too many features for a dense
  method, ...). Guard memory: no dense n x n matrices above ~20k samples, no dense ATAC peak matrices.
- **Metrics** are flat `{name: scalar}` (rounded to 4 decimals), named in the record's `evaluates`. They are cited
  in the report by key `<step_id>.<metric>`, so names must be stable and self-explanatory.
- **Figures** go to `ctx.figure("<name>")` (matplotlib, `dpi=120`, `bbox_inches="tight"`, close the figure);
  return `ctx.rel(path)` in `ToolResult.figures`. Prefer one informative figure per tool.
- **Notes** (`ToolResult.notes`) carry caveats the report must state (e.g. "single donor: tests are
  descriptive").
- **Evaluators** (`stage: evaluate`) compare candidates. They take one variadic slot `candidates`
  (name -> artifact) plus optional fixed slots, and return
  `metrics = {"per_candidate": {name: {metric: value}}, "higher_is_better": {metric: bool}}`.
  The runner applies the plan's selection rule (baseline kept unless a challenger wins by the declared
  margin), so evaluators only measure.
- **Heritage**: set `heritage` to `dr`, `gen`, `mmrl` (ported from an earlier agent) or `new`. When porting,
  copy the method code into the family module (no imports from the old repositories) and keep a
  one-line provenance comment.

## Smoke cases

Each module defines `SMOKE: dict[str, dict]`, one entry per tool:

```python
SMOKE = {
    "leiden": {"data": "synthetic", "build": lambda ds, ctx: ({"graph": ...}, {"resolution": 1.0})},
}
```

`data` is one of `synthetic` (`data.make_synthetic`), `pbmc` (500 cells of 10x Multiome PBMC: modalities
`rna`, `atac` as `counts`, label `cell_type`), `roco` (ROCOv2 with 60 train / 20 val / 20 test pairs:
modalities `image`, `text`, label `imaging_modality`). `build(ds, ctx)` returns `(inputs, params)`,
producing upstream artifacts by calling other tools through `bioagent.invoke.invoke` or building them
directly. `bioagent smoke` runs every case with a 2-minute cap per tool and records
`verified` / `failed` in `registry/smoke_status.json`; default plans use verified tools only.

## Testing

`tests/test_<family>.py` runs a few representative tools on `make_synthetic` (fast, CPU-friendly; mark
anything over ~30 s with `@pytest.mark.slow`). Run: `python -m uv run pytest tests/test_<family>.py -q`.
Also check `python -m uv run python -c "from bioagent.registry import load_records, schema_problems; print(schema_problems(load_records()))"`
prints `[]`.
