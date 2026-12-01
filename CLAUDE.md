# bioagent

Claude Code plugin + Python toolkit (`src/bioagent`) for the course Project 4 biomedical analysis agent.

## Documentation scope

Minimal: keep `plans/notes.md` (project intent) and `docs/overview.md` (current state) up to date.
No other policy documents are required for this project.

## Environment

- `python -m uv run bioagent ...` (uv is not on the bash PATH). Python 3.12, torch cu130, RTX 3060 Ti 8 GB.
- Data cache: `BIOAGENT_DATA_CACHE` (default `D:\PythonProject\mr-agent-runs\data_cache`).
- DataLoader `num_workers=0` on Windows.
