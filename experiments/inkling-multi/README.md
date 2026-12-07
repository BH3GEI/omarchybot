# Local-model decision layer and multi-robot planning

LLM path of the framework served by a local model (OpenAI/Anthropic-compatible endpoint), compared with a hosted model,
plus a multi-robot task-allocation demo.

- `twin-ink2.patch`: changes to `core/evalsuite/worker.py`, `core/harness/llm.py`, `core/suite.py` (timeouts, curl transport options,
  multi-robot entry). Apply from the repo root: `git apply experiments/inkling-multi/twin-ink2.patch`
- `multi.py`: multi-robot board — the model assigns subtasks to robots given travel and work times.
- `stress.py`: concurrent one-shot requests against the endpoint (`DORA_LLM_BASE`, `DORA_LLM_KEY`).
- `report.py`, `table.md`: result table (valve_turn, `--hard 0.6`, held-out seeds 1000–1079).

Result (n = 80): local model 56/80 (16 episodes lost to upstream 5xx and counted as failures), hosted model 68/80,
memory 70/80, retry 67/80, wm 54/80; no false success claims on any path.
