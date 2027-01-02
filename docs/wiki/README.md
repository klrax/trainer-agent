# trainer-agent — Documentation

Tool-using AI strength and nutrition coach built with a **deterministic-code-first** design: all calorie/macro arithmetic, progressive overload calculations, pain safety checks, and persistence run in Python code while the LLM (Claude API or local Ollama) handles conversation and tool orchestration.

## Architecture

```mermaid
graph TD
    CLI["trainer/cli.py"] --> Turn["trainer/turn.py"]
    Turn --> Safety["trainer/safety.py<br/>Pre-model pain check"]
    Safety --> Agent["trainer/agent.py<br/>Tool-calling loop"]
    Agent --> LLM["trainer/llm.py (Claude)<br/>trainer/llm_ollama.py (Ollama)"]
    Agent --> Tools["trainer/tools.py<br/>13 JSON-schema tools"]
    Tools --> Core["context.py / coaching.py / store.py"]
    Tools --> RAG["trainer/rag/<br/>Hybrid BM25 + SQLite vectors"]
```

## Quick Start

```bash
uv sync
uv run pytest                  # Unit test suite
uv run python -m trainer.cli   # Start interactive coaching CLI
```

See [`README.md`](../../README.md) for MEXT/USDA/exercise data download commands and Ollama/Anthropic environment setup.

## Pages

- [Agent Loop, Safety & Tools](./agent-and-tools.md) — Turn lifecycle, LLM providers, safety guardrails, coaching logic, and persistence
- [Hybrid RAG & Nutrition Engine](./rag-and-nutrition.md) — BM25 + embedding retrieval, data ingestion, and meal resolution
- [Testing & Evaluations](./testing-and-evals.md) — Unit tests, end-to-end scenario evals, and retrieval benchmarks
