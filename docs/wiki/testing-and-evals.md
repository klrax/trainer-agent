# Testing & Evaluations

## Unit Tests ([`tests/`](../../tests))

Run with `uv run pytest`:

| Test File | Coverage |
| :--- | :--- |
| `test_s1_store.py`, `test_context.py` | Atomic JSON persistence and context assembly |
| `test_s2_coaching.py` | Mifflin-St Jeor targets and double-progression arithmetic |
| `test_s3_tools.py`, `test_turn.py` | Tool schemas, dispatch, and pre-model safety checks |
| `test_s4_agent.py`, `test_s4b_ollama.py` | Agent loop, parallel tool calls, and Ollama adapter |
| `test_rag.py`, `test_meals.py` | Hybrid search, fallback, and meal gram/macro resolution |
| `test_eval_checks.py` | Deterministic eval assertion helpers |

## Evaluation Harness ([`evals/`](../../evals))

| Script | Purpose |
| :--- | :--- |
| [`evals/run_evals.py`](../../evals/run_evals.py) | End-to-end coaching scenario runner |
| [`evals/tool_checks.py`](../../evals/tool_checks.py) | Deterministic checks on tool calls and outputs |
| [`evals/retrieval_eval.py`](../../evals/retrieval_eval.py) | Compares BM25, vector, and hybrid search (hit@1, hit@5, MRR) on `retrieval_cases.jsonl` |
| [`evals/compare.py`](../../evals/compare.py) | Side-by-side comparison of saved eval runs |

---

[← Hybrid RAG & Nutrition Engine](./rag-and-nutrition.md) | [Wiki Home](./README.md)
