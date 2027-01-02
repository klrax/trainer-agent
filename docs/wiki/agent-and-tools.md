# Agent Loop, Safety & Tools

## Turn Lifecycle

1. [`trainer/cli.py`](../../trainer/cli.py) reads user input and invokes [`trainer/turn.py`](../../trainer/turn.py).
2. [`trainer/safety.py`](../../trainer/safety.py) runs **before any model call**: clear joint-pain reports return a fixed stop-and-refer response; ambiguous joint mentions ask a clarifying question without suggesting weights.
3. [`trainer/agent.py`](../../trainer/agent.py) (`run_turn`) loops on `call_model(messages)`, executing parallel tool calls via [`trainer/tools.py`](../../trainer/tools.py) (`run_tool`) and returning tool errors as text until the model answers or hits the step limit.
4. For local models, [`trainer/direct.py`](../../trainer/direct.py) prints single-tool nutrition answers directly without a second LLM call.

## Core Modules

| Module | Responsibility |
| :--- | :--- |
| [`trainer/prompts.py`](../../trainer/prompts.py) | System prompt assembly and coaching rules |
| [`trainer/llm.py`](../../trainer/llm.py) | Anthropic Claude API provider |
| [`trainer/llm_ollama.py`](../../trainer/llm_ollama.py) | OpenAI-compatible chat adapter for Ollama / vLLM |
| [`trainer/tools.py`](../../trainer/tools.py) | 13 strict JSON-schema tools (including `get_context`, which bundles date, profile, and today's workout + weights in one call) |
| [`trainer/coaching.py`](../../trainer/coaching.py) | Mifflin-St Jeor calorie/macro targets, weekly split resolution, and double-progression weight suggestions |
| [`trainer/context.py`](../../trainer/context.py) | Builds structured daily context snapshots |
| [`trainer/store.py`](../../trainer/store.py) | Atomic file-backed JSON persistence for profile, workouts, and meals |

---

[Wiki Home](./README.md) | [Hybrid RAG & Nutrition Engine →](./rag-and-nutrition.md)
