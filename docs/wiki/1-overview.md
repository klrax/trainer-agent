# Overview

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [README.md](../../README.md)
- [trainer/__init__.py](../../trainer/__init__.py)

</details>



Trainer Agent is a tool-using AI strength coach designed to plan training sessions, suggest progressive overload working weights, and track nutrition against precise calorie and macro targets [`README.md:1-5`](../../README.md#L1-L5). The core philosophy of Trainer Agent is a **deterministic-code-first design**: all arithmetic (Mifflin-St Jeor calorie and macro calculations, double-progression weight increments), safety guardrails (joint pain checks), data persistence, and meal unit resolutions are strictly computed in deterministic Python code rather than left to the Large Language Model [`README.md:32-36`](../../README.md#L32-L36), [`README.md:63-66`](../../README.md#L63-L66). The LLM's role is restricted to natural language understanding, conversation, and tool orchestration.

```
Sources: README.md:1-36
```

## System Topology

The system connects user-facing command-line inputs through a robust middleware and tool dispatch layer into stateless JSON storage and hybrid Retrieval-Augmented Generation (RAG) databases [`README.md:19-24`](../../README.md#L19-L24), [`README.md:35-36`](../../README.md#L35-L36), [`README.md:52-56`](../../README.md#L52-L56). 

```mermaid
graph TD
    User["User Natural Language Input"] --> CLI["trainer/cli.py"]
    CLI --> Turn["trainer/turn.py (respond)"]
    Turn --> Safety["trainer/safety.py"]
    Safety --> Agent["trainer/agent.py (run_turn)"]
    Agent --> LLMSelect{"Provider Selection"}
    LLMSelect -->|Anthropic| Claude["trainer/llm.py"]
    LLMSelect -->|Ollama/vLLM| Ollama["trainer/llm_ollama.py"]
    Agent --> ToolDispatch["trainer/tools.py (run_tool)"]
    ToolDispatch --> Context["trainer/context.py"]
    ToolDispatch --> Coaching["trainer/coaching.py"]
    ToolDispatch --> Store["trainer/store.py"]
    ToolDispatch --> RAG["trainer/rag/knowledge.py"]
```
*Figure 1: High-level System Topology mapping natural language inputs to code modules.*

```
Sources: README.md:19-38, README.md:52-56
```

## Architecture & Setup Overview

The codebase is structured into modular subsystems separating CLI entrypoints, turn lifecycles, prompt engineering, safety checks, LLM adapters, 13 core tools, coaching algorithms, atomic storage, and a hybrid RAG retrieval pipeline [`README.md:26-38`](../../README.md#L26-L38), [`README.md:63-75`](../../README.md#L63-L75). 

For setup instructions, dependency management via `uv`, and configuration of Claude or Ollama providers, see [Getting Started & CLI](./1.1-getting-started-and-cli.md) [`README.md:90-103`](../../README.md#L90-L103).

For a detailed breakdown of the request-response lifecycle, pre-model safety filtering, and agent turn execution, see [System Architecture & Turn Lifecycle](./1.2-system-architecture-and-turn-lifecycle.md) [`README.md:26-28`](../../README.md#L26-L28).

```mermaid
graph LR
    Overview["1. Overview"] --> GettingStarted["1.1 Getting Started & CLI"]
    Overview --> TurnLifecycle["1.2 System Architecture & Turn Lifecycle"]
```
*Figure 2: Child page hierarchy linking setup and execution details.*

```
Sources: README.md:26-38, README.md:90-103
```

---

[Wiki Home](./README.md) | [1.1 Getting Started & CLI →](./1.1-getting-started-and-cli.md)
