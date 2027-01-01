# Coaching, State & Tools

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [trainer/coaching.py](../../trainer/coaching.py)
- [trainer/store.py](../../trainer/store.py)
- [trainer/tools.py](../../trainer/tools.py)

</details>



## Purpose and Scope

This page provides a high-level overview of the agent's interaction tools, deterministic coaching formulas, and file-backed persistence layer. In the `trainer-agent` architecture, Large Language Models (LLMs) are used strictly for natural language understanding and conversation, while all mathematical operations, state mutations, and tool interfaces are handled by deterministic Python code. 

For deep technical details, implementation specifics, and edge cases, refer to the child pages:
- For tool schemas and context building, see [Tool Registry & Execution](./3.1-tool-registry-and-execution.md).
- For nutritional math, progressive overload rules, and atomic storage, see [Coaching Algorithms & Persistence](./3.2-coaching-algorithms-and-persistence.md).

---

## Tool Registry & Execution Overview

The agent interacts with the environment and its memory via 13 JSON-schema tools defined in `trainer/tools.py` [`trainer/tools.py:1-57`](../../trainer/tools.py#L1-L57). These tools act as the model's interface to read profiles, log meals and workouts, query exercise history, and retrieve daily nutritional targets. 

Context building is managed by `trainer/context.py`, which aggregates profile data, current date information, and scheduled training sessions into a single structure exposed via the `get_context` tool [`trainer/tools.py:57-66`](../../trainer/tools.py#L57-L66).

For detailed schemas, the `run_tool` dispatcher, input validation guards, and date normalization (`days_ago`), see [Tool Registry & Execution](./3.1-tool-registry-and-execution.md).

Sources: [`trainer/tools.py:1-127`](../../trainer/tools.py#L1-L127)

---

## Coaching Algorithms & Persistence Overview

To avoid LLM arithmetic errors and rule hallucinations, all domain logic is implemented as pure Python functions in `trainer/coaching.py`. This includes:
- **Calorie and Macro Targets**: Calculations using the Mifflin-St Jeor BMR formula combined with activity multipliers and goal adjustments [`trainer/coaching.py:44-74`](../../trainer/coaching.py#L44-L74).
- **Progressive Overload**: Double-progression weight suggestion algorithms based on historical workout sets [`trainer/coaching.py:134-171`](../../trainer/coaching.py#L134-L171).
- **Training Splits**: Structured weekly exercise rotations defined in `SPLITS` and `SESSION_EXERCISES` [`trainer/coaching.py:23-41`](../../trainer/coaching.py#L23-L41).

State persistence is handled by `trainer/store.py`, which provides an atomic JSON file-backed `Store` [`trainer/store.py:21-53`](../../trainer/store.py#L21-L53). The store ensures that user profiles, workout logs, and meal records survive across chat sessions through safe temporary-file replacement patterns.

For detailed breakdown of formulas, validation rules, and atomic file operations, see [Coaching Algorithms & Persistence](./3.2-coaching-algorithms-and-persistence.md).

Sources: [`trainer/coaching.py:1-171`](../../trainer/coaching.py#L1-L171), [`trainer/store.py:1-121`](../../trainer/store.py#L1-L121)

---

## Architecture & Data Flow

### Diagram: Natural Language Space to Code Entity Space (Tools & Context)
The following diagram maps natural language user intents to the corresponding Python code structures responsible for tool definitions and context aggregation.

```mermaid
graph TD
    subgraph "Natural Language Space"
        NL_Intent["User Request: 'Log my meal' or 'What is my plan?'"]
    end

    subgraph "Code Entity Space"
        ToolsModule["trainer/tools.py: TOOLS definitions"]
        ContextModule["trainer/context.py: build_context()"]
        Dispatcher["trainer/tools.py: run_tool()"]
    end

    NL_Intent --> ToolsModule
    NL_Intent --> ContextModule
    ToolsModule --> Dispatcher
    ContextModule --> Dispatcher
```
Sources: [`trainer/tools.py:1-127`](../../trainer/tools.py#L1-L127)

### Diagram: Natural Language Space to Code Entity Space (Coaching & State)
The following diagram maps coaching requests and data storage operations to their underlying deterministic calculation and persistence modules.

```mermaid
graph TD
    subgraph "Natural Language Space"
        NL_Coaching["User requests target calories or next lifting weight"]
        NL_Storage["User saves profile, logs workout, or records meal"]
    end

    subgraph "Code Entity Space"
        CoachingModule["trainer/coaching.py: daily_targets() & next_weight()"]
        StoreModule["trainer/store.py: Store class & _save()"]
        AtomicWrite["trainer/store.py: os.replace() atomic write"]
    end

    NL_Coaching --> CoachingModule
    NL_Storage --> StoreModule
    StoreModule --> AtomicWrite
```
Sources: [`trainer/coaching.py:44-171`](../../trainer/coaching.py#L44-L171), [`trainer/store.py:21-53`](../../trainer/store.py#L21-L53)

---

[← 2.3 LLM Provider Abstraction](./2.3-llm-provider-abstraction.md) | [Wiki Home](./README.md) | [3.1 Tool Registry & Execution →](./3.1-tool-registry-and-execution.md)
