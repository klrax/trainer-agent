# Testing & Evaluation

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [evals/run_evals.py](../../evals/run_evals.py)
- [tests/test_s3_tools.py](../../tests/test_s3_tools.py)

</details>



This page provides an overview of the testing and evaluation infrastructure used in `trainer-agent`. The verification strategy is split into two complementary layers: deterministic unit tests that validate isolated components using mocked or fake models, and end-z-end scenario evaluations that test the entire agent loop against real LLM outputs and stochastic behaviors.

For comprehensive details on individual test files, assertion helpers, and evaluation execution harnesses, refer to the child pages:
- [Unit Test Suite](./5.1-unit-test-suite.md)
- [Scenario & Retrieval Evaluations](./5.2-scenario-and-retrieval-evaluations.md)

---

## 5.1 Unit Test Suite

The unit test suite covers core components across the `tests/` directory, verifying everything from atomic JSON file persistence (`Store`) and Mifflin-St Jeor coaching math to tool schemas, safety guardrails, RAG retrieval, and the conversational agent loop. Unit tests run quickly without consuming live API tokens, using mock interfaces and deterministic fixtures to ensure code correctness.

Tool schemas and execution logic are strictly validated via test suites such as `tests/test_s3_tools.py`, which checks that every registered tool defines a valid JSON input schema and correctly handles error propagation as text strings rather than raising unhandled exceptions [`tests/test_s3_tools.py:25-61`](../../tests/test_s3_tools.py#L25-L61).

For detailed coverage of test patterns across store operations, coaching logic, tools, context builders, agent loops, Ollama adapters, turn pipelines, meals, and RAG retrieval, see [Unit Test Suite](./5.1-unit-test-suite.md).

```mermaid
graph TD
    subgraph "NaturalLanguageSpace"
        NS1["ToolSchemaValidation"]
        NS2["StorePersistenceTests"]
        NS3["WorkoutGuardChecks"]
    end
    subgraph "CodeEntitySpace"
        CS1["tests/test_s3_tools.py:test_s3_every_tool_has_a_schema"]
        CS2["trainer/store.py:Store"]
        CS3["tests/test_s3_tools.py:test_s3_log_workout_guards"]
    end
    NS1 --> CS1
    NS2 --> CS2
    NS3 --> CS3
```
Sources: `tests/test_s3_tools.py`, `trainer/store.py`

---

## 5.2 Scenario & Retrieval Evaluations

While unit tests verify code logic, end-z-end model evaluations prove that the entire agent runtime behaves correctly when interacting with real LLM providers. The evaluation harness defined in `evals/run_evals.py` seeds a fresh `Store` instance for each scenario, feeds a single user message through the request pipeline [`evals/run_evals.py:1-35`](../../evals/run_evals.py#L1-L35), and inspects both the resulting state changes (tool calls, database records) and the generated text.

The evaluation suite utilizes an LLM-as-a-judge mechanism (`judge`) to grade qualitative coaching responses [`evals/run_evals.py:58-71`](../../evals/run_evals.py#L58-L71), alongside deterministic helper assertions (`need`, `numbers_right`, `succeeded`) defined in `evals/tool_checks.py` [`evals/run_evals.py:26`](../../evals/run_evals.py#L26). Retrieval benchmarks in `evals/retrieval_eval.py` and `evals/retrieval_cases.jsonl` further measure precision and recall for hybrid RAG searches.

For details on running scenarios, tracking token usage via `UsageLog`, and comparing model performance, see [Scenario & Retrieval Evaluations](./5.2-scenario-and-retrieval-evaluations.md).

```mermaid
graph TD
    subgraph "NaturalLanguageSpace"
        EN1["ScenarioEvaluationRunner"]
        EN2["LLMAsAJudgeGrade"]
        EN3["DeterministicToolAssertion"]
    end
    subgraph "CodeEntitySpace"
        ES1["evals/run_evals.py:Scenario"]
        ES2["evals/run_evals.py:judge"]
        ES3["evals/tool_checks.py:need"]
    end
    EN1 --> ES1
    EN2 --> ES2
    EN3 --> ES3
```
Sources: `evals/run_evals.py`, `evals/tool_checks.py`, `evals/retrieval_eval.py`

---

[← 4.3 Meal Resolution & Suggestions](./4.3-meal-resolution-and-suggestions.md) | [Wiki Home](./README.md) | [5.1 Unit Test Suite →](./5.1-unit-test-suite.md)
