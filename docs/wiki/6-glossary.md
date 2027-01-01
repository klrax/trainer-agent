# Glossary

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [README.md](../../README.md)
- [evals/run_evals.py](../../evals/run_evals.py)
- [trainer/rag/__init__.py](../../trainer/rag/__init__.py)
- [trainer/rag/bm25.py](../../trainer/rag/bm25.py)
- [trainer/rag/embed.py](../../trainer/rag/embed.py)
- [trainer/rag/knowledge.py](../../trainer/rag/knowledge.py)
- [trainer/rag/meals.py](../../trainer/rag/meals.py)
- [trainer/tools.py](../../trainer/tools.py)

</details>



## Purpose and Scope
This page defines codebase-specific terms, acronyms, domain jargon, and architectural concepts used throughout the `trainer-agent` repository. Each entry provides technical context, references to underlying mathematical or logical models, and direct code pointers to facilitate navigation of the implementation.

Sources: [`README.md:1-127`](../../README.md#L1-L127)

---

## 1. Domain & Fitness Concepts

### PFC (Protein, Fat, Carbohydrate)
The primary macronutrients tracked for nutritional planning and target management. In the codebase, macronutrient structures and calculations uniformly use keys `protein_g`, `fat_g`, and `carbs_g`, paired with calories (`kcal`).
* Code pointers: [`trainer/coaching.py`](../../trainer/coaching.py), [`trainer/rag/knowledge.py`](../../trainer/rag/knowledge.py)

Sources: [`trainer/rag/knowledge.py:15-117`](../../trainer/rag/knowledge.py#L15-L117)

### Double-progression
A progressive overload method implemented in strength training where a user works within a rep range (e.g., 3x5-8). Once the upper rep limit is achieved across all sets, the weight is increased for the next session.
* Code pointers: [`trainer/coaching.py`](../../trainer/coaching.py)

Sources: [`README.md:32-34`](../../README.md#L32-L34)

### Mifflin-St Jeor
The empirical formula utilized to calculate basal metabolic rate (BMR) based on sex, age, height, and weight, adjusted by daily activity multipliers to determine calorie and macro targets.
* Code pointers: [`trainer/coaching.py`](../../trainer/coaching.py)

Sources: [`README.md:32-34`](../../README.md#L32-L34)

### Staples
A predefined dictionary of common foods (`STAPLES`) mapped directly to verified table entry IDs (`mext:` or `usda:`). Staples define standard unit conversions (e.g., `slice=55`, `piece=150`, `bowl=150`) to translate plain-word user input into precise gram weights.
* Code pointers: [`trainer/rag/meals.py:28-96`](../../trainer/rag/meals.py#L28-L96)

Sources: [`trainer/rag/meals.py:28-96`](../../trainer/rag/meals.py#L28-L96)

### Write Tools
Mutating operations within the tool registry (`log_meal`, `log_workout`, `update_profile`) that modify persistent state. Evals enforce that informational queries or questions do not invoke these tools.
* Code pointers: [`evals/run_evals.py:74-81`](../../evals/run_evals.py#L74-L81), [`trainer/tools.py:57-107`](../../trainer/tools.py#L57-L107)

Sources: [`evals/run_evals.py:74-81`](../../evals/run_evals.py#L74-L81)

---

## Natural Language Space to Code Entity Space: Coaching & Nutrition

```mermaid
graph TD
    A["UserNaturalLanguageRequest"] --> B["trainer/tools.py:run_tool"]
    B --> C["trainer/rag/meals.py:resolve"]
    C --> D["trainer/rag/meals.py:STAPLES"]
    C --> E["trainer/rag/knowledge.py:KnowledgeBase"]
    E --> F["trainer/store.py:Store"]
    
    subgraph "Code Entity Space"
      B
      C
      D
      E
      F
    end
```
Sources: [`trainer/tools.py:1-107`](../../trainer/tools.py#L1-L107), [`trainer/rag/meals.py:28-110`](../../trainer/rag/meals.py#L28-L110), [`trainer/rag/knowledge.py:37-118`](../../trainer/rag/knowledge.py#L37-L118)

---

## 2. Retrieval & RAG Pipeline

### BM25
A probabilistic lexical ranking function used for exact keyword search. It scores documents based on query term frequency, document length normalization parameters (`K1=1.2`, `B=0.75`), and inverse document frequency (`idf`).
* Code pointers: [`trainer/rag/bm25.py:13-35`](../../trainer/rag/bm25.py#L13-L35)

Sources: [`trainer/rag/bm25.py:1-42`](../../trainer/rag/bm25.py#L1-L42)

### Reciprocal Rank Fusion (RRF)
The algorithm used in hybrid search to merge lexical scores (BM25) and semantic vector similarity scores without requiring score normalization.
* Code pointers: [`trainer/rag/index.py`](../../trainer/rag/index.py)

Sources: [`README.md:60-61`](../../README.md#L60-L61)

### Matryoshka Embeddings
Truncated vector representations generated via local Ollama models (`embeddinggemma:300m`). Full embeddings are sliced down to 256 dimensions (`DIMS = 256`) and normalized to unit length so that cosine similarity reduces to a fast dot product.
* Code pointers: [`trainer/rag/embed.py:13-35`](../../trainer/rag/embed.py#L13-L35)

Sources: [`trainer/rag/embed.py:1-45`](../../trainer/rag/embed.py#L1-L45)

### MEXT
The Japanese Standard Tables of Food Composition (*日本食品標準成分表*), representing 2,538 food items ingested into the SQLite database.
* Code pointers: [`trainer/rag/ingest.py`](../../trainer/rag/ingest.py), [`trainer/rag/knowledge.py:61-63`](../../trainer/rag/knowledge.py#L61-L63)

Sources: [`README.md:58-59`](../../README.md#L58-L59)

### USDA SR Legacy
The United States Department of Agriculture FoodData Central SR Legacy dataset, containing 7,793 US food items ingested into the SQLite database.
* Code pointers: [`trainer/rag/ingest.py`](../../trainer/rag/ingest.py)

Sources: [`README.md:58-59`](../../README.md#L58-L59)

---

## Natural Language Space to Code Entity Space: Hybrid Retrieval

```mermaid
graph TD
    Q["UserQueryString"] --> T["trainer/rag/text.py:normalize"]
    T --> B["trainer/rag/bm25.py:BM25.scores"]
    T --> E["trainer/rag/embed.py:embed"]
    B --> R["trainer/rag/index.py:Index.search"]
    E --> R
    R --> K["trainer/rag/knowledge.py:KnowledgeBase"]

    subgraph "Code Entity Space"
      T
      B
      E
      R
      K
    end
```
Sources: [`trainer/rag/text.py:1-20`](../../trainer/rag/text.py#L1-L20), [`trainer/rag/bm25.py:29-35`](../../trainer/rag/bm25.py#L29-L35), [`trainer/rag/embed.py:37-45`](../../trainer/rag/embed.py#L37-L45), [`trainer/rag/knowledge.py:37-74`](../../trainer/rag/knowledge.py#L37-L74)

---

## 3. Architecture & Runtime Jargon

### Direct Reply
An optimization technique where specific tool outputs (such as nutrition logging or day summaries) are returned directly to the user as the system's final answer, bypassing redundant model text-generation turns.
* Code pointers: [`trainer/direct.py`](../../trainer/direct.py), [`README.md:67-68`](../../README.md#L67-L68)

Sources: [`README.md:67-68`](../../README.md#L67-L68)

### `days_ago`
An integer parameter accepted by nutritional and day-context tools where `0` denotes the current date (today) and `1` denotes yesterday, supporting relative date queries.
* Code pointers: [`trainer/tools.py:28`](../../trainer/tools.py#L28), [`trainer/tools.py:115-119`](../../trainer/tools.py#L115-L119)

Sources: [`trainer/tools.py:28-28`](../../trainer/tools.py#L28-L28)

---

[← 5.2 Scenario & Retrieval Evaluations](./5.2-scenario-and-retrieval-evaluations.md) | [Wiki Home](./README.md)
