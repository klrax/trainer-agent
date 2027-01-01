# Hybrid RAG & Nutrition Engine

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [trainer/rag/__init__.py](../../trainer/rag/__init__.py)
- [trainer/rag/bm25.py](../../trainer/rag/bm25.py)
- [trainer/rag/embed.py](../../trainer/rag/embed.py)
- [trainer/rag/knowledge.py](../../trainer/rag/knowledge.py)
- [trainer/rag/meals.py](../../trainer/rag/meals.py)

</details>



The Hybrid RAG & Nutrition Engine powers the agent's domain knowledge for foods and exercises. Following the project's deterministic-code-first philosophy, retrieval-augmented generation (RAG) is used exclusively to find the correct database entries, while deterministic code performs all mathematical calculations [trainer/rag/knowledge.py:1-5()]. The language model never multiplies grams by calories or estimates macro totals directly. Food and exercise datasets are indexed using a hybrid approach combining lexical scoring (BM25) and local neural embeddings.

For details on index structures, ranking algorithms, and embedding configurations, see [Indexing, Search & Embeddings](./4.1-indexing-search-and-embeddings.md). For SQLite storage schemas, batch loading, and the `KnowledgeBase` facade, see [Data Ingestion & KnowledgeBase](./4.2-data-ingestion-and-knowledgebase.md). For plain-word food resolution, staple mapping, and meal planning logic, see [Meal Resolution & Suggestions](./4.3-meal-resolution-and-suggestions.md).

---

## 4.1 Indexing, Search & Embeddings

The search pipeline blends lexical keyword scoring with semantic vector search. Lexical scoring is implemented via a custom BM25 index (`trainer/rag/bm25.py:16-35()`) that calculates term frequency and inverse document frequency. Semantic search leverages local Ollama embeddings (`trainer/rag/embed.py:37-46()`) using the `embeddinggemma:300m` model, optimized via Matryoshka dimensionality reduction down to 256 dimensions and unit normalization (`trainer/rag/embed.py:30-35()`).

For details on Reciprocal Rank Fusion (RRF), tokenization, text normalization, and domain glossaries, see [Indexing, Search & Embeddings](./4.1-indexing-search-and-embeddings.md).

```mermaid
graph TD
    Query["UserQuerySpace"] --> Tokenizer["trainer/rag/text.py:tokenize"]
    Tokenizer --> BM25Engine["trainer/rag/bm25.py:BM25.scores"]
    Tokenizer --> EmbedEngine["trainer/rag/embed.py:embed"]
    BM25Engine --> RRFFusion["trainer/rag/index.py:Index.search"]
    EmbedEngine --> RRFFusion
    RRFFusion --> RankedHits["KnowledgeBaseHits"]

    style Query fill:none,stroke:#000,stroke-width:2px
    style Tokenizer fill:none,stroke:#000,stroke-width:2px
    style BM25Engine fill:none,stroke:#000,stroke-width:2px
    style EmbedEngine fill:none,stroke:#000,stroke-width:2px
    style RRFFusion fill:none,stroke:#000,stroke-width:2px
    style RankedHits fill:none,stroke:#000,stroke-width:2px
```
*Figure 4.1: Natural Language Space to Code Entity Space mapping for Hybrid Search.*

Sources: [`trainer/rag/bm25.py:16-35`](../../trainer/rag/bm25.py#L16-L35), [`trainer/rag/embed.py:30-45`](../../trainer/rag/embed.py#L30-L45), [`trainer/rag/knowledge.py:1-5`](../../trainer/rag/knowledge.py#L1-L5)

---

## 4.2 Data Ingestion & KnowledgeBase

Data ingestion processes raw MEXT and USDA food datasets alongside the `free-exercise-db` exercise catalog into an optimized SQLite database (`trainer/rag/ingest.py`). The `KnowledgeBase` class (`trainer/rag/knowledge.py:37-40()`) acts as the primary programmatic facade invoked by agent tools. It provides core lookup methods including `search_foods` [trainer/rag/knowledge.py:54-74()], `nutrition` [trainer/rag/knowledge.py:76-117()], and `search_exercises` [trainer/rag/knowledge.py:119-127()].

For details on SQLite database schemas, batch embedding routines, and filtering logic, see [Data Ingestion & KnowledgeBase](./4.2-data-ingestion-and-knowledgebase.md).

```mermaid
graph TD
    NLInput["UserExerciseQuery"] --> KBMethod["trainer/rag/knowledge.py:KnowledgeBase.search_exercises"]
    KBMethod --> IndexLookup["trainer/rag/index.py:Index.search"]
    IndexLookup --> SQLFetch["trainer/rag/ingest.py:load_docs"]
    SQLFetch --> FilterResults["trainer/rag/knowledge.py:BODY_PARTS"]

    style NLInput fill:none,stroke:#000,stroke-width:2px
    style KBMethod fill:none,stroke:#000,stroke-width:2px
    style IndexLookup fill:none,stroke:#000,stroke-width:2px
    style SQLFetch fill:none,stroke:#000,stroke-width:2px
    style FilterResults fill:none,stroke:#000,stroke-width:2px
```
*Figure 4.2: Natural Language Space to Code Entity Space mapping for Exercise Retrieval.*

Sources: [`trainer/rag/knowledge.py:37-127`](../../trainer/rag/knowledge.py#L37-L127), [`trainer/rag/ingest.py:1-1`](../../trainer/rag/ingest.py#L1-L1)

---

## 4.3 Meal Resolution & Suggestions

The meal resolution module (`trainer/rag/meals.py`) bridges conversational food descriptions with precise database records. It defines a curated dictionary of common foods (`STAPLES`) with standard physical unit conversions (grams per piece, slice, bowl, or cup) (`trainer/rag/meals.py:43-95()`). Functions such as `resolve` and `calculate` map plain-word user queries to exact database food IDs, convert units to grams, and compute aggregated macronutrient totals deterministically.

For details on unit-to-gram conversion logic, macro calculation rules, and `AVOID` filtering during meal suggestions, see [Meal Resolution & Suggestions](./4.3-meal-resolution-and-suggestions.md).

Sources: [`trainer/rag/meals.py:1-95`](../../trainer/rag/meals.py#L1-L95)

---

[← 3.2 Coaching Algorithms & Persistence](./3.2-coaching-algorithms-and-persistence.md) | [Wiki Home](./README.md) | [4.1 Indexing, Search & Embeddings →](./4.1-indexing-search-and-embeddings.md)
