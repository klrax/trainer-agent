# Hybrid RAG & Nutrition Engine

All nutrition numbers and exercise references come from indexed datasets (11,207 total entries: 2,538 MEXT Japanese foods, 7,793 USDA SR Legacy foods, 876 exercises) rather than model memory.

## Retrieval Pipeline

```mermaid
graph LR
    Query["Food / Exercise Query"] --> Filters["Exact Filters<br/>(equipment, level, muscle)"]
    Filters --> BM25["trainer/rag/bm25.py<br/>Keyword search"]
    Filters --> Vec["trainer/rag/embed.py<br/>256-dim embeddings"]
    BM25 --> RRF["Reciprocal Rank Fusion<br/>trainer/rag/index.py"]
    Vec --> RRF
    RRF --> Meals["trainer/rag/meals.py<br/>Gram scaling & macro math"]
```

## Key Modules

| Module | Responsibility |
| :--- | :--- |
| [`trainer/rag/ingest.py`](../../trainer/rag/ingest.py) | Parses raw MEXT, USDA, and exercise files into unified documents |
| [`trainer/rag/knowledge.py`](../../trainer/rag/knowledge.py) | High-level `KnowledgeBase` query API |
| [`trainer/rag/index.py`](../../trainer/rag/index.py) | SQLite vector store (full scan over ~11k 256-dim vectors) + RRF hybrid search; falls back to BM25 on `EmbeddingUnavailable` |
| [`trainer/rag/glossary.py`](../../trainer/rag/glossary.py) / [`text.py`](../../trainer/rag/text.py) | Everyday-to-official food name mapping (e.g., `鶏むね肉` → `にわとり むね`) and tokenization |
| [`trainer/rag/meals.py`](../../trainer/rag/meals.py) | Resolves plain-word foods and quantities into grams/macros, refuses ambiguous/unknown items, reports assumed portion sizes, and solves grams for `suggest_meal` |

---

[← Agent Loop, Safety & Tools](./agent-and-tools.md) | [Wiki Home](./README.md) | [Testing & Evaluations →](./testing-and-evals.md)
