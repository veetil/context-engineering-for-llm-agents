# Blindspot-Aware Context Engineering

## What is an LLM blindspot?

An LLM blindspot is a region where the model is likely to fail because its internal knowledge, representations, or access paths are weak. The obvious blindspot is knowledge cutoff: the model does not know facts after training. The less obvious blindspots are often more dangerous:

- a fact existed before cutoff but did not stick,
- the information is in a low-resource language or dialect,
- the page is hard to crawl,
- the source is a table, PDF, image, or dashboard,
- the model sees the evidence but fails to integrate it,
- a domain heuristic contradicts naive common sense.

The cure is not "always retrieve more." The cure is to retrieve the kind of context that complements the likely blindspot.

## Blindspot taxonomy

A practical router should recognize five blindspot classes.

**Freshness blindspots** require live search, timestamps, and source recency checks.

**Weakly memorized domain knowledge** requires domain references, private data, examples, ontology, and authoritative APIs.

**Language and dialect blindspots** require multilingual retrieval, dialect-aware handling, and sometimes translation with provenance.

**Crawlability blindspots** require traversal, extraction, table/PDF handling, and visual memory.

**Long-context reasoning blindspots** require adaptive-k, reranking, graph structure, chunk-level utility, and staged reasoning.

## Implementation pattern: blindspot router

```python
def detect_blindspot(query: str, metadata: dict) -> str:
    q = query.lower()

    if any(w in q for w in ["latest", "current", "today", "recent", "this quarter"]):
        return "freshness"

    if metadata.get("language", "en") != "en":
        return "language_or_dialect"

    if metadata.get("requires_deep_site_traversal"):
        return "crawlability"

    if metadata.get("requires_many_documents"):
        return "long_context_reasoning"

    if metadata.get("domain") in {"finance", "legal", "medical", "industrial"}:
        return "weakly_memorized_domain_knowledge"

    return "none"
```

The router is intentionally simple at first. Later, it can be learned from traces.

## Retrieval policies by blindspot

```python
POLICIES = {
    "freshness": [
        "live_web_search",
        "time_filter",
        "source_timestamp_check",
        "conflict_with_old_memory_check",
    ],
    "weakly_memorized_domain_knowledge": [
        "domain_api",
        "private_docs",
        "ontology_expansion",
        "expert_playbook",
    ],
    "language_or_dialect": [
        "language_detect",
        "bilingual_query",
        "cross_lingual_rerank",
        "output_language_check",
    ],
    "crawlability": [
        "web_traversal",
        "page_map",
        "extract_tables_pdfs",
        "visual_or_layout_memory",
    ],
    "long_context_reasoning": [
        "adaptive_k",
        "context_scorer",
        "evidence_graph",
        "citation_coverage_check",
    ],
}
```

A good context system is a router plus tools, not one giant prompt.

## Freshness blindspots

For freshness, the model's memory is actively dangerous. The answer must come from evidence that has a timestamp.

```python
def require_freshness(evidence, max_age_days: int):
    fresh = [e for e in evidence if e.age_days <= max_age_days]
    if not fresh:
        raise ValueError("No sufficiently fresh evidence. Search again or refuse.")
    return fresh
```

A finance agent should use this for earnings, guidance, rates, legislation, lawsuits, product launches, and market data. A medical agent should use it when recommendations can change.

## Weakly memorized knowledge

A model may have seen a fact during training but fail to retrieve it reliably. This is common in niche industries, small companies, internal terminology, and expert workflows. The fix is to provide the missing domain substrate.

Examples:

- company hierarchy,
- supplier/customer relations,
- ticker/CIK/LEI mappings,
- event taxonomies,
- playbooks,
- known failure modes,
- examples of correct and incorrect reasoning.

The key implementation rule: do not ask the model to infer domain substrate from scratch during every task. Store it and retrieve it.

## Language and dialect blindspots

Cross-lingual context engineering should not simply translate the user query and hope. Use multiple paths.

```python
def multilingual_queries(query: str, user_language: str, source_languages: list[str]) -> list[dict]:
    queries = [{"query": query, "language": user_language, "purpose": "original"}]
    for lang in source_languages:
        queries.append({
            "query": f"Translate or rewrite this search query for sources in {lang}: {query}",
            "language": lang,
            "purpose": "source_language_search",
        })
    return queries
```

The answer should preserve the user's desired output language while citing original-language sources. For dialects, preserve original text and use normalization only as a retrieval aid.

## Crawlability blindspots

Some information is not absent. It is buried.

A search result may find the company homepage, but the needed data is three levels down in investor resources, a PDF, a table, or a JavaScript page. This requires traversal.

```python
def should_traverse(search_result: dict) -> bool:
    title = (search_result.get("title") or "").lower()
    url = (search_result.get("url") or "").lower()
    return any(x in title + " " + url for x in [
        "investor", "resources", "docs", "filings", "products", "support"
    ])
```

A traversal agent should maintain visited URLs, candidate anchors, extracted text, failed paths, and evidence found. Without memory, web agents loop.

## Long-context blindspots

A model can fail even when the answer is somewhere in the prompt. Distractors, ordering, buried evidence, and conflicting sources all hurt. The context layer should therefore produce a staged evidence pack:

1. key facts,
2. source excerpts,
3. conflict notes,
4. missing evidence,
5. final answer instructions.

This is better than dumping twenty chunks into the prompt.

## Model-specific blindspot profiling

Different models have different blindspots. Build a model profile.

```python
MODEL_PROFILE = {
    "gpt-5.5": {
        "strengths": ["long reasoning", "tool use", "structured synthesis"],
        "watchouts": ["cost", "latency"],
    },
    "small_local_model": {
        "strengths": ["cheap", "private", "fast"],
        "watchouts": ["weak long-context reasoning", "weak niche knowledge"],
    },
}
```

Then route harder blindspots to stronger models, better context, or human review.

## Closing the loop

Blindspot-aware systems improve by logging failures.

For every wrong answer, label the root cause:

- cutoff/freshness,
- missing source,
- weak domain memory,
- language/dialect,
- crawlability,
- table/PDF/image extraction,
- long-context integration,
- evaluator failure,
- user intent misunderstanding.

Over time, this becomes a training set for the context router.

## Exercises

1. Create ten freshness-sensitive questions and answer them with and without live evidence.
2. Build a low-resource language or dialect test with five queries. Compare direct answering, translation, and bilingual retrieval.
3. Pick a website with nested documentation. Compare search-only retrieval with two-hop traversal.
4. Build a blindspot classifier and manually label fifty failures.
5. Train a simple classifier to predict the blindspot class from query metadata and previous failures.
