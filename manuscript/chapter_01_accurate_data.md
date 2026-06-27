# Accurate Data: The First Layer of Context Engineering

## Why this chapter exists

The first failure mode in agentic AI is not bad reasoning. It is bad input. A model can be brilliant and still fail when it receives stale evidence, thin evidence, synthetic examples masquerading as real data, irrelevant chunks, or documents stripped of provenance. Context engineering begins by asking a brutal question: **what data should the model see right now, for this task, under this budget?**

This chapter teaches accurate data as the first layer of context engineering. The reader should leave with a practical mental model:

1. identify the right source class,
2. retrieve enough candidate evidence,
3. select the evidence that improves downstream quality,
4. preserve provenance,
5. evaluate whether the answer is supported,
6. log the trace so future contexts get better.

The central distinction is between **available data** and **useful context**. A company may have millions of documents, a search engine may return thousands of hits, and a vector index may produce superficially similar chunks. But an LLM can only wait so long, process so much, and reason over so many distractors. The job of the context engineer is to convert abundant data into a compact, trustworthy evidence pack.

## Data source taxonomy

A practical context system should separate at least four source classes.

**Public web data** is useful for fresh events, market movement, product launches, news, public claims, and hard-to-predict developments. The risks are noise, SEO content, copied articles, missing timestamps, and pages that are hard to crawl.

**Paid or private data** is useful when accuracy and coverage matter: financial market data, licensed news, internal documents, CRM data, transaction logs, legal repositories, and proprietary research. The risks are API semantics, licensing, stale documentation, and hidden schema changes.

**Domain references** include books, manuals, standards, textbooks, internal playbooks, and expert-authored guides. These are not always "fresh," but they encode concepts, taxonomies, and heuristics that prevent naive answers.

**Academic research** is useful when the task requires method selection, benchmarking, or understanding the frontier. The risks are overfitting to papers that are not practically reproducible, ignoring code availability, and treating benchmark performance as product readiness.

## The evidence object

Do not pass raw snippets around your system. Use an evidence object.

```python
from dataclasses import dataclass
from typing import Any

@dataclass
class Evidence:
    id: str
    text: str
    source_type: str
    url: str | None = None
    timestamp: str | None = None
    retrieval_score: float = 0.0
    tokens: int = 0
    age_days: int = 9999
    metadata: dict[str, Any] | None = None
```

This object matters because the generator should know whether a sentence came from a recent filing, a stale blog post, a private memo, a textbook, or an LLM-generated label. Provenance is not decoration; it is a control surface.

## Implementation pattern: source routing

The first decision is not "what prompt should I use?" It is "what data source should I consult?"

```python
def route_source(query: str, task: dict) -> list[str]:
    q = query.lower()
    sources = []

    if any(w in q for w in ["latest", "current", "today", "this week", "2026"]):
        sources.append("fresh_web")

    if task.get("domain") == "finance":
        sources.extend(["sec_edgar", "market_data", "licensed_news"])

    if task.get("needs_method_selection"):
        sources.append("paper_search")

    if task.get("has_private_workspace"):
        sources.append("private_docs")

    if not sources:
        sources.append("hybrid_retrieval")

    return sources
```

The specific tools may change. The architecture should not. A task is routed to source classes; each source returns candidate evidence; candidates are judged, compressed, and passed to the model.

## Implementation pattern: adaptive context size

Fixed top-k retrieval is a beginner mistake. Some questions need one authoritative document. Others need a broad set of evidence. Adaptive-k retrieval uses the score distribution to choose how much context to keep.

```python
import numpy as np

def adaptive_k(candidates, min_k=3, max_k=12):
    ranked = sorted(candidates, key=lambda x: x.retrieval_score, reverse=True)[:max_k]
    if len(ranked) <= min_k:
        return ranked

    scores = np.array([x.retrieval_score for x in ranked])
    gaps = scores[:-1] - scores[1:]
    cutoff = int(np.argmax(gaps)) + 1
    k = max(min_k, min(cutoff, max_k))
    return ranked[:k]
```

The point is not that this exact heuristic is perfect. The point is that context length should be a decision, not a constant.

## Implementation pattern: context judging

Before the model answers, ask whether the context is good enough.

```python
import json
from openai import OpenAI

client = OpenAI()

def judge_context(query: str, evidence_text: str, model: str = "gpt-5.5") -> dict:
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": "You are a strict context evaluator. Return JSON only."
            },
            {
                "role": "user",
                "content": f"""
Query:
{query}

Evidence:
{evidence_text}

Score this evidence pack. Return JSON with:
relevance, completeness, freshness, provenance_quality,
should_answer, missing_evidence.
"""
            }
        ],
    )
    return json.loads(response.output_text)
```

In production, this evaluator should itself be evaluated. A judge that rewards fluent unsupported answers will destroy the system. A good judge rewards groundedness, completeness, citation accuracy, and appropriate refusal.

## Implementation pattern: answer only from evidence

The generator should not be invited to blend memory with sources when the task is factual.

```python
def answer_from_evidence(query: str, evidence_items: list[str], model: str = "gpt-5.5") -> str:
    evidence = "\n\n".join(f"[{i+1}] {text}" for i, text in enumerate(evidence_items))
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": (
                    "Answer only from the supplied evidence. "
                    "Cite bracketed evidence numbers. "
                    "If evidence is insufficient, say what is missing."
                ),
            },
            {"role": "user", "content": f"Question:\n{query}\n\nEvidence:\n{evidence}"},
        ],
    )
    return response.output_text
```

This is not just safety language. It creates a contract between data retrieval and generation.

## Model-based context optimization

Once the system logs enough traces, context engineering becomes an optimization problem.

A trace should include:

- initial query,
- workflow type,
- retrieved candidates,
- selected context,
- model output,
- evaluator scores,
- user corrections,
- latency and cost.

Then train a small reward model or regressor to predict which context pack will work best.

```python
def context_reward(metrics: dict, latency_ms: float, tokens: int) -> float:
    return (
        0.35 * metrics.get("task_score", 0)
        + 0.25 * metrics.get("faithfulness", 0)
        + 0.15 * metrics.get("citation_accuracy", 0)
        + 0.15 * metrics.get("completeness", 0)
        + 0.10 * metrics.get("freshness", 0)
        - 0.03 * math.log1p(latency_ms)
        - 0.02 * math.log1p(tokens)
    )
```

For an interactive agent, latency weight may be high. For a background analyst, completeness and evidence quality may dominate. For finance, provenance and timestamp quality often deserve explicit weight.

## Case study: finance research

Suppose the user asks:

> Which EV battery chemical companies are exposed to new demand from sodium-ion batteries?

A weak system searches the web once and summarizes. A stronger system routes the task:

1. web search for recent sodium-ion battery production and adoption news,
2. company/entity search for chemical manufacturers,
3. filings and investor presentations for segment exposure,
4. ontology expansion for subsidiaries, suppliers, and product names,
5. citation-backed answer with uncertainty labels.

The answer should distinguish:

- primary evidence from filings,
- secondary evidence from news,
- weak evidence from blogs,
- inferred exposure from direct confirmed exposure.

The difference between a toy answer and a finance-grade answer is the data layer.

## Chapter checklist

Before allowing the model to answer, ask:

- Is the source class right for this task?
- Is the evidence fresh enough?
- Are source timestamps preserved?
- Are claims traceable to specific documents?
- Is the context size adaptive?
- Have distractors been removed?
- Did the evaluator judge the context, not only the final answer?
- Is there a refusal path if evidence is insufficient?

## Exercises

1. Build a mini RAG system over ten SEC filings. Ask ten factual questions. Measure accuracy before and after adding citations.
2. Replace fixed top-5 retrieval with adaptive-k. Compare answer accuracy and token cost.
3. Create an evaluator that scores relevance, completeness, freshness, and provenance. Use it to reject weak context packs.
4. Log query, context, answer, and eval score for twenty runs. Train a simple regressor to predict context utility.
5. Take one answer that hallucinated. Identify whether the root cause was wrong source, stale source, missing source, poor retrieval, poor context ordering, or generator failure.
