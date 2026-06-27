"""
Context Engineering Examples
============================

Small implementation sketches for the book draft.

Install:
    pip install openai numpy networkx scikit-learn

Set:
    export OPENAI_API_KEY=...
    export OPENAI_MODEL=gpt-5.5
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Iterable, Literal

import networkx as nx
import numpy as np
from openai import OpenAI
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")
client = OpenAI()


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


def ask_with_evidence(query: str, evidence: list[Evidence]) -> str:
    evidence_block = "\n\n".join(
        f"[{i+1}] source_type={e.source_type} url={e.url}\n{e.text}"
        for i, e in enumerate(evidence)
    )
    response = client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {
                "role": "system",
                "content": (
                    "Answer only from the supplied evidence. "
                    "Cite evidence item numbers. If evidence is insufficient, say so."
                ),
            },
            {"role": "user", "content": f"Question:\n{query}\n\nEvidence:\n{evidence_block}"},
        ],
    )
    return response.output_text


def adaptive_k_by_score_gap(candidates: list[Evidence], *, min_k: int = 3, max_k: int = 12) -> list[Evidence]:
    if not candidates:
        return []
    ranked = sorted(candidates, key=lambda e: e.retrieval_score, reverse=True)[:max_k]
    if len(ranked) <= min_k:
        return ranked
    scores = np.array([e.retrieval_score for e in ranked], dtype=float)
    gaps = scores[:-1] - scores[1:]
    cutoff = int(np.argmax(gaps)) + 1
    k = max(min_k, min(cutoff, max_k))
    return ranked[:k]


def llm_context_judge(query: str, evidence: list[Evidence]) -> dict[str, Any]:
    evidence_block = "\n\n".join(f"- {e.text[:1000]}" for e in evidence)
    response = client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {"role": "system", "content": "You are a strict context evaluator. Return JSON only."},
            {
                "role": "user",
                "content": f"""
Evaluate whether this context pack is useful for answering the query.

Query:
{query}

Context pack:
{evidence_block}

Return JSON with:
- relevance: 0..1
- completeness: 0..1
- freshness: 0..1
- provenance_quality: 0..1
- should_answer: true/false
- missing_evidence: list of strings
""",
            },
        ],
    )
    return json.loads(response.output_text)


@dataclass
class Trace:
    query: str
    domain: str
    context_docs: list[Evidence]
    output_text: str
    eval_metrics: dict[str, float]
    latency_ms: float
    input_tokens: int
    output_tokens: int

    def reward(self) -> float:
        return (
            0.35 * self.eval_metrics.get("task_score", 0.0)
            + 0.25 * self.eval_metrics.get("faithfulness", 0.0)
            + 0.15 * self.eval_metrics.get("citation_accuracy", 0.0)
            + 0.15 * self.eval_metrics.get("completeness", 0.0)
            + 0.10 * self.eval_metrics.get("freshness", 0.0)
            - 0.03 * math.log1p(self.latency_ms)
            - 0.02 * math.log1p(self.input_tokens + self.output_tokens)
        )


def featurize_trace(trace: Trace) -> np.ndarray:
    n_docs = len(trace.context_docs)
    scores = [d.retrieval_score for d in trace.context_docs]
    total_tokens = sum(d.tokens for d in trace.context_docs)
    source_diversity = len(set(d.source_type for d in trace.context_docs))
    has_graph = int(any(d.source_type == "ontology_graph" for d in trace.context_docs))
    has_fresh = int(any(d.source_type == "fresh_web" for d in trace.context_docs))
    has_private = int(any(d.source_type == "private_doc" for d in trace.context_docs))
    max_age = max([d.age_days for d in trace.context_docs], default=9999)
    domain_id = {"finance": 0, "legal": 1, "engineering": 2, "science": 3}.get(trace.domain, 9)
    return np.array([
        domain_id,
        n_docs,
        np.mean(scores) if scores else 0.0,
        max(scores) if scores else 0.0,
        total_tokens,
        source_diversity,
        has_graph,
        has_fresh,
        has_private,
        max_age,
    ], dtype=float)


def train_context_reward_model(traces: list[Trace]) -> HistGradientBoostingRegressor:
    X = np.vstack([featurize_trace(t) for t in traces])
    y = np.array([t.reward() for t in traces])
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print("context reward model MAE:", round(mean_absolute_error(y_test, preds), 4))
    return model


def build_finance_ontology() -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    g.add_edge("Tesla", "TSLA", relation="ticker")
    g.add_edge("Tesla", "CIK_1318605", relation="sec_cik")
    g.add_edge("Tesla", "Panasonic", relation="battery_supplier")
    g.add_edge("Tesla", "LG Energy Solution", relation="battery_supplier")
    g.add_edge("Panasonic", "Lithium Hydroxide", relation="uses_material")
    g.add_edge("LG Energy Solution", "Cathode", relation="uses_component")
    g.add_edge("LULD halt", "intraday_volatility", relation="risk_signal")
    g.add_edge("earnings rally halt", "avoid_chasing_without_reopen_confirmation", relation="trading_heuristic")
    return g


def expand_entities(graph: nx.MultiDiGraph, seeds: Iterable[str], allowed_relations: set[str], max_hops: int = 2) -> set[str]:
    visited = set(seeds)
    frontier = set(seeds)
    for _ in range(max_hops):
        nxt = set()
        for node in frontier:
            for _, nbr, data in graph.out_edges(node, data=True):
                if data.get("relation") in allowed_relations and nbr not in visited:
                    visited.add(nbr)
                    nxt.add(nbr)
            for nbr, _, data in graph.in_edges(node, data=True):
                if data.get("relation") in allowed_relations and nbr not in visited:
                    visited.add(nbr)
                    nxt.add(nbr)
        frontier = nxt
    return visited


Blindspot = Literal[
    "freshness",
    "weakly_memorized_domain_knowledge",
    "language_or_dialect",
    "crawlability",
    "long_context_reasoning",
    "none",
]


def route_by_blindspot(query: str, metadata: dict[str, Any]) -> dict[str, Any]:
    q = query.lower()
    if any(w in q for w in ["latest", "current", "today", "this week", "2026", "recent"]):
        kind: Blindspot = "freshness"
    elif metadata.get("language", "en") != "en":
        kind = "language_or_dialect"
    elif metadata.get("requires_deep_site_traversal"):
        kind = "crawlability"
    elif metadata.get("requires_many_documents"):
        kind = "long_context_reasoning"
    elif metadata.get("domain") in {"finance", "medical", "legal", "industrial"}:
        kind = "weakly_memorized_domain_knowledge"
    else:
        kind = "none"

    policy = {
        "freshness": ["live_web_search", "time_filter", "source_timestamp_check"],
        "weakly_memorized_domain_knowledge": ["domain_api", "private_docs", "ontology_expansion"],
        "language_or_dialect": ["language_detect", "bilingual_query", "cross_lingual_rerank"],
        "crawlability": ["web_traversal", "page_map", "extract_tables_pdfs"],
        "long_context_reasoning": ["adaptive_k", "context_scorer", "evidence_graph"],
        "none": ["hybrid_retrieval", "rerank"],
    }[kind]
    return {"blindspot": kind, "retrieval_policy": policy}
