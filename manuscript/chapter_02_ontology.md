# Ontology and Taxonomy: Making the Domain Legible to the Agent

## Why ontology matters

Many LLM errors are not caused by lack of language ability. They are caused by lack of domain structure. The model sees words, but the domain operates through typed objects and relationships.

In finance, "Apple" may mean a company, a ticker, a legal entity, a security, a subsidiary, a supplier, a customer, a brand, or a product ecosystem. In manufacturing, a part may belong to a product, be supplied by a vendor, depend on a material, and be affected by a regulation. In trading, a stock halt during an earnings rally may look bullish to common sense, but domain experience may say that chasing before or immediately after the halt is often dangerous.

Ontology is how the system makes these distinctions explicit.

## Taxonomy versus ontology versus knowledge graph

A **taxonomy** is a controlled hierarchy of categories. Example: market event -> earnings event -> guidance raise.

An **ontology** defines entity types, relation types, constraints, and meanings. Example: a `SubsidiaryOf` relation is different from a `SupplierOf` relation.

A **knowledge graph** stores actual entities and edges. Example: Company A supplies cathode material to Company B; Company B is a subsidiary of Company C; Company C files with CIK X.

For context engineering, these are not academic artifacts. They are routing and retrieval controls.

## Minimum viable ontology

Do not start by building a giant ontology. Start with the task.

For a finance research agent, a minimum ontology might include:

```python
ENTITY_TYPES = [
    "Company",
    "Security",
    "Filing",
    "Product",
    "Facility",
    "Customer",
    "Supplier",
    "Regulator",
    "Event",
    "Metric",
]

RELATION_TYPES = [
    "has_ticker",
    "has_cik",
    "subsidiary_of",
    "supplier_of",
    "customer_of",
    "manufactures",
    "located_in",
    "mentions_risk",
    "announced_event",
    "affected_by_regulation",
]
```

This small ontology already prevents many errors. It tells the system what to extract, how to join sources, how to expand context, and how to ask better follow-up questions.

## Implementation pattern: graph expansion

Use vector search to find seed evidence, then use ontology to expand.

```python
import networkx as nx

def build_graph():
    g = nx.MultiDiGraph()
    g.add_edge("Tesla", "TSLA", relation="has_ticker")
    g.add_edge("Tesla", "CIK_1318605", relation="has_cik")
    g.add_edge("Tesla", "Panasonic", relation="battery_supplier")
    g.add_edge("Panasonic", "Lithium Hydroxide", relation="uses_material")
    return g

def expand_entities(graph, seeds, allowed_relations, max_hops=2):
    visited = set(seeds)
    frontier = set(seeds)

    for _ in range(max_hops):
        nxt = set()
        for node in frontier:
            for _, nbr, data in graph.out_edges(node, data=True):
                if data.get("relation") in allowed_relations and nbr not in visited:
                    visited.add(nbr)
                    nxt.add(nbr)
        frontier = nxt

    return visited
```

If the user asks about Tesla battery chemicals, the system should not retrieve only chunks with "Tesla." It should also retrieve Panasonic, LG Energy Solution, lithium hydroxide, cathode, and relevant filings or news.

## Implementation pattern: ontology-constrained extraction

An LLM extractor should not invent arbitrary relation names. Give it the ontology.

```python
def extraction_prompt(text: str) -> str:
    return f"""
Extract only these relation types:
- has_ticker
- has_cik
- subsidiary_of
- supplier_of
- customer_of
- manufactures
- located_in
- mentions_risk
- announced_event
- affected_by_regulation

Return JSON edges:
[
  {{"source": "...", "relation": "...", "target": "...", "evidence_quote": "..."}}
]

Text:
{text}
"""
```

This makes the knowledge base more stable over time. It also allows deterministic validation: reject relation types outside the ontology, require evidence quotes, and mark uncertain edges.

## Implementation pattern: competency questions

Every ontology should come with tests.

```python
COMPETENCY_QUESTIONS = [
    "Given a company name, can we find its ticker and CIK?",
    "Given a supplier, can we find exposed customers?",
    "Given an event, can we find affected companies?",
    "Given a subsidiary, can we find direct and ultimate parent?",
    "Given a risk factor, can we identify which product line it affects?",
]
```

If the ontology cannot answer the questions the agent must answer, it is not useful yet. This is more practical than debating ontology purity.

## Trading example: halt on earnings rally

Common sense might say: "The stock was halted because demand was so strong; buy immediately." Domain experience may say: "A volatility halt after a large earnings rally can be a poor entry because spreads widen, liquidity is unstable, reopen prints can reverse, and late buyers may be trapped."

Represent that as domain knowledge:

```python
g = nx.MultiDiGraph()
g.add_edge("earnings_rally_halt", "high_reopen_volatility", relation="implies_risk")
g.add_edge("earnings_rally_halt", "avoid_chasing", relation="trading_heuristic")
g.add_edge("avoid_chasing", "wait_for_reopen_confirmation", relation="preferred_action")
```

The point is not to make the graph trade automatically. The point is to prevent the LLM from applying naive semantic positivity to a domain-specific risk signal.

## Ontology-backed answer generation

A strong domain answer includes both retrieved text and graph facts.

```python
def build_context_pack(query, retrieved_docs, graph_facts):
    return {
        "query": query,
        "text_evidence": retrieved_docs,
        "ontology_facts": graph_facts,
        "instructions": [
            "Use ontology facts for entity identity and relationships.",
            "Use text evidence for claims and citations.",
            "If graph and text conflict, flag the conflict."
        ],
    }
```

This separates identity and relation truth from narrative evidence.

## When ontology is worth it

Ontology is worth the cost when:

- the domain is entity-heavy,
- queries require multi-hop reasoning,
- entity names are ambiguous,
- source data comes from multiple APIs,
- wrong joins are expensive,
- users ask recurring questions,
- the agent runs in a background loop,
- deterministic checks can replace LLM guessing.

Ontology may be overkill for one-off creative writing, simple FAQ, or tasks where a single document contains the answer.

## Exercises

1. Build a graph with ten companies, tickers, CIKs, suppliers, and products.
2. Ask the same question with vector-only retrieval and graph-expanded retrieval. Compare missing entities.
3. Add competency questions. Which ones fail?
4. Build an extractor that only emits approved relation types.
5. Create one domain heuristic, such as a trading halt rule or supply-chain risk rule, and show how it changes the model's answer.
