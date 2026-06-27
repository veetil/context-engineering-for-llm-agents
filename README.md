# Context Engineering for LLM Agents

A working technical-book manuscript on context engineering for LLM agents.

This draft currently contains three Leanpub-ready chapters:

1. **Accurate Data** — accurate data as the first layer of context engineering.
2. **Ontology** — domain ontologies, taxonomies, and knowledge graphs as context infrastructure.
3. **Blindspots** — blindspot-aware retrieval and context routing for LLMs.

The manuscript is written in Markdown and arranged for Leanpub.

## Repository layout

```text
manuscript/
  Book.txt
  chapter_01_accurate_data.md
  chapter_02_ontology.md
  chapter_03_blindspots.md
  paper_expansion_appendix.md
  references.md
code/
  context_engineering_examples.py
```

## Leanpub use

Create a Leanpub book project and upload or sync the `manuscript/` directory. `Book.txt` defines chapter order.

## Code examples

The code examples are illustrative Python sketches for:

- evidence objects
- adaptive-k context selection
- LLM-based context judging
- context reward modeling
- ontology graph expansion
- blindspot-aware routing

Install example dependencies:

```bash
pip install openai numpy networkx scikit-learn
```

Set your OpenAI key:

```bash
export OPENAI_API_KEY=...
export OPENAI_MODEL=gpt-5.5
```

## Draft status

This is v0.1. It is intended as a source-of-truth manuscript draft, not final polished prose.

Next steps:

1. Run and harden code examples.
2. Add diagrams.
3. Add more finance-specific case studies.
4. Add exercises and companion notebooks.
5. Publish early on Leanpub and iterate.
