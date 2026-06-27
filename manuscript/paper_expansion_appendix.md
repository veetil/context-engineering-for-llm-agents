# Appendix: Paper Expansion Notes

This appendix turns the research list into readable implementation notes. Each item is written as a one-paragraph source note plus a practical implementation idea. Treat this as the book's source-of-truth layer, not final polished prose.

## Accurate data and context selection papers

### A Survey of Context Engineering for Large Language Models

This survey is the umbrella paper for the whole book. Its central value is the shift from "prompt engineering" to a broader systems discipline: context retrieval and generation, context processing, context management, RAG, memory, tools, and multi-agent orchestration. In practice, this means an agent's quality is not just the model call; it is the pipeline that decides what data to fetch, what to omit, what to compress, how to order evidence, and how to preserve state across long tasks. Implement it by defining a `ContextPack` object with source type, timestamp, provenance, token cost, confidence, and intended use, then forcing every agent step to consume or produce such packs rather than unstructured text blobs.

### Efficient Context Selection for Long-Context QA: Adaptive-k

Adaptive-k attacks a deceptively common failure: fixed top-k retrieval. Fixed k wastes tokens when the answer needs one document and misses evidence when the answer needs a set. The paper's practical idea is to use the distribution of retrieval scores to decide how many passages to keep. A simple implementation sorts retrieved chunks by similarity, looks for a sharp score drop, and keeps documents before the drop subject to min/max bounds. This gives the reader an easy aha: better context is often less context, selected dynamically.

### Relevance Isn't All You Need: Scaling RAG Systems with Inference-Time Compute

This paper is useful because it challenges the naive "retrieve more and reason harder" instinct. It argues that retrieval relevance alone is an insufficient objective when downstream answer quality and inference cost matter. The implementation lesson is to score a context pack by task utility, not only semantic similarity. In code, replace `top_k = retriever.search(query)` with `candidate_packs = generate_packs(query); best = argmax(answer_quality_estimate - cost_penalty)`.

### Direct Retrieval-Augmented Optimization

DRO-style work points toward end-to-end optimization of the retriever and generator together. The practical takeaway for builders is not necessarily to train an end-to-end RAG model on day one, but to log traces so that later optimization is possible: query, candidates retrieved, context selected, output, evaluator scores, and user correction. The implementation pattern is a trace store plus an offline training job that learns which retrieval choices lead to better answers.

### Influence Guided Context Selection for Effective RAG

This paper reframes context selection as inference-time data valuation. Instead of asking "is this chunk relevant?", it asks "how much does this chunk improve the generated answer when included with the other chunks?" The paper introduces contextual influence value and trains a surrogate model to estimate that value more cheaply. Implement the idea by running ablations on a small trace set: generate with all documents, then remove each document and measure evaluator score drop. Train a lightweight regressor to predict future document contribution from query, document, source type, similarity, and redundancy features.

### RAGferee: Contextual Reward Models for RAG

RAGferee is important because generic reward models often like fluent answers, while RAG systems need grounded answers. It builds reward models for RAG-specific judgments such as faithfulness to context, relevance, completeness, concision, and appropriate refusal. The implementation pattern is to create preference pairs where one answer is grounded and the other is plausible but unsupported, then train or prompt a judge to prefer groundedness over style. For a beginner version, use an LLM judge that returns JSON scores for `faithfulness`, `support`, `missing_evidence`, and `should_refuse`.

### Evaluate-as-Action

EvalAct treats evaluation as a process action inside retrieval-augmented agents. Instead of waiting until the final answer, every search or retrieval step is followed by an explicit evaluation step. The implementation idea is simple and powerful: after every tool call, ask the agent or judge, "Did this retrieved evidence materially advance the task? What is missing? Should we continue searching?" This creates dense process feedback and prevents agents from drifting through noisy search results.

### LongR

LongR addresses long-context reasoning with dense utility rewards. The practical lesson is that long contexts create credit-assignment problems: a final answer score does not tell you which evidence chunks helped or hurt. Implement this as chunk-level evidence rewards. After an answer is generated, ask a judge to mark each chunk as used, useful-but-unused, distracting, or unsupported. Then use those labels to improve future context ranking.

### LongRLVR

LongRLVR is another useful long-context reinforcement-learning result because it emphasizes verifiable context rewards. For a practitioner, the key idea is to separate grounding from final generation. The system should get credit for selecting the right evidence even if the final wording is imperfect, and it should be penalized for answering from the wrong evidence even when the answer sounds plausible. Implement this with retrieval labels and citation checks before any free-form answer score.

### ContextualJudgeBench

This benchmark matters because it warns that evaluators are not magic. LLM judges themselves can fail when context is long, ambiguous, contradictory, or incomplete. The implementation lesson is to evaluate the evaluator. Create a small human-labeled set of context packs and expected judgments, then measure judge agreement and failure clusters before trusting the judge in a closed-loop optimizer.

### ContextBench

ContextBench studies context retrieval in coding agents and shows a gap between context explored and context actually used. This is directly relevant to agent design: retrieval breadth can look impressive while utilization remains poor. Implement the lesson by logging two sets for every run: `explored_context` and `used_context`. A good UI should show both, because wasted context is often the hidden cause of latency, cost, and confusion.

### RAGen

RAGen proposes domain-specific data generation for adapting and evaluating RAG systems. The book-level lesson is that domains often lack good eval questions, so you need a pipeline to generate context-rich question-answer-context triples from the domain corpus. Implement it by sampling authoritative documents, generating questions whose answers require those documents, and validating answers with citation checks before adding them to the eval set.

### AutoAdapt

AutoAdapt treats domain adaptation as a constrained planning problem. Given a task, data, latency, hardware, and budget constraints, it plans a valid adaptation pipeline rather than asking humans to manually try RAG, fine-tuning, prompt tweaks, and hyperparameters. Implement the simplified version as a planner that chooses among "better retrieval," "ontology," "distillation labels," "fine-tuning," and "do nothing" based on data volume, ground-truth labels, freshness needs, and cost.

### Domain Adaptation for Polymer-Composite Additive Manufacturing

This applied study is especially book-worthy because it shows that in a specialized engineering domain, RAG over a curated corpus beat both a generic baseline and naive fine-tuning on raw domain text. The important practitioner lesson is not "never fine-tune"; it is "do not fine-tune on unstructured domain text when the real problem is missing evidence at inference time." Implement the idea by building a small curated corpus from papers, standards, manufacturer docs, and procedures, then compare baseline LLM, RAG, and fine-tuned model on expert-designed questions.

### HPC-LLM

HPC-LLM is a practical domain-adapted assistant for high-performance computing workflows such as Slurm, MPI, GPU usage, filesystems, and troubleshooting. The lesson is that domain adaptation often means tool-aware retrieval over operational references, not only better natural language modeling. Implement this by creating task-specific retrievers for command docs, cluster policies, known error messages, and past incidents, then routing each user query to the right source class.

## Ontology, taxonomy, and knowledge graph papers

### GraphRAG

GraphRAG is a foundational system idea for this chapter: build a graph of entities, relations, and communities from a corpus, then retrieve through that graph rather than through isolated chunks alone. It is valuable when the domain is relational or narrative: subsidiaries, suppliers, product lines, regulations, events, and causal chains. Implement the first version with entity extraction, relation extraction, graph clustering, community summaries, and query-time expansion from seed entities to nearby evidence.

### Knowledge Graph-Guided Retrieval Augmented Generation (KG2RAG)

KG2RAG argues that chunks are not independent; they contain fact-level relationships that can guide retrieval. The practical implementation is to retrieve seed chunks with vector search, map them to graph nodes, expand along typed relations, and then organize the final context as a connected evidence subgraph. This is ideal for corporate hierarchy, supply chain, legal clauses, and incident analysis.

### OG-RAG: Ontology-Grounded Retrieval-Augmented Generation

OG-RAG anchors retrieval in a domain ontology, which helps the model retrieve fewer but more precise facts. The implementation idea is to define domain classes and relations first, then use them to constrain retrieval: "company" is different from "security"; "supplier" is different from "customer"; "direct parent" is different from "ultimate parent." This reduces hallucination caused by fuzzy natural-language categories.

### QuARK

QuARK integrates a structured knowledge graph into domain-specific question answering. The core lesson is that an LLM should not rely only on latent knowledge for specialized domains. It should query or receive structured knowledge that encodes domain entities and relationships. Implement this by translating a question into a graph lookup plus a text retrieval query, then merging both into the evidence pack.

### Ontology Generation Using Large Language Models

This line of work studies how LLMs can draft ontologies. The implementation lesson is to use LLMs for the first draft, not final authority. Prompt the model for entity types, relation types, constraints, and competency questions; then validate with examples and human review. In a finance system, this might produce classes like `Company`, `Security`, `Filing`, `Event`, `SupplierRelationship`, and `TradingHalt`.

### Assessing LLMs for Domain-Specific Ontology Generation

This paper family is useful because it asks whether LLM-generated ontologies are actually good for a domain, not just plausible. The implementation pattern is to evaluate an ontology with competency questions: can it answer the questions the system must support? A good agent should generate an ontology draft and a test suite at the same time.

### RIGOR: Retrieval-Augmented Generation of Ontologies from Relational Databases

RIGOR shows how to create richer ontologies from relational schemas with retrieval and iteration. The practical lesson is that many companies already have proto-ontologies hiding in tables: columns, foreign keys, enums, naming conventions, and joins. Implement by reading database schemas, asking an LLM to propose classes and relations, retrieving documentation for ambiguous fields, and iterating until competency questions pass.

### LLMs Assisting Ontology Evaluation

Ontology evaluation is labor-intensive. This work suggests LLMs can help verify competency questions and flag gaps. The implementation idea is to keep ontology tests close to the ontology itself. For every relation type, include positive examples, negative examples, and questions the graph should answer. Let an LLM propose failures, but require deterministic checks when possible.

### Ontology Learning and Knowledge Graph Construction

This comparison line studies how different KG construction strategies affect RAG performance. The book lesson is that "use a graph" is not enough; graph quality, chunk alignment, relation typing, and retrieval strategy all matter. Implement by comparing vector-only RAG, LLM-built graph, ontology-guided graph, and hybrid graph-vector retrieval on the same test set.

### Knowledge Graphs as the Missing Data Layer for LLM-Based Industrial Asset Operations

This paper is one of the clearest practical arguments for structured domain data. In industrial asset operations, deterministic graph handlers dramatically outperform an LLM reasoning over flat stores. The lesson generalizes: for operational domains, ask the LLM to map language to a typed query and let the graph/database do deterministic work. Implement this by using the LLM for intent parsing and Cypher/SQL generation, not for free-form reasoning over raw tables.

### Efficient Knowledge Graph Construction and Retrieval for Large-Scale RAG Systems

This work is valuable because it addresses cost. Full LLM-based graph construction can be expensive; dependency-based NLP and lightweight graph retrieval can recover much of the benefit more cheaply. Implement the first version with classical entity/relation extraction, one-hop traversal, hybrid node identification, and only use LLM extraction for high-value or ambiguous relations.

## Blindspot papers

### Facts Fade Fast

Facts Fade Fast shows that models can retain outdated medical knowledge and continue to produce old recommendations when consensus changes. The lesson is that knowledge cutoff is not just missing new facts; it is also old facts overpowering new evidence. Implement a freshness guard: if the domain is medicine, policy, finance, law, or fast-moving technology, require recent evidence and timestamped citations before answering.

### RAG or Learning? Continuous Knowledge Drift

This paper evaluates adaptation methods under real-world knowledge drift and finds that both vanilla RAG and learning-based updates can struggle. Its Chronos baseline organizes retrieved evidence into an event evolution graph. Implement the idea by storing evidence as time-stamped states and transitions, not just latest snippets. For example: "company announced guidance," "guidance revised," "regulator objected," "deal terminated."

### When Benchmarks Age

This work warns that factuality benchmarks themselves can become outdated. The practical lesson is that eval sets need freshness metadata. Implement by adding `valid_from`, `valid_until`, and `last_verified_at` to every factual eval item. A stale benchmark can make a model look wrong for saying the current truth or right for repeating an obsolete answer.

### LiveNewsBench

LiveNewsBench evaluates agentic web search using freshly generated news questions. It matters because it separates model memory from search ability. Implement the lesson by maintaining a fresh-question eval set generated from current news or filings. The system should answer only by searching, and the evaluator should check both final answer and search path.

### WebWalker

WebWalker targets crawlability blindspots: information may exist online but require navigation through subpages. Standard search retrieves shallow pages; traversal agents explore site structure. Implement a depth-controlled browsing policy: if search results point to a landing page, crawl linked pages that match task-relevant anchors, extract tables/PDFs, and stop when evidence confidence crosses a threshold.

### See and Remember

This work focuses on multimodal web traversal with visual grounding and explicit memory. The implementation lesson is that some web failures are visual/navigation failures, not language failures. For sites with dashboards, menus, images, and repeated layouts, maintain a page memory: current page, visited links, visual anchors, failed paths, and extracted evidence.

### Linguistic Blind Spots of Large Language Models

This paper shows that models can struggle with fine-grained linguistic structures even when they produce fluent text. The broader context-engineering lesson is that "the model speaks the language" does not mean it understands every linguistic phenomenon. Implement by routing syntactically complex or annotation-heavy tasks to specialized parsers, linguistic tools, or examples rather than asking the LLM to infer everything.

### XRAG: Cross-Lingual Retrieval-Augmented Generation

XRAG reveals that cross-lingual RAG is not solved by translation alone. Models may retrieve evidence in one language and answer in another, but struggle with reasoning across language boundaries or maintaining the requested output language. Implement bilingual retrieval: create queries in both user language and likely source language, retrieve both, translate or summarize evidence with provenance, and enforce output-language checks.

### LLM Probe

LLM Probe provides a structured way to test low-resource language ability across lexical alignment, POS recognition, morphosyntax, and translation. The implementation lesson is to profile a model before trusting it in a low-resource language. Build a small diagnostic suite for the domain's target language or dialect, then route to translation, native sources, or human review when the model is weak.

### ENDIVE

ENDIVE benchmarks dialectal robustness across underrepresented English dialects. The context-engineering lesson is that dialect is not merely "bad grammar" to normalize away; it may carry meaning and cultural context. Implement by preserving original text, adding dialect-aware paraphrases only as retrieval aids, and evaluating whether outputs respect the user's language variety.

### AraDiCE

AraDiCE studies dialectal and cultural capabilities in Arabic. Its relevance is that language coverage must include culture and dialect, not only ISO language codes. Implement this by tagging evidence with region, dialect, and cultural context, then retrieving from the appropriate locale instead of defaulting to high-resource standard-language sources.

### Syntactic Blind Spots

This paper shows that models can fail on semantically simple problems phrased in unfamiliar syntactic forms. The implementation idea is syntax-aware paraphrasing: generate multiple semantically equivalent forms, solve each, and compare. For domain systems, this helps distinguish a real knowledge gap from a prompt-form brittleness problem.
