# Product Requirement Document (PRD): Localized Document Knowledge Base and Visual Q&A Skill (`local-doc-kb`)

## 1. Purpose and Scope

The **Localized Document Knowledge Base and Visual Q&A Skill (`local-doc-kb`)** is a self-contained software module that transforms local document repositories (`.pdf`, `.md`, `.txt`, `.docx`) into a persistent hybrid index combining dense vector embeddings and a document-induced Knowledge Graph. It answers user questions strictly from the uploaded documents, enforces a deterministic abstention protocol when a question is not substantiated by the source text, and generates a standalone HTML verification dashboard (`dashboard.html`).

### 1.1 Core Design Objectives
* **Domain-Agnostic Document Understanding:** Process any instructional, technical, residential, craft, or operational manual (for example, water heater installation manuals, dollhouse assembly guides, espresso equipment manuals, biomedical procedures, or radio transceiver manuals) without relying on hardcoded domain-specific verb or synonym dictionaries.
* **Interactive Single-File Upload and Live Indexing:** Support bare skill invocation by rendering an initial empty dashboard (`--empty`) that lets users upload a single document file in the browser, observe live Knowledge Base construction progress (`"I am working on it"`), and immediately query the indexed document via the **Prompt Edit Box**.
* **Single-Pass Local Persistence:** Compute SHA-256 checksums for every ingested file and store them in `assets/storage_manifest.json` alongside `.kb_store/<kb_id>/` artifacts so subsequent queries reuse the index without re-parsing unchanged files.
* **Strict Closed-Book Grounding & Readable Synthesis:** Synthesize answers exclusively from retrieved source passages and document-derived Knowledge Graph triples via `scripts/llm_client.py` (supporting neural language model APIs, local Ollama servers, and deterministic discourse sentence reflow) without cluttering every line with repetitive source brackets. Abstain whenever fused retrieval confidence or lexical coverage falls below configured thresholds.
* **Interactive Visual Verification (`Document Knowledge Explorer`):** Produce a standalone `dashboard.html` artifact containing the grounded answer, source page snapshot with bounding-box highlight, zoomable extracted diagrams carousel, and an interactive 2-hop Knowledge Graph subgraph.

---

## 2. System Architecture and Data Flow

```text
+-----------------------------------------------------------------------------------+
| 0. Interactive UI Upload & Progress Server (scripts/serve_dashboard.py)           |
|    - Renders initial empty dashboard.html (AWAITING UPLOAD state)                 |
|    - Accepts single-file upload (/api/upload) & streams stage telemetry (/api/job)|
|    - Reveals Prompt Edit Box once indexing completes and serves /api/query        |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
| 1. Document Ingestion (scripts/ingest_documents.py)                               |
|    Inputs:  PDF, DOCX, MD, TXT, Scanned Image PDFs                                |
|    Process: Two-column PDF de-interleaving, hierarchical section chunking,        |
|             table preservation, figure extraction, full-page snapshot rendering   |
|    Outputs: .kb_store/<kb_id>/chunks.json, extracted_media/*.png, manifest        |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
| 2. Universal Graph & Vector Indexing                                              |
|    - scripts/build_knowledge_graph.py:                                            |
|      * Pass 1A: Heading & section title topic extraction                          |
|      * Pass 1B: Determiner-preposition noun-phrase slots (no verb list required)  |
|      * Pass 1C: Prepositional relation bridges (PART_OF, CONNECTS_TO, USES)       |
|      * Pass 1D: Open quantitative measurement & unit extraction                   |
|      * Pass 1E: Sequential steps, purpose clauses, and conditional rules          |
|      * Optional: --prepare-digest and --agent-ontology JSON merge                 |
|    - scripts/index_vectors.py:                                                    |
|      * Porter-style morphological stem normalization + character n-gram hashing   |
|      * 384-dimensional L2-normalized embeddings in vectors.db and vectors.npy     |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
| 3. Hybrid Query, Grounding Gate & LLM Synthesis                                   |
|    (scripts/query_engine.py + scripts/llm_client.py)                              |
|    - Corpus-calibrated BM25 IDF with out-of-vocabulary (df == 0) smoothing        |
|    - Same-sentence co-occurrence proximity & ToC target-page pointer boosting     |
|    - Fused Score = (0.45 * Vector) + (0.40 * BM25 Lexical) + (0.15 * 2-Hop Graph) |
|    - Grounded LLM / Discourse Answer Synthesis (display_answer)                   |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
| 4. Visual Verification Output (scripts/render_dashboard.py -> dashboard.html)     |
|    Title: Document Knowledge Explorer - {{KB_NAME}}                               |
|    Panels:                                                                        |
|      1. Grounded Answer Summary, Fused Score, Induced Topics, Citation Chips      |
|      2. Source Document Page Viewer with Overlaid Bounding Box                    |
|      3. Extracted Schematics, Diagrams & Tables Carousel (+ / - / Reset / Pan)    |
|      4. Interactive 2-Hop Entity Subgraph (+ / - / Reset, Physics Drag, Inspector)|
+-----------------------------------------------------------------------------------+
```

---

## 3. Functional Requirements

### 3.1 Multi-Format Document Ingestion (`scripts/ingest_documents.py`)
* **Supported Formats:** `.pdf`, `.md`, `.txt`, `.docx`.
* **Two-Column Layout Separation:** Automatically detects two-column PDF page layouts and separates left-column (`x < 48%`) and right-column (`x >= 48%`) text blocks before sorting vertically so sentences and numbered steps never interleave across columns.
* **Hierarchical Chunking:** Splits documents along structural headings (`Chapter`, `Section`, numbered headings) while keeping Markdown and OpenXML specification tables intact inside their parent section chunks.
* **Scanned PDF Fallback:** Detects image-only PDF pages and extracts raster page snapshots (`extracted_media/page_<N>.png`) with fallback text extraction so visual pages remain viewable and citable.
* **Delta Detection:** Compares file SHA-256 hashes against `assets/storage_manifest.json`. Returns `"status": "cached_no_changes"` when all hashes match.

### 3.2 Universal Document-Intrinsic Knowledge Graph (`scripts/build_knowledge_graph.py`)
* **Closed-Class Grammar Foundation:** Uses only closed-class English function words (`GRAMMATICAL_FUNCTION_WORDS`) to segment clauses and clean noun phrases, avoiding domain-specific verb or noun wordlists.
* **Heading Topic Induction:** Extracts core subject and part entities directly from chapter and section headings.
* **Determiner-Bounded Noun Phrase Slots:** Identifies parts, materials, and objects appearing in `(the|a|an|each|both) <Noun Phrase> <Preposition/Punctuation>` grammatical frames across any manual type.
* **Prepositional Relationship Bridges:** Wires directed edges directly from sentence syntax:
  * `<Entity A> of the <Entity B>` -> `PART_OF`
  * `<Entity A> to/into/onto/against the <Entity B>` -> `CONNECTS_TO`
  * `<Entity A> with/using the <Entity B>` -> `USES`
* **Open Measurement Extraction:** Captures numeric values, fractions (`3/4 inch`), ratios (`1:12 scale`), and unit classifiers (`40 gallons`, `15 minutes`, `13.8 VDC`, `85 ft-lbs`) as `SPECIFICATION` nodes (`SPECIFIES`).
* **Agent Ontology Handshake:** Supports `--prepare-digest` (exporting `corpus_digest.json`) and `--agent-ontology` (merging agent-extracted entities and relationships strictly grounded in the uploaded text).

### 3.3 Universal Hybrid Retrieval, ToC Pointer Resolution & LLM Synthesis (`scripts/query_engine.py` & `scripts/llm_client.py`)
* **Zero Hardcoded Synonym Lists:** Uses universal morphological root normalization (`_stem_word`) and character subword n-grams (`3-gram` / `4-gram`) rather than domain-specific synonym dictionaries.
* **Out-of-Vocabulary (`df == 0`) BM25 Smoothing:** Conversational framing terms in a user prompt that do not appear in the uploaded corpus (`df == 0`) receive a small smoothing weight (`0.20` to `0.25`) whenever the query contains in-corpus domain terms (`in_corpus_query_terms`), preventing absent conversational verbs from diluting high-IDF domain vocabulary.
* **Same-Sentence Proximity & Table of Contents Resolution:** Boosts chunks where multiple high-IDF query terms co-occur within the same sentence or section heading, penalizes Table of Contents leader-dot index pages (`..... 42`), and parses ToC page pointers to boost the target instructional pages.
* **Grounded Answer Synthesis (`scripts/llm_client.py`):** Synthesizes a clean, direct `display_answer` from the top cited passages and Knowledge Graph triples using configured remote chat completion APIs, a local Ollama runtime, or universal discourse sentence reflow (`synthesize_grounded_discourse_answer`).
* **Mandatory Abstention Gate:** When `Fused Score < 0.22`, `Lexical Score < 0.20`, or `Term Coverage < 0.25`, the engine sets `"abstained": true` and outputs:
  `I cannot answer this question based on the provided document(s).`

### 3.4 Visual Verification Dashboard (`scripts/render_dashboard.py`, `scripts/serve_dashboard.py` & `assets/dashboard_template.html`)
* **Header Bar:** Displays `Document Knowledge Explorer - {{KB_NAME}}`, Knowledge Base metadata, a Light/Dark theme toggle button (`[Theme: Light]` / `[Theme: Dark]`), and the `AWAITING UPLOAD` / `KB READY` / `GROUNDED` / `ABSTAINED` status badge.
* **Interactive Single-File Upload & Prompt Studio:** Allows uploading a single document directly in the browser (both via the local HTTP server `/api/upload` and standalone `file://` in-browser PDF.js/text indexing), displays live progress stages while building the Knowledge Base, and reveals the **Prompt Edit Box** once ready.
* **Panel 1 (Grounded Answer Summary & Citations):** Shows the query, `Grounding Policy: Self-Contained Uploaded Document Only`, the document's induced topics, the clean grounded answer (`display_answer`), and clickable citation chips.
* **Panel 2 (Source Document Page Viewer):** Displays the rendered page image with a percentage-positioned bounding box highlighting the cited passage.
* **Panel 3 (Extracted Schematics, Diagrams & Tables Carousel):** Interactive figure viewer equipped with `[Prev Figure]`, `[Next Figure]`, **Zoom In (`+`)**, **Zoom Out (`-`)**, **Reset View (`Reset`)**, mouse-wheel zoom (`100%` to `400%`), and click-and-drag panning, sorted by proximity to the primary cited answer page.
* **Panel 4 (Knowledge Graph 2-Hop Entity Subgraph):** Interactive 2D physics layout with repulsion and spring forces, node dragging, viewport panning, `+` / `-` zoom buttons, `Reset` view button, concise node pills, and a bottom `#kg-inspector-panel` displaying full node and relationship details on click.

---

## 4. Storage Layout and Relative Path Standard

All paths persisted in manifest and index files are strictly relative to the project root directory:

* `assets/storage_manifest.json`: Maps each `kb_id` to its relative `store_path` (`.kb_store/<kb_id>`) and file SHA-256 checksums.
* `.kb_store/<kb_id>/chunks.json`: Hierarchical chunks and relative media paths (`extracted_media/...`).
* `.kb_store/<kb_id>/vectors.db` & `vectors.npy`: SQLite metadata table and 384-D float32 embedding matrix.
* `.kb_store/<kb_id>/knowledge_graph.json` & `document_profile.json`: Induced document profile, nodes, and directed edges.
* `dashboard.html`: Standalone HTML verification interface generated in the project root.
