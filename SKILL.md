---
name: local-doc-kb
description: >-
  Use this skill when the user asks to ingest, index, or build a localized Knowledge
  Base from heterogeneous documents (.pdf, .md, .txt, .docx), or when the user asks
  questions requiring strictly grounded retrieval with exact page and section citations
  and an interactive visual verification dashboard (dashboard.html).
---

# Localized Document Knowledge Base and Visual Q&A Skill (`local-doc-kb`)

## 1. System Mandate and Strict Grounding Policy

Every action executed under the `local-doc-kb` skill is governed by three rules:

1. **Closed-Book Document Grounding:** Every factual statement, parameter, measurement, or procedural instruction output during Q&A must originate **exclusively** from the retrieved text chunks, knowledge graph triples, and extracted visual metadata inside the active `.kb_store/<kb_id>/` index.
2. **No External Extrapolation:** Do not use pre-trained model knowledge, general world knowledge, or outside assumptions to fill gaps, interpolate missing steps, or answer questions not explicitly covered by the ingested document(s).
3. **Mandatory Exact Abstention Protocol:** If `scripts/query_engine.py` returns `"abstained": true`, or if the retrieved context excerpts do not explicitly substantiate the answer to the user's question, respond with the exact text below and nothing else:

```text
I cannot answer this question based on the provided document(s).
```

---

## 2. Bundled Tools and Reference Assets

All file paths below are relative to the project root directory:

### Executable Python Scripts (`scripts/`)
* `scripts/ingest_documents.py`: Multi-format parser (`.pdf`, `.md`, `.txt`, `.docx`), two-column PDF layout de-interleaver, SHA-256 checksum delta detector, embedded figure extractor, full-page snapshot renderer, and hierarchical chunker (`Document -> Chapter -> Section -> Paragraph/Table`).
* `scripts/build_knowledge_graph.py`: Universal document-intrinsic entity, measurement, procedure, and relationship extractor (`COMPONENT`, `PROCEDURE_STEP`, `SPECIFICATION`, `PARAMETER`, `WARNING`, `SECTION`, `FIGURE`), cross-reference resolver (`See Section X.Y on page Z`), and JSON-LD graph builder.
* `scripts/index_vectors.py`: Deterministic 384-dimensional L2-normalized dense embedding generator using universal morphological root normalization and character n-gram subword hashing, writing to `.kb_store/<kb_id>/vectors.db` (SQLite) and `.kb_store/<kb_id>/vectors.npy` (NumPy).
* `scripts/query_engine.py`: Hybrid retrieval engine combining Dense Vector Cosine Similarity, corpus-calibrated BM25 lexical scoring (with out-of-vocabulary `df == 0` smoothing, same-sentence co-occurrence proximity, and Table of Contents target-page boosting), and 2-hop Knowledge Graph expansion with an automated Grounding & Abstention Gate.
* `scripts/llm_client.py`: Grounded LLM and discourse answer synthesizer producing direct, readable step-by-step and explanatory responses from retrieved passages without repetitive inline metadata clutter.
* `scripts/render_dashboard.py`: Standalone HTML5/CSS/JS visual verification artifact generator producing `dashboard.html` (`Document Knowledge Explorer - {{KB_NAME}}`) with `--empty` initial upload state support, page preview thumbnails, bounding-box overlays, zoomable extracted schematics carousel, and interactive 2D subgraph visualization.
* `scripts/serve_dashboard.py`: Local interactive HTTP server (`http://127.0.0.1:8765`) enabling single-file upload (`/api/upload`), real-time Knowledge Base construction progress telemetry (`/api/job/<job_id>`), and live Prompt Edit Box grounded query execution (`/api/query`) directly inside `dashboard.html`.
* `scripts/generate_sample_docs.py`: Utility to generate sample multi-format technical and maintenance documents in `assets/sample_docs/` when building a sample Knowledge Base.

### Configuration and Reference Files (`references/`, `documents/`, and `assets/`)
* `prd.md` and `documents/prd.md`: Product Requirement Document specifying the system architecture, retrieval algorithms, and interactive dashboard design.
* `references/kg_schema.json`: Formal node and directed edge type definitions (`PART_OF`, `CONNECTS_TO`, `USES`, `APPLIES_TO`, `REQUIRES`, `TRIGGERS`, `REFERENCES`, `SPECIFIES`, `DEPICTED_IN`).
* `references/vector_index_config.json`: Chunking thresholds, embedding dimensions, fusion weights, and grounding gate cutoffs.
* `references/query_rubric.md`: Strict grounding verification and citation rules.
* `assets/storage_manifest.json`: Persistent registry of indexed Knowledge Base instances and SHA-256 document digests.
* `assets/dashboard_template.html`: Self-contained HTML/CSS/JS template used by `scripts/render_dashboard.py`.
* `assets/sample_docs/`: Sample document set (`field_transceiver_vx900_manual.pdf`, `infusion_pump_sop_v4.md`, `telemetry_gateway_spec.txt`, `pneumatic_valve_maintenance.docx`) available for building a sample Knowledge Base when the user has not yet provided their own files.

---

## 3. Operational Workflows

### Workflow 0: Bare Skill Invocation & Interactive UI Single-File Upload

Trigger this workflow when the user invokes the `local-doc-kb` skill in an agent harness without specifying an input file or query upfront, or asks to open the UI Dashboard to upload a document interactively.

1. **Build the Initial Empty UI Dashboard:**
   * Run `scripts/render_dashboard.py --empty`:
     ```bash
     python3 scripts/render_dashboard.py --empty --output-html dashboard.html
     ```
2. **Start the Interactive Dashboard Backend Server:**
   * Launch `scripts/serve_dashboard.py` so the browser UI can upload a single file, monitor live KB construction progress, and execute grounded prompts:
     ```bash
     python3 scripts/serve_dashboard.py --port 8765 --output-html dashboard.html
     ```
3. **Guide the User Through the Interactive UI Flow:**
   * Direct the user to open `dashboard.html` (or `http://127.0.0.1:8765`):
     * **Upload a Single File:** The dashboard opens in the `AWAITING UPLOAD` empty state with a single-file dropzone (`.pdf`, `.md`, `.txt`, `.docx`).
     * **Monitor Progress:** While the uploaded file is read and the local grounding Knowledge Base is built (`ingest_documents` -> `build_knowledge_graph` -> `index_vectors`), the UI displays the `"I am working on it"` progress bar and stage telemetry.
     * **Query via the Prompt Edit Box:** Once processing completes, the UI automatically reveals the **Prompt Edit Box**, processes the user's prompt against the KB, and dynamically populates all four dashboard panels (Grounded Answer & Citations, Source Page Viewer with Bounding Box, Zoomable Extracted Schematics Carousel, and 2-Hop Knowledge Graph Subgraph).

---

### Workflow 1: Knowledge Base Initialization and Document Ingestion

Trigger this workflow when the user provides one or more file or directory paths to process into a Knowledge Base (or asks to build a sample Knowledge Base from `assets/sample_docs`).

1. **Verify Input Paths and Knowledge Base Name:**
   * Check whether the user supplied a display name for the Knowledge Base (for example, `"Field Transceiver VX-900"` or `"Infusion Pump Calibration SOP"`).
   * If the user has not provided a name, prompt the user:
     `"Please name this Knowledge Base (e.g., 'Field Transceiver VX-900'):"`
2. **Execute Ingestion and Delta Detection:**
   * Run `scripts/ingest_documents.py`:
     ```bash
     python3 scripts/ingest_documents.py --inputs <path1> [path2 ...] --kb-name "<KB_NAME>"
     ```
   * Inspect the JSON stdout output:
     * If `"status": "cached_no_changes"`, inform the user that all file SHA-256 checksums match `assets/storage_manifest.json` and the cached index is ready for immediate Q&A.
     * If `"status": "ingested"`, note the `kb_id` returned in the JSON payload and proceed to Step 3.
3. **Document Understanding and Self-Contained Knowledge Graph Construction:**
   * Generate the corpus digest to inspect the uploaded document's sections and auto-induced concepts:
     ```bash
     python3 scripts/build_knowledge_graph.py --kb-id "<kb_id>" --prepare-digest
     ```
   * Review `.kb_store/<kb_id>/corpus_digest.json` to understand the uploaded document's parts, items, procedures, measurements, and safety rules strictly from the uploaded text. If additional document-grounded entities or relational triples are identified, save them to `.kb_store/<kb_id>/agent_ontology.json` (`{"nodes": [...], "edges": [...]}`).
   * Build the Knowledge Graph and index dense vectors:
     ```bash
     python3 scripts/build_knowledge_graph.py --kb-id "<kb_id>"
     python3 scripts/index_vectors.py --kb-id "<kb_id>"
     ```
4. **Confirm Readiness:**
   * Confirm to the user:
     `"Knowledge Base '<KB_NAME>' (<kb_id>) is indexed and ready for grounded Q&A."`

---

### Workflow 2: Strictly Grounded Q&A and Visual Dashboard Generation

Trigger this workflow when the user asks a question against an ingested Knowledge Base.

1. **Execute Hybrid Retrieval and Grounding Gate:**
   * Run `scripts/query_engine.py` and save the structured output JSON:
     ```bash
     python3 scripts/query_engine.py \
       --query "<USER_QUESTION>" \
       --kb-id "<kb_id>" \
       --output-json .kb_store/last_query_result.json
     ```
   * If `--kb-id` is omitted and multiple Knowledge Bases exist in `assets/storage_manifest.json`, `query_engine.py` will either auto-select the matching KB or return `"status": "disambiguation_required"` with the list of `available_knowledge_bases`. If disambiguation is required, ask the user which Knowledge Base to query.
2. **Evaluate the Grounding Gate Result:**
   * Inspect `"abstained"` and `"grounding_status"` in `.kb_store/last_query_result.json`:
     * **Case A (`"abstained": true`):**
       Render the abstention state to `dashboard.html` and output the exact mandatory abstention string:
       ```bash
       python3 scripts/render_dashboard.py --query-result-json .kb_store/last_query_result.json --output-html dashboard.html
       ```
       Output to user:
       `I cannot answer this question based on the provided document(s).`
     * **Case B (`"abstained": false`):**
       Generate the interactive visual dashboard:
       ```bash
       python3 scripts/render_dashboard.py --query-result-json .kb_store/last_query_result.json --output-html dashboard.html
       ```
       Present the grounded response (`"display_answer"`) along with the supporting citations (`"citations"`) and reference the generated `dashboard.html` file.
