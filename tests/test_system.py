"""End-to-End System Tests for Workflow 1 (Ingestion) and Workflow 2 (Grounded Q&A & Dashboard)."""

from __future__ import annotations

from pathlib import Path

from scripts.build_knowledge_graph import build_knowledge_graph
from scripts.generate_sample_docs import generate_all
from scripts.index_vectors import index_vectors
from scripts.ingest_documents import ingest_documents
from scripts.query_engine import MANDATORY_ABSTENTION_MESSAGE, execute_query
from scripts.render_dashboard import render_dashboard


def test_end_to_end_workflows_and_grounding_guardrails(tmp_path: Path) -> None:
    """Execute full ingestion, delta detection, hybrid retrieval, abstention, and HTML dashboard rendering."""
    sample_dir = tmp_path / "sample_docs"
    generate_all(sample_dir)

    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "storage_manifest.json"
    kb_id = "transceiver_and_biomed_kb"
    kb_name = "Model VX-900 and Biomedical Engineering Suite"

    # Workflow 1: Initial Ingestion
    code, ingest_res = ingest_documents(
        input_paths=[sample_dir],
        kb_name=kb_name,
        kb_id=kb_id,
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code == 0
    assert ingest_res["status"] == "ingested"
    assert ingest_res["chunk_count"] >= 6
    assert ingest_res["figure_count"] >= 3

    # Checksum Delta Detection: second run without changes must return cached_no_changes
    code_cached, cached_res = ingest_documents(
        input_paths=[sample_dir],
        kb_name=kb_name,
        kb_id=kb_id,
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code_cached == 0
    assert cached_res["status"] == "cached_no_changes"

    # Build Knowledge Graph & Index Vectors
    kg_code, kg_res = build_knowledge_graph(kb_id=kb_id, store_dir=store_dir)
    assert kg_code == 0
    assert kg_res["node_count"] >= 15
    assert kg_res["edge_count"] >= 15

    vec_code, vec_res = index_vectors(kb_id=kb_id, store_dir=store_dir)
    assert vec_code == 0
    assert vec_res["vector_count"] == ingest_res["chunk_count"]

    # Workflow 2A: Grounded PDF Query (Model VX-900 Memory Channel 5)
    q_code, q_pdf = execute_query(
        query="How do I store a repeater frequency into Memory Channel 5 on the Model VX-900?",
        kb_id=kb_id,
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert q_code == 0
    assert q_pdf["abstained"] is False
    assert q_pdf["grounding_status"] == "GROUNDED"
    assert "Memory Channel 05" in q_pdf["answer"] or "Memory Channel 5" in q_pdf["answer"]
    assert "[Source: field_transceiver_vx900_manual.pdf" in q_pdf["answer"]
    assert any(c["page_number"] == 2 for c in q_pdf["citations"])

    # Render standalone dashboard.html for grounded query
    dashboard_path = tmp_path / "dashboard.html"
    d_code, _ = render_dashboard(
        query_result=q_pdf,
        output_html_path=dashboard_path,
        store_dir=store_dir,
    )
    assert d_code == 0
    assert dashboard_path.exists()
    html_text = dashboard_path.read_text(encoding="utf-8")
    assert "GROUNDED" in html_text
    assert "data:image/png;base64," in html_text
    assert "Section 4.2" in html_text

    # Workflow 2B: Grounded Markdown SOP Query (Model VP-900 Occlusion Alarm)
    _, q_md = execute_query(
        query="What pressure triggers the High Occlusion Alarm on the Model VP-900 infusion pump?",
        kb_id=kb_id,
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert q_md["abstained"] is False
    assert "11.5 psi" in q_md["answer"]
    assert "[Source: infusion_pump_sop_v4.md" in q_md["answer"]

    # Workflow 2C: Grounded TXT Query (Model TG-400 RS-485 & Watchdog)
    _, q_txt = execute_query(
        query="What is the RS-485 baud rate and watchdog timer interval on the Model TG-400?",
        kb_id=kb_id,
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert q_txt["abstained"] is False
    assert "115200 bps" in q_txt["answer"]
    assert "[Source: telemetry_gateway_spec.txt" in q_txt["answer"]

    # Workflow 2D: Grounded DOCX Query (Series PV-12 Solenoid Coil Resistance)
    _, q_docx = execute_query(
        query="What is the nominal coil winding resistance and maximum working pressure of the Series PV-12 solenoid valve?",
        kb_id=kb_id,
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert q_docx["abstained"] is False
    assert "24.5 Ohms" in q_docx["answer"]
    assert "[Source: pneumatic_valve_maintenance.docx" in q_docx["answer"]

    # Workflow 2E: Out-of-Scope Query -> Must Trigger Exact Mandatory Abstention
    _, q_ungrounded = execute_query(
        query="What is the pediatric oral dosage of amoxicillin and orbital period of Saturn?",
        kb_id=kb_id,
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert q_ungrounded["abstained"] is True
    assert q_ungrounded["grounding_status"] == "ABSTAINED"
    assert q_ungrounded["answer"] == MANDATORY_ABSTENTION_MESSAGE


def test_multi_kb_disambiguation(tmp_path: Path) -> None:
    """Verify multi-KB disambiguation when multiple Knowledge Bases are registered."""
    sample_dir = tmp_path / "sample_docs"
    generate_all(sample_dir)
    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"

    # Create KB 1 (Transceiver Manual only)
    ingest_documents(
        input_paths=[sample_dir / "field_transceiver_vx900_manual.pdf"],
        kb_name="Field Transceiver Radio KB",
        kb_id="radio_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    build_knowledge_graph("radio_kb", store_dir=store_dir)
    index_vectors("radio_kb", store_dir=store_dir)

    # Create KB 2 (Infusion Pump SOP only)
    ingest_documents(
        input_paths=[sample_dir / "infusion_pump_sop_v4.md"],
        kb_name="Infusion Pump KB",
        kb_id="pump_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    build_knowledge_graph("pump_kb", store_dir=store_dir)
    index_vectors("pump_kb", store_dir=store_dir)

    # Ambiguous query mentioning neither KB domain -> returns disambiguation_required
    code, disambig = execute_query(
        query="What are the general calibration steps?",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code == 0
    assert disambig["status"] == "disambiguation_required"
    assert len(disambig["available_knowledge_bases"]) == 2

    # Domain-specific query mentioning Transceiver Radio -> auto-disambiguates to radio_kb
    code2, resolved = execute_query(
        query="How do I store a repeater frequency in Memory Channel 5 on the Transceiver Radio?",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code2 == 0
    assert resolved["kb_id"] == "radio_kb"
    assert resolved["abstained"] is False


def test_interactive_empty_dashboard_upload_and_prompt_flow(tmp_path: Path) -> None:
    """Verify empty dashboard creation, single-file PDF upload, progress state, and prompt execution."""
    import base64
    import json
    import threading
    import urllib.request
    from scripts.render_dashboard import render_empty_dashboard
    from scripts.serve_dashboard import create_dashboard_server

    sample_dir = tmp_path / "sample_docs"
    generate_all(sample_dir)
    pdf_file = sample_dir / "field_transceiver_vx900_manual.pdf"

    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"
    empty_dash_path = tmp_path / "dashboard.html"

    # 1. Render initial empty dashboard
    e_code, e_summary = render_empty_dashboard(
        output_html_path=empty_dash_path,
        store_dir=store_dir,
    )
    assert e_code == 0
    assert e_summary["dashboard_mode"] == "empty"
    assert e_summary["grounding_status"] == "AWAITING UPLOAD"
    empty_html = empty_dash_path.read_text(encoding="utf-8")
    assert "Upload a Single Document to Build Your Local Grounding Knowledge Base" in empty_html
    assert "I am working on it" in empty_html
    assert "Prompt Edit Box" in empty_html

    # 2. Start local interactive server on an ephemeral port and test /api/upload -> /api/job -> /api/query
    server = create_dashboard_server(
        host="127.0.0.1",
        port=0,
        store_dir=store_dir,
        manifest_path=manifest_path,
        dashboard_html_path=empty_dash_path,
        start_empty=True,
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    assert f"http://127.0.0.1:{port}" in empty_dash_path.read_text(encoding="utf-8")
    assert "http://127.0.0.1:0" not in empty_dash_path.read_text(encoding="utf-8")
    no_proxy_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # Upload single PDF file via /api/upload
        pdf_b64 = base64.b64encode(pdf_file.read_bytes()).decode("ascii")
        upload_body = json.dumps(
            {
                "filename": "field_transceiver_vx900_manual.pdf",
                "content_base64": pdf_b64,
                "kb_name": "Uploaded Transceiver Manual",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/upload",
            data=upload_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with no_proxy_opener.open(req, timeout=10) as resp:
            assert resp.status == 202
            job_data = json.loads(resp.read().decode("utf-8"))

        job_id = job_data["job_id"]
        assert job_id.startswith("job_")

        # Poll /api/job/<job_id> until completed
        import time

        final_job = job_data
        for _ in range(60):
            with no_proxy_opener.open(f"{base_url}/api/job/{job_id}", timeout=10) as poll_resp:
                final_job = json.loads(poll_resp.read().decode("utf-8"))
            if final_job["status"] in ("completed", "error"):
                break
            time.sleep(0.15)

        assert final_job["status"] == "completed"
        assert final_job["progress"] == 100
        assert final_job["kb_id"] == "uploaded_transceiver_manual"
        ready_payload = final_job["dashboard_payload"]
        assert ready_payload["grounding_status"] == "KB READY"
        assert ready_payload["chunk_count"] >= 2
        assert ready_payload["node_count"] >= 5
        assert ready_payload["edge_count"] >= 1
        assert len(ready_payload["figures"]) >= 1
        assert len(ready_payload["subgraph"]["nodes"]) >= 5
        assert len(ready_payload["subgraph"]["edges"]) >= 1
        assert len(ready_payload["corpus_topics"]) >= 1

        # Submit natural conversational prompt ('save' vs manual's 'store') via /api/query
        query_body = json.dumps(
            {
                "kb_id": final_job["kb_id"],
                "query": "how do I save a frequency to memory?",
            }
        ).encode("utf-8")
        q_req = urllib.request.Request(
            f"{base_url}/api/query",
            data=query_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with no_proxy_opener.open(q_req, timeout=10) as q_resp:
            assert q_resp.status == 200
            q_payload = json.loads(q_resp.read().decode("utf-8"))

        assert q_payload["abstained"] is False
        assert q_payload["grounding_status"] == "GROUNDED"
        assert "Memory Channel" in q_payload["answer"] or "memory" in q_payload["answer"].lower()
        assert q_payload["chunk_count"] >= 2
        assert q_payload["node_count"] >= 5
        assert q_payload["edge_count"] >= 1
        assert len(q_payload["citations"]) >= 1
        assert len(q_payload["figures"]) >= 1
        assert len(q_payload["subgraph"]["nodes"]) >= 5
        assert q_payload["citations"][0]["page_image_uri"].startswith("data:image/png;base64,")
    finally:
        server.shutdown()
        server.server_close()


def test_toc_deranking_target_page_boosting_and_answer_synthesis(tmp_path: Path) -> None:
    """Verify ToC pages are de-ranked while ToC page-number pointers boost the instructional page."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas as pdf_canvas

    pdf_path = tmp_path / "ftx1_manual_with_toc.pdf"
    c = pdf_canvas.Canvas(str(pdf_path), pagesize=letter)
    width, height = letter

    # Page 1: Title page
    c.setFont("Helvetica-Bold", 14)
    c.drawString(72, height - 100, "FTX-1 FIELD TRANSCEIVER OPERATING MANUAL")
    c.setFont("Helvetica", 11)
    c.drawString(72, height - 125, "FIELD COMMUNICATIONS EQUIPMENT DIVISION")
    c.showPage()

    # Page 2: Table of Contents with page-number leaders pointing to Page 4
    c.setFont("Helvetica-Bold", 13)
    c.drawString(72, height - 80, "Table of Contents")
    c.setFont("Helvetica", 11)
    toc_lines = [
        "Front Panel Controls .......................... 3",
        "Using the Memory .............................. 4",
        "Storing a Frequency into Memory ............... 4",
        "Recalling a Memory Channel .................... 5",
        "Memory Channel Scanning ....................... 6",
        "Split Memory Operation ........................ 7",
    ]
    for idx, line in enumerate(toc_lines):
        c.drawString(72, height - 110 - idx * 20, line)
    c.showPage()

    # Page 3: Early feature overview & indicator table page (like Page 5 / Page 12 of FTX-1 manual)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(72, height - 80, "high band and VFO mode indicator")
    c.setFont("Helvetica", 11)
    c.drawString(72, height - 110, "PMG (Primary Memory Group) and MAG (Memory Channel Band Auto Grouping).")
    c.drawString(72, height - 130, "Shows the current operating status of the VFO.")
    c.showPage()

    # Page 4: Actual step-by-step memory storage instructions
    c.setFont("Helvetica-Bold", 13)
    c.drawString(72, height - 80, "Entering into Memory (Storing a Frequency into Memory)")
    c.setFont("Helvetica", 11)
    instr_lines = [
        "Follow these steps to store an operating frequency into a memory channel:",
        "1. Rotate the MAIN Tuning Dial in VFO mode to select the desired frequency.",
        "2. Press and hold the [V/M(MW)] key for 1 second until the memory channel number blinks.",
        "3. Turn the [FUNC] knob to choose the target memory channel (01 to 99).",
        "4. Press and hold the [V/M(MW)] key again for 1 second to write the frequency into memory.",
    ]
    for idx, line in enumerate(instr_lines):
        c.drawString(72, height - 110 - idx * 20, line)
    c.showPage()
    c.save()

    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"

    ingest_documents(
        input_paths=[pdf_path],
        kb_name="FTX-1 Manual KB",
        kb_id="ftx1_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    build_knowledge_graph("ftx1_kb", store_dir=store_dir)
    index_vectors("ftx1_kb", store_dir=store_dir)

    code, payload = execute_query(
        query="how do I add a frequency to memory?",
        kb_id="ftx1_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code == 0
    assert payload["abstained"] is False
    assert len(payload["citations"]) >= 1
    # Top citation must be Page 4 (instructional page), NOT Page 2 (ToC) or Page 3 (PMG/MAG overview)
    assert payload["citations"][0]["page_number"] == 4
    assert "1. Rotate the MAIN Tuning Dial" in payload["display_answer"]
    assert "[V/M(MW)]" in payload["display_answer"]
    assert "[Source:" not in payload["display_answer"]
    assert "Knowledge Graph Grounded Relationships:" not in payload["display_answer"]
    assert "Table of Contents" not in payload["display_answer"]
    # First figure in Panel 3 must come from Page 4 rather than Title/ToC
    assert len(payload["figures"]) >= 1
    assert payload["figures"][0].get("page_number", payload["figures"][0].get("page_num")) == 4

    # Render dashboard and verify clean display answer + Panel 3 zoom/reset controls
    dash_file = tmp_path / "dashboard.html"
    d_code, _ = render_dashboard(query_result=payload, output_html_path=dash_file, store_dir=store_dir)
    assert d_code == 0
    dash_html = dash_file.read_text(encoding="utf-8")
    assert 'id="fig-zoom-in"' in dash_html
    assert 'id="fig-zoom-out"' in dash_html
    assert 'id="fig-reset-view"' in dash_html


def test_universal_zero_synonym_retrieval_across_arbitrary_domains(tmp_path: Path) -> None:
    """Verify zero hardcoded synonym dictionaries exist and arbitrary domain PDFs retrieve accurately."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas as pdf_canvas

    project_root = Path(__file__).resolve().parent.parent
    index_vectors_src = (project_root / "scripts" / "index_vectors.py").read_text(encoding="utf-8")
    template_src = (project_root / "assets" / "dashboard_template.html").read_text(encoding="utf-8")
    assert "SYNONYM_GROUPS" not in index_vectors_src
    assert "synMap" not in template_src

    pdf_path = tmp_path / "barista_pro_espresso_manual.pdf"
    c = pdf_canvas.Canvas(str(pdf_path), pagesize=letter)
    width, height = letter

    # Page 1: Title page
    c.setFont("Helvetica-Bold", 14)
    c.drawString(72, height - 100, "BARISTA PRO ESPRESSO SYSTEM INSTRUCTION BOOKLET")
    c.showPage()

    # Page 2: Table of Contents
    c.setFont("Helvetica-Bold", 13)
    c.drawString(72, height - 80, "Table of Contents")
    c.setFont("Helvetica", 11)
    c.drawString(72, height - 110, "Safety Precautions ............................ 2")
    c.drawString(72, height - 130, "Extraction Brew Temperature Calibration ....... 4")
    c.drawString(72, height - 150, "Descaling Maintenance Cycle ................... 5")
    c.showPage()

    # Page 3: LCD Display Overview
    c.setFont("Helvetica-Bold", 13)
    c.drawString(72, height - 80, "LCD Display Icons")
    c.setFont("Helvetica", 11)
    c.drawString(72, height - 110, "Brew temperature icon illuminates when boiler reaches target heat.")
    c.showPage()

    # Page 4: Detailed calibration steps (uses "adjusting" / "PID controller", user asks "how do I change the brew temperature?")
    c.setFont("Helvetica-Bold", 13)
    c.drawString(72, height - 80, "Extraction Brew Temperature Calibration")
    c.setFont("Helvetica", 11)
    steps = [
        "The PID controller regulates water heat for espresso extraction:",
        "1. Hold the [MENU] button for 3 seconds to enter the temperature setup mode.",
        "2. Rotate the [STEAM] dial to select a brew temperature between 90C and 96C.",
        "3. Press the [SINGLE] button once to save the calibrated brew temperature.",
    ]
    for idx, line in enumerate(steps):
        c.drawString(72, height - 110 - idx * 20, line)
    c.showPage()
    c.save()

    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"

    ingest_documents(
        input_paths=[pdf_path],
        kb_name="Espresso KB",
        kb_id="espresso_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    build_knowledge_graph("espresso_kb", store_dir=store_dir)
    index_vectors("espresso_kb", store_dir=store_dir)

    code, payload = execute_query(
        query="how do I change the brew temperature?",
        kb_id="espresso_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code == 0
    assert payload["abstained"] is False
    assert payload["citations"][0]["page_number"] == 4
    assert "90C and 96C" in payload["display_answer"]
    assert "[Source:" not in payload["display_answer"]


def test_server_cors_post_validation_state_isolation_and_abstention_cleanliness(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify CORS, POST input validation, per-server state isolation, kb_name routing, and abstention cleanliness."""
    import http.client
    import json
    import threading
    import urllib.error
    import urllib.request
    from scripts import serve_dashboard

    # Simulate a broken ambient proxy to verify tests and server flows remain proxy-isolated
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")

    sample_dir = tmp_path / "sample_docs"
    generate_all(sample_dir)
    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"

    ingest_documents(
        input_paths=[sample_dir / "field_transceiver_vx900_manual.pdf"],
        kb_name="Field Transceiver Radio KB",
        kb_id="radio_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    build_knowledge_graph("radio_kb", store_dir=store_dir)
    index_vectors("radio_kb", store_dir=store_dir)

    ingest_documents(
        input_paths=[sample_dir / "infusion_pump_sop_v4.md"],
        kb_name="Infusion Pump KB",
        kb_id="pump_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    build_knowledge_graph("pump_kb", store_dir=store_dir)
    index_vectors("pump_kb", store_dir=store_dir)

    # Verify explicit kb_name is NOT shadowed by global _ACTIVE_STATE pointing at pump_kb
    with serve_dashboard._STATE_LOCK:
        serve_dashboard._ACTIVE_STATE["active_kb_id"] = "pump_kb"
        serve_dashboard._ACTIVE_STATE["active_kb_name"] = "Infusion Pump KB"
    i_code, i_res = serve_dashboard.execute_interactive_query(
        query="How do I store a repeater frequency into Memory Channel 5?",
        kb_id=None,
        kb_name="Field Transceiver Radio KB",
        store_dir=store_dir,
        manifest_path=manifest_path,
        dashboard_html_path=tmp_path / "interactive_radio.html",
    )
    assert i_code == 0
    assert i_res["kb_id"] == "radio_kb"
    assert i_res["abstained"] is False

    # Launch server on ephemeral port=0
    dash_path = tmp_path / "srv_dashboard.html"
    server = serve_dashboard.create_dashboard_server(
        host="127.0.0.1",
        port=0,
        store_dir=store_dir,
        manifest_path=manifest_path,
        dashboard_html_path=dash_path,
        start_empty=True,
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # 1. Server instance state is isolated from module-global _ACTIVE_STATE ("pump_kb")
        with opener.open(f"{base_url}/api/health", timeout=5) as h_resp:
            health = json.loads(h_resp.read().decode("utf-8"))
            assert health["active_kb_id"] is None
            assert h_resp.headers.get("Access-Control-Allow-Origin") is None

        # 2. Same-port loopback Origin reflects exact origin (never '*')
        ok_req = urllib.request.Request(
            f"{base_url}/api/health",
            headers={"Origin": base_url},
            method="GET",
        )
        with opener.open(ok_req, timeout=5) as ok_resp:
            assert ok_resp.headers.get("Access-Control-Allow-Origin") == base_url

        # 3. Cross-origin and malformed-port Origins are rejected with 403 on POST and OPTIONS
        for bad_origin in ("https://evil.example", "http://127.0.0.1:badport", "http://127.0.0.1:99999"):
            bad_post = urllib.request.Request(
                f"{base_url}/api/query",
                data=b'{"query": "test"}',
                headers={"Content-Type": "application/json", "Origin": bad_origin},
                method="POST",
            )
            try:
                opener.open(bad_post, timeout=5)
                raise AssertionError(f"Expected 403 for Origin={bad_origin}")
            except urllib.error.HTTPError as err:
                assert err.code == 403

        # 4. Malformed Content-Length header returns 400 cleanly (no handler thread crash)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/api/query")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", "abc")
        conn.endheaders()
        raw_resp = conn.getresponse()
        assert raw_resp.status == 400
        conn.close()

        # 5. Non-object JSON, SSRF llm_config overrides, bad use_ollama, and traversal kb_id return 400
        invalid_payloads = [
            b"[]",
            json.dumps({"query": "test", "kb_id": "../escape"}).encode("utf-8"),
            json.dumps({"query": "test", "llm_config": {"api_url": "http://127.0.0.1:9"}}).encode("utf-8"),
            json.dumps({"query": "test", "llm_config": {"ollama_host": "file:///etc/passwd"}}).encode("utf-8"),
            json.dumps({"query": "test", "llm_config": {"use_ollama": "invalid_bool"}}).encode("utf-8"),
        ]
        for body_bytes in invalid_payloads:
            bad_req = urllib.request.Request(
                f"{base_url}/api/query",
                data=body_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                opener.open(bad_req, timeout=5)
                raise AssertionError(f"Expected 400 for payload {body_bytes!r}")
            except urllib.error.HTTPError as err:
                assert err.code == 400

        # 6. Abstained query over HTTP must NOT leak citations, figures, or KG subgraph nodes
        abstain_req = urllib.request.Request(
            f"{base_url}/api/query",
            data=json.dumps(
                {
                    "kb_id": "radio_kb",
                    "query": "What is the orbital period of Jupiter and pediatric dosage of amoxicillin?",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(abstain_req, timeout=10) as a_resp:
            assert a_resp.status == 200
            abstain_payload = json.loads(a_resp.read().decode("utf-8"))
        assert abstain_payload["abstained"] is True
        assert abstain_payload["grounding_status"] == "ABSTAINED"
        assert abstain_payload["citations"] == []
        assert abstain_payload["figures"] == []
        assert abstain_payload["subgraph"] == {"nodes": [], "edges": []}
    finally:
        server.shutdown()
        server.server_close()





