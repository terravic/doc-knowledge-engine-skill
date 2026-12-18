"""Unit Tests for Ingestion, Chunking, Vector Indexing, Graph Extraction, and Edge Cases."""

from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
import numpy as np
from reportlab.pdfgen import canvas

from scripts.index_vectors import compute_embedding
from scripts.ingest_documents import (
    compute_sha256,
    ingest_documents,
    slugify_kb_id,
    split_into_hierarchical_blocks,
)


def test_slugify_and_sha256(tmp_path: Path) -> None:
    assert slugify_kb_id("Field Transceiver VX-900 Manual!") == "field_transceiver_vx_900_manual"
    f = tmp_path / "sample.txt"
    f.write_text("deterministic content", encoding="utf-8")
    digest1 = compute_sha256(f)
    digest2 = compute_sha256(f)
    assert len(digest1) == 64
    assert digest1 == digest2


def test_hierarchical_block_splitting() -> None:
    sample = (
        "Chapter 2: Calibration\n"
        "Section 2.1: Pressure Check\n"
        "Step 1: Verify 11.5 psi alarm threshold.\n"
        "Section 2.2: Flow Sensor\n"
        "| Col1 | Col2 |\n"
        "| ValA | ValB |\n"
    )
    blocks, last_chap, last_sec = split_into_hierarchical_blocks(sample, page_number=1)
    assert len(blocks) == 2
    assert blocks[0]["chapter"] == "Chapter 2: Calibration"
    assert blocks[0]["section"] == "Section 2.1: Pressure Check"
    assert blocks[1]["section"] == "Section 2.2: Flow Sensor"
    assert len(blocks[1]["table_lines"]) == 2
    assert last_chap == "Chapter 2: Calibration"
    assert last_sec == "Section 2.2: Flow Sensor"


def test_embedding_normalization_and_determinism() -> None:
    v1 = compute_embedding("Store repeater frequency into Memory Channel 5", dim=384)
    v2 = compute_embedding("Store repeater frequency into Memory Channel 5", dim=384)
    v3 = compute_embedding("Ultrasonic air-in-line bubble sensor 50 uL", dim=384)
    assert v1.shape == (384,)
    assert np.allclose(v1, v2)
    assert np.isclose(np.linalg.norm(v1), 1.0, atol=1e-5)
    # Related query should have much higher cosine similarity than unrelated text
    q_vec = compute_embedding("How to store frequency in Memory Channel 5?", dim=384)
    assert float(q_vec @ v1) > float(q_vec @ v3)


def test_edge_cases_missing_unsupported_and_corrupted_inputs(tmp_path: Path) -> None:
    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"

    # 1. Missing input file -> exit code 2 (FILE_NOT_FOUND)
    code, res = ingest_documents(
        input_paths=[tmp_path / "does_not_exist.pdf"],
        kb_name="Missing Test",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code == 2
    assert res["error_code"] == "FILE_NOT_FOUND"

    # 2. Unsupported extension -> exit code 3 (UNSUPPORTED_FORMAT)
    bad_ext = tmp_path / "archive.bin"
    bad_ext.write_bytes(b"binary_payload")
    code, res = ingest_documents(
        input_paths=[bad_ext],
        kb_name="Unsupported Test",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code == 3
    assert res["error_code"] == "UNSUPPORTED_FORMAT"

    # 3. Zero-byte corrupted file -> exit code 4 (CORRUPTED_DOCUMENT)
    zero_file = tmp_path / "empty.pdf"
    zero_file.write_bytes(b"")
    code, res = ingest_documents(
        input_paths=[zero_file],
        kb_name="Corrupted Test",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code == 4
    assert res["error_code"] == "CORRUPTED_DOCUMENT"


def test_scanned_pdf_ocr_fallback(tmp_path: Path) -> None:
    """Verify that a PDF page with no text layer triggers the OCR fallback pipeline."""
    scanned_pdf = tmp_path / "scanned_schematic.pdf"
    c = canvas.Canvas(str(scanned_pdf))
    c.rect(40, 40, 200, 200, stroke=1, fill=0)
    c.showPage()
    c.save()

    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"
    code, res = ingest_documents(
        input_paths=[scanned_pdf],
        kb_name="Scanned Schematic KB",
        kb_id="scanned_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code == 0
    assert res["chunk_count"] >= 1

    # Verify chunk recorded ocr_fallback extraction method
    import json

    chunks_data = json.loads((store_dir / "scanned_kb" / "chunks.json").read_text(encoding="utf-8"))
    assert chunks_data["chunks"][0]["extraction_method"] == "ocr_fallback"


def test_generic_knowledge_graph_on_automotive_service_manual(tmp_path: Path) -> None:
    """Verify syntactic slot-grammar induction on unique vehicle/device components and methods."""
    import json
    from scripts.build_knowledge_graph import build_knowledge_graph

    car_manual = tmp_path / "model_gt_automotive_service_manual.md"
    car_manual.write_text(
        "# Model GT-800 Automotive Powertrain, Steering, and RF Telemetry Service Manual\n\n"
        "## Chapter 1: Steering Linkage, Transaxle Synchromesh, and Thermal Routing\n\n"
        "### Section 1.1: Pitman Arm, Synchromesh Sleeve, and Octovalve Calibration\n"
        "The Octovalve distributes coolant across the cabin and battery loops up to 2400 psi. "
        "Before alignment, inspect the Pitman Arm of the Steering Rack and torque the castle nut "
        "to 85 ft-lbs. The Synchromesh Sleeve engages the 3rd-gear dog teeth during upshifts. "
        "In the roof pod, the Waveguide Diplexer isolates 77 GHz radar signals. "
        "To perform Idle Air Volume Relearn, hold the throttle closed for 10 seconds. "
        "During Zero-Point Yaw Calibration, keep the vehicle on a level surface. "
        "If coolant temperature exceeds 195 Degrees Celsius, the powertrain controller "
        "activates Limp-Home Torque Derating and logs P0300.\n"
        "Step 1: Bleed the Brake Master Cylinder using DOT-4 fluid at 35 psi.\n"
        "Step 2: Torque the Pitman Arm pinch bolt to 65 Nm.\n",
        encoding="utf-8",
    )

    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"
    code, _ = ingest_documents(
        input_paths=[car_manual],
        kb_name="Apex Automotive Service Manual",
        kb_id="car_service_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code == 0

    kg_code, kg_summary = build_knowledge_graph(kb_id="car_service_kb", store_dir=store_dir)
    assert kg_code == 0
    assert kg_summary["induced_concept_count"] >= 5
    assert kg_summary["discovered_method_count"] >= 1

    kg_data = json.loads((store_dir / "car_service_kb" / "knowledge_graph.json").read_text(encoding="utf-8"))
    node_labels = {n["label"].lower() for n in kg_data["nodes"]}

    # Verify unique non-dictionary components ("Pitman Arm", "Synchromesh Sleeve", "Octovalve", "Waveguide Diplexer")
    assert any("pitman arm" in lbl for lbl in node_labels)
    assert any("synchromesh sleeve" in lbl for lbl in node_labels)
    assert any("octovalve" in lbl for lbl in node_labels)
    assert any("waveguide diplexer" in lbl for lbl in node_labels)

    # Verify unique vehicle methods ("Idle Air Volume Relearn", "Zero-Point Yaw Calibration")
    assert any("idle air volume relearn" in lbl for lbl in node_labels)
    assert any("zero-point yaw calibration" in lbl for lbl in node_labels)

    # Verify specifications and diagnostic code P0300
    assert "85 ft-lbs" in node_labels
    assert "2400 psi" in node_labels
    assert "p0300" in node_labels


def test_universal_knowledge_graph_on_dollhouse_and_water_heater_manuals(tmp_path: Path) -> None:
    """Verify self-contained Knowledge Graph induction, grounded Q&A, and UI dashboard on non-electronic manuals."""
    import json
    from scripts.build_knowledge_graph import build_knowledge_graph
    from scripts.index_vectors import index_vectors
    from scripts.query_engine import execute_query
    from scripts.render_dashboard import render_dashboard

    dollhouse_manual = tmp_path / "victorian_dollhouse_assembly_manual.md"
    dollhouse_manual.write_text(
        "# Victorian Dollhouse 1:12 Scale Kit Assembly Manual\n\n"
        "## Chapter 1: Roof Framing, Dormer Gable, and Cedar Shingles\n\n"
        "### Section 1.1: Attaching the Dormer Gable and Cedar Shingles\n"
        "To assemble the attic roof, glue the Dormer Gable to the Roof Panel B using Wood Adhesive. "
        "Before tiling, soak the Cedar Shingles in warm water for 15 minutes at 1:12 scale. "
        "Step 1: Slot Tab A into the Porch Balustrade until flush.\n"
        "Step 2: Clamp the Dormer Gable to the Roof Panel B for 30 minutes.\n"
        "Do not apply cyanoacrylate glue to the clear acrylic window panes.\n",
        encoding="utf-8",
    )

    water_heater_manual = tmp_path / "water_heater_installation_guide.md"
    water_heater_manual.write_text(
        "# Residential 40-Gallon Water Heater Installation Guide\n\n"
        "## Chapter 1: Plumbing Connections, Dip Tube, and Relief Valve\n\n"
        "### Section 1.2: Dielectric Unions, Cold Water Dip Tube, and Anode Rod\n"
        "Thread the Dielectric Union onto the Cold Water Dip Tube using PTFE Thread Tape. "
        "The Magnesium Anode Rod protects the glass-lined tank up to 150 psi and 40 gallons capacity. "
        "Step 1: Connect the Temperature Relief Discharge Pipe to the floor drain.\n"
        "Do not energize the upper heating element unless the tank is completely filled with water.\n",
        encoding="utf-8",
    )

    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"
    code, _ = ingest_documents(
        input_paths=[dollhouse_manual, water_heater_manual],
        kb_name="Home & Craft Manuals",
        kb_id="home_craft_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code == 0

    idx_code, _ = index_vectors(kb_id="home_craft_kb", store_dir=store_dir)
    assert idx_code == 0

    kg_code, kg_summary = build_knowledge_graph(kb_id="home_craft_kb", store_dir=store_dir)
    assert kg_code == 0

    kg_data = json.loads((store_dir / "home_craft_kb" / "knowledge_graph.json").read_text(encoding="utf-8"))
    node_labels = {n["label"].lower() for n in kg_data["nodes"]}

    # Verify Dollhouse entities & specs extracted without any domain dictionary
    assert any("dormer gable" in lbl for lbl in node_labels)
    assert any("cedar shingles" in lbl for lbl in node_labels)
    assert "15 minutes" in node_labels

    # Verify Water Heater entities & specs extracted without any domain dictionary
    assert any("dielectric union" in lbl for lbl in node_labels)
    assert any("cold water dip tube" in lbl for lbl in node_labels)
    assert "40 gallons" in node_labels

    # Verify Grounded Query & Dashboard rendering for the Dollhouse manual
    q_code, q_res = execute_query(
        query="How do I attach the Dormer Gable to Roof Panel B and prepare the Cedar Shingles?",
        kb_id="home_craft_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert q_code == 0
    assert q_res["abstained"] is False
    assert "Dormer Gable" in q_res["answer"]
    assert len(q_res.get("corpus_topics", [])) >= 2

    dash_path = tmp_path / "dollhouse_dashboard.html"
    d_code, _ = render_dashboard(q_res, output_html_path=dash_path, store_dir=store_dir)
    assert d_code == 0
    dash_html = dash_path.read_text(encoding="utf-8")
    assert "Self-Contained Uploaded Document Only" in dash_html
    assert "How do I attach the Dormer Gable" in dash_html


def test_render_dashboard_xss_and_placeholder_breakout(tmp_path: Path) -> None:
    """Verify </script> breakout and chained {{DASHBOARD_JSON_PAYLOAD}} expansion are blocked."""
    import json
    import re
    from scripts.render_dashboard import render_dashboard

    store_dir = tmp_path / ".kb_store"
    (store_dir / "xss_kb").mkdir(parents=True)
    payload = {
        "kb_id": "xss_kb",
        "kb_name": 'Manual "{{DASHBOARD_JSON_PAYLOAD}}" <script>alert(0)</script>',
        "query_id": "q_xss_1",
        "query": "Test {{DASHBOARD_JSON_PAYLOAD}} query",
        "answer": "<img src=x onerror=alert(1)> </script><script>alert(2)</script>",
        "abstained": False,
        "top_score": 0.91,
        "citations": [],
        "figures": [],
        "subgraph": {"nodes": [], "edges": []},
    }
    out_html = tmp_path / "xss_dashboard.html"
    code, summary = render_dashboard(payload, output_html_path=out_html, store_dir=store_dir)
    assert code == 0
    assert summary["status"] == "dashboard_rendered"

    html_text = out_html.read_text(encoding="utf-8")
    assert "</script><script>alert(2)</script>" not in html_text
    assert "<img src=x onerror=alert(1)>" not in html_text

    # Placeholder inside user_query must stay literal (not expanded into raw JSON inside the HTML div)
    assert "Test {{DASHBOARD_JSON_PAYLOAD}} query" in html_text

    # Embedded JSON script block must parse cleanly back to the exact original strings
    match = re.search(
        r'<script id="dashboard-payload" type="application/json">\s*(.*?)\s*</script>',
        html_text,
        re.DOTALL,
    )
    assert match is not None
    parsed = json.loads(match.group(1))
    assert parsed["query"] == payload["query"]
    assert parsed["answer"] == payload["answer"]


def test_image_to_data_uri_blocks_arbitrary_file_read_and_kb_traversal(tmp_path: Path) -> None:
    """Verify _image_to_data_uri only serves verified images inside kb_dir/media and kb_id/query_id traversal fails closed."""
    from PIL import Image
    from scripts.build_knowledge_graph import build_knowledge_graph
    from scripts.index_vectors import index_vectors
    from scripts.query_engine import execute_query
    from scripts.render_dashboard import _image_to_data_uri, render_dashboard

    store_dir = tmp_path / ".kb_store"
    media_dir = store_dir / "legit_kb" / "media"
    media_dir.mkdir(parents=True)

    # Create secret non-image file and valid PNG outside store_dir
    secret_file = tmp_path / "secret_token.txt"
    secret_file.write_text("TOP_SECRET_CREDENTIAL", encoding="utf-8")
    outside_png = tmp_path / "outside.png"
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(outside_png, format="PNG")

    # Legitimate PNG inside media_dir
    legit_png = media_dir / "page_valid_p1.png"
    Image.new("RGB", (8, 8), color=(40, 50, 60)).save(legit_png, format="PNG")

    # Fake PNG (wrong magic bytes) and escaping symlink inside media_dir
    fake_png = media_dir / "fake.png"
    fake_png.write_text("not a png image", encoding="utf-8")
    escape_link = media_dir / "escape.png"
    symlink_created = False
    try:
        escape_link.symlink_to(outside_png)
        symlink_created = True
    except OSError:
        pass

    assert _image_to_data_uri(str(secret_file), store_dir=store_dir, kb_id="legit_kb") == ""
    assert _image_to_data_uri(str(outside_png), store_dir=store_dir, kb_id="legit_kb") == ""
    assert _image_to_data_uri("../outside.png", store_dir=store_dir, kb_id="legit_kb") == ""
    assert _image_to_data_uri("media/fake.png", store_dir=store_dir, kb_id="legit_kb") == ""
    if symlink_created:
        assert _image_to_data_uri("media/escape.png", store_dir=store_dir, kb_id="legit_kb") == ""
    assert _image_to_data_uri("media/page_valid_p1.png", store_dir=store_dir, kb_id="../escape") == ""
    assert _image_to_data_uri("media/page_valid_p1.png", store_dir=store_dir, kb_id="legit_kb").startswith(
        "data:image/png;base64,"
    )

    # Path traversal via kb_id or query_id must fail closed across all pipeline stages
    sample_doc = tmp_path / "doc.txt"
    sample_doc.write_text("Section 1.1: Valve spec is 42 psi.", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"

    ing_code, ing_res = ingest_documents(
        input_paths=[sample_doc],
        kb_name="Traversal Test",
        kb_id="../escaped_out",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert ing_code == 2 and ing_res["error_code"] == "INVALID_KB_ID"
    assert not (tmp_path / "escaped_out").exists()

    kg_code, kg_res = build_knowledge_graph(kb_id="../escaped_out", store_dir=store_dir)
    assert kg_code == 2 and kg_res["error_code"] == "INVALID_KB_ID"

    vec_code, vec_res = index_vectors(kb_id="../escaped_out", store_dir=store_dir)
    assert vec_code == 2 and vec_res["error_code"] == "INVALID_KB_ID"

    q_code, q_res = execute_query(
        query="valve spec", kb_id="../escaped_out", store_dir=store_dir, manifest_path=manifest_path
    )
    assert q_code == 2 and q_res["error_code"] == "INVALID_KB_ID"

    r_code, r_res = render_dashboard(
        {"kb_id": "../escaped_out", "query_id": "q1", "query": "x", "answer": "y"},
        output_html_path=tmp_path / "out.html",
        store_dir=store_dir,
    )
    assert r_code == 2 and r_res["error_code"] == "INVALID_KB_ID"

    r_code2, r_res2 = render_dashboard(
        {"kb_id": "legit_kb", "query_id": "../../escaped", "query": "x", "answer": "y"},
        output_html_path=tmp_path / "out2.html",
        store_dir=store_dir,
    )
    assert r_code2 == 2 and r_res2["error_code"] == "INVALID_QUERY_ID"


def test_llm_client_scheme_validation_bool_parsing_and_loopback_proxy_bypass(
    monkeypatch,
) -> None:
    """Verify file:// URL rejection, strict bool parsing, and loopback proxy bypass in llm_client."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import json
    import threading
    import pytest
    from scripts.llm_client import (
        _call_local_ollama,
        _call_remote_chat_api,
        generate_grounded_llm_answer,
        parse_bool,
    )

    with pytest.raises(ValueError):
        _call_remote_chat_api("hi", api_key="k", api_url="file:///etc/passwd")
    with pytest.raises(ValueError):
        _call_local_ollama("hi", host="file:///etc/passwd")

    assert parse_bool("false") is False
    assert parse_bool("0") is False
    assert parse_bool("true") is True
    with pytest.raises(ValueError):
        parse_bool("maybe")

    # Start a local fake Ollama server and verify loopback bypasses a broken ambient HTTP_PROXY
    calls: list[str] = []

    class FakeOllamaHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            calls.append(self.path)
            raw = json.dumps({"models": [{"name": "test-model"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            calls.append(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            raw = json.dumps({"response": "LOCAL_OLLAMA_OK"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")

        # String "false" must disable Ollama without calling the mock server
        sample_cit = [{"doc_name": "a.txt", "section": "S1", "page_number": 1, "text": "Set torque to 45 Nm."}]
        ans_disabled = generate_grounded_llm_answer(
            "What is the torque?",
            sample_cit,
            llm_config={"use_ollama": "false", "ollama_host": f"http://127.0.0.1:{port}"},
        )
        assert ans_disabled != "LOCAL_OLLAMA_OK"
        assert calls == []

        # Enabled loopback Ollama must succeed even with dead HTTP_PROXY
        ans_enabled = generate_grounded_llm_answer(
            "What is the torque?",
            sample_cit,
            llm_config={"use_ollama": True, "ollama_host": f"http://127.0.0.1:{port}"},
        )
        assert ans_enabled == "LOCAL_OLLAMA_OK"
        assert "/api/generate" in calls
    finally:
        srv.shutdown()
        srv.server_close()


def test_duplicate_basename_and_same_stem_hashing_and_vector_indexing(tmp_path: Path) -> None:
    """Verify same-basename and same-stem files produce distinct keys/chunk_ids and detect delta edits."""
    import json
    from scripts.index_vectors import index_vectors

    docs_root = tmp_path / "docs"
    (docs_root / "dir1").mkdir(parents=True)
    (docs_root / "dir2").mkdir(parents=True)
    f1 = docs_root / "dir1" / "manual.txt"
    f2 = docs_root / "dir2" / "manual.txt"
    f3 = docs_root / "guide.md"
    f4 = docs_root / "guide.txt"
    f1.write_text("Section 1.1: Alpha Valve\nAlpha valve pressure is 12 psi.\n", encoding="utf-8")
    f2.write_text("Section 1.1: Beta Valve\nBeta valve pressure is 24 psi.\n", encoding="utf-8")
    f3.write_text("## Chapter 1: Guide MD\nUse 5 mm hex wrench.\n", encoding="utf-8")
    f4.write_text("Section 1.1: Guide TXT\nUse 8 mm socket wrench.\n", encoding="utf-8")

    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"
    code, res = ingest_documents(
        input_paths=[docs_root],
        kb_name="Collision Test KB",
        kb_id="collision_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code == 0
    assert res["status"] == "ingested"
    assert len(res["file_hashes"]) == 4
    assert "dir1/manual.txt" in res["file_hashes"]
    assert "dir2/manual.txt" in res["file_hashes"]

    chunks_data = json.loads((store_dir / "collision_kb" / "chunks.json").read_text(encoding="utf-8"))
    chunk_ids = [c["chunk_id"] for c in chunks_data["chunks"]]
    page_imgs = [c["page_image_path"] for c in chunks_data["chunks"]]
    assert len(chunk_ids) == len(set(chunk_ids)) == 4
    assert len(set(page_imgs)) == 4

    # index_vectors must succeed with no sqlite3.IntegrityError
    v_code, v_res = index_vectors(kb_id="collision_kb", store_dir=store_dir)
    assert v_code == 0
    assert v_res["vector_count"] == 4

    # Modifying dir1/manual.txt must invalidate delta cache (not return cached_no_changes)
    f1.write_text("Section 1.1: Alpha Valve\nAlpha valve pressure updated to 18 psi.\n", encoding="utf-8")
    code2, res2 = ingest_documents(
        input_paths=[docs_root],
        kb_name="Collision Test KB",
        kb_id="collision_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code2 == 0
    assert res2["status"] == "ingested"


def test_top_k_override_and_invalid_top_k_fail_closed(tmp_path: Path) -> None:
    """Verify explicit top_k overrides vector_index_config.json and top_k <= 0 fails closed."""
    from scripts.build_knowledge_graph import build_knowledge_graph
    from scripts.index_vectors import index_vectors
    from scripts.query_engine import execute_query

    doc = tmp_path / "multi_section.md"
    doc.write_text(
        "# Telemetry Pump Manual\n\n"
        "## Chapter 1: Calibration\n"
        "### Section 1.1: Valve Calibration\n"
        "Set the calibration valve pressure to 15 psi for normal flow.\n"
        "### Section 1.2: Secondary Valve Calibration\n"
        "Verify secondary calibration valve pressure holds at 15 psi.\n"
        "### Section 1.3: Tertiary Valve Calibration\n"
        "Record tertiary calibration valve pressure at 15 psi.\n",
        encoding="utf-8",
    )
    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"
    assert ingest_documents([doc], "TopK KB", kb_id="topk_kb", store_dir=store_dir, manifest_path=manifest_path)[0] == 0
    assert build_knowledge_graph("topk_kb", store_dir=store_dir)[0] == 0
    assert index_vectors("topk_kb", store_dir=store_dir)[0] == 0

    code1, res1 = execute_query(
        query="What is the calibration valve pressure?",
        kb_id="topk_kb",
        top_k=1,
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code1 == 0
    assert res1["abstained"] is False
    assert len(res1["citations"]) == 1

    for bad_k in (0, -1):
        bad_code, bad_res = execute_query(
            query="What is the calibration valve pressure?",
            kb_id="topk_kb",
            top_k=bad_k,
            store_dir=store_dir,
            manifest_path=manifest_path,
        )
        assert bad_code == 2
        assert bad_res["error_code"] == "INVALID_TOP_K"


def test_fail_closed_cli_flags_partial_corruption_and_missing_vectors(tmp_path: Path) -> None:
    """Verify --prepare-digest, --agent-ontology, partial corruption caching, and missing/bad vectors fail closed."""
    from scripts import build_knowledge_graph as bkg
    from scripts.index_vectors import index_vectors
    from scripts.query_engine import execute_query

    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"

    # 1. --prepare-digest on missing KB must exit non-zero (2)
    assert bkg.main(["--kb-id", "does_not_exist", "--store-dir", str(store_dir), "--prepare-digest"]) == 2

    # 2. Partial corruption: bad.pdf must not be persisted into file_hashes or falsely cached
    good_txt = tmp_path / "good.txt"
    good_txt.write_text("Section 1.1: Rotor Spec\nRotor speed is 3600 RPM.\n", encoding="utf-8")
    bad_pdf = tmp_path / "bad.pdf"
    bad_pdf.write_bytes(b"%PDF-corrupted-not-valid")

    code, res = ingest_documents(
        input_paths=[good_txt, bad_pdf],
        kb_name="Partial Corrupt KB",
        kb_id="partial_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code == 0
    assert len(res["corrupted_files"]) == 1
    assert "bad.pdf" not in res["file_hashes"]
    assert "good.txt" in res["file_hashes"]

    # Second run with the same broken file must NOT report cached_no_changes
    code_again, res_again = ingest_documents(
        input_paths=[good_txt, bad_pdf],
        kb_name="Partial Corrupt KB",
        kb_id="partial_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert code_again == 0
    assert res_again["status"] == "ingested"
    assert len(res_again["corrupted_files"]) == 1

    # 3. Missing or invalid --agent-ontology / --domain-profile must fail closed with exit 2
    bad_json = tmp_path / "malformed.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    for kwargs, expected_err in [
        ({"agent_ontology_path": tmp_path / "missing_ont.json"}, "AGENT_ONTOLOGY_NOT_FOUND"),
        ({"agent_ontology_path": bad_json}, "INVALID_AGENT_ONTOLOGY"),
        ({"domain_profile_path": tmp_path / "missing_prof.json"}, "DOMAIN_PROFILE_NOT_FOUND"),
        ({"domain_profile_path": bad_json}, "INVALID_DOMAIN_PROFILE"),
    ]:
        c_kg, r_kg = bkg.build_knowledge_graph(kb_id="partial_kb", store_dir=store_dir, **kwargs)
        assert c_kg == 2
        assert r_kg["error_code"] == expected_err

    # 4. Querying without indexed vectors (or with mismatched/corrupt vectors) must fail closed
    q_missing_code, q_missing_res = execute_query(
        query="What is the rotor speed?",
        kb_id="partial_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert q_missing_code == 2
    assert q_missing_res["error_code"] == "VECTORS_INVALID"

    assert index_vectors(kb_id="partial_kb", store_dir=store_dir)[0] == 0
    # Overwrite vectors.npy with wrong dimension and corrupt vectors.db -> must fail closed
    np.save(str(store_dir / "partial_kb" / "vectors.npy"), np.zeros((1, 16), dtype=np.float32))
    (store_dir / "partial_kb" / "vectors.db").write_bytes(b"corrupt_sqlite_bytes")
    q_bad_code, q_bad_res = execute_query(
        query="What is the rotor speed?",
        kb_id="partial_kb",
        store_dir=store_dir,
        manifest_path=manifest_path,
    )
    assert q_bad_code == 2
    assert q_bad_res["error_code"] == "VECTORS_INVALID"


def test_two_column_pdf_bom_chunking_unicode_and_kg_schema_parity(tmp_path: Path) -> None:
    """Verify two-column PDF de-interleaving, UTF-8 BOM handling, Unicode tokens/slugs, and KG schema parity."""
    import json
    import pypdf
    import pytest
    from reportlab.lib.pagesizes import letter
    from scripts import PROJECT_ROOT
    from scripts.build_knowledge_graph import _slug, build_knowledge_graph
    from scripts.index_vectors import tokenize_terms
    from scripts.ingest_documents import _extract_pdf_page_text

    # 1. Two-column PDF de-interleaving
    two_col_pdf = tmp_path / "two_col.pdf"
    c = canvas.Canvas(str(two_col_pdf), pagesize=letter)
    _, h = letter
    for i in range(1, 5):
        c.drawString(50, h - 80 - i * 20, f"LEFT_COL_LINE_{i}")
        c.drawString(330, h - 80 - i * 20, f"RIGHT_COL_LINE_{i}")
    c.showPage()
    c.save()
    with two_col_pdf.open("rb") as pdf_fh:
        extracted = _extract_pdf_page_text(pypdf.PdfReader(pdf_fh).pages[0])
    assert extracted.index("LEFT_COL_LINE_4") < extracted.index("RIGHT_COL_LINE_1")

    # 2. UTF-8 BOM Markdown heading preservation
    bom_md = tmp_path / "bom_doc.md"
    bom_md.write_bytes(
        b"\xef\xbb\xbf## Chapter 9: BOM Chapter\n"
        b"### Section 9.1: Thermal Valve\n"
        b"Connect the Thermal Valve to the Manifold Pipe using Silicone Sealant.\n"
        b"Step 1: Verify the Thermal Valve opens at 85 C.\n"
        b"WARNING: Do not exceed 120 psi.\n"
    )
    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"
    assert ingest_documents([bom_md], "BOM KB", kb_id="bom_kb", store_dir=store_dir, manifest_path=manifest_path)[0] == 0
    chunks = json.loads((store_dir / "bom_kb" / "chunks.json").read_text(encoding="utf-8"))["chunks"]
    assert chunks[0]["chapter"] == "Chapter 9: BOM Chapter"
    assert "\ufeff" not in chunks[0]["text"]

    # 3. Invalid chunking & embedding boundary parameters raise ValueError
    with pytest.raises(ValueError):
        split_into_hierarchical_blocks("some text", page_number=1, max_chars=0)
    with pytest.raises(ValueError):
        compute_embedding("some text", dim=0)

    # 4. Unicode tokens & non-ASCII slugs do not drop or collide
    toks = tokenize_terms("caf\u00e9 na\u00efve \u65e5\u672c\u8a9e")
    assert "caf\u00e9" in toks
    assert "na\u00efve" in toks
    assert "\u65e5\u672c\u8a9e" in toks
    assert _slug("!!!") != ""
    assert _slug("!!!") != _slug("???")

    # 5. All emitted KG edge types and node types conform to references/kg_schema.json
    assert build_knowledge_graph("bom_kb", store_dir=store_dir)[0] == 0
    schema = json.loads((PROJECT_ROOT / "references" / "kg_schema.json").read_text(encoding="utf-8"))
    kg = json.loads((store_dir / "bom_kb" / "knowledge_graph.json").read_text(encoding="utf-8"))
    node_types = {n["id"]: n["type"] for n in kg["nodes"]}
    for node in kg["nodes"]:
        assert node["type"] in schema["node_types"]
    for edge in kg["links"]:
        rel = edge["relation"]
        assert rel in schema["edge_types"]
        src_t = node_types[edge["source"]]
        dst_t = node_types[edge["target"]]
        assert src_t in schema["edge_types"][rel]["allowed_sources"]
        assert dst_t in schema["edge_types"][rel]["allowed_targets"]


def test_determinism_and_outside_cwd_config_resolution(tmp_path: Path) -> None:
    """Verify 2-hop KG BFS determinism across PYTHONHASHSEED and CWD-independent config resolution."""
    import json
    import os
    import subprocess
    import sys
    from scripts import PROJECT_ROOT

    # 1. Subprocess check with two different PYTHONHASHSEED values
    kg_fixture = {
        "nodes": [
            {"id": f"n{i}", "label": f"valve node {i}", "type": "COMPONENT", "chunk_ids": [f"c{i}"]}
            for i in range(12)
        ],
        "links": [
            {"source": "n0", "target": f"n{i}", "relation": "CONNECTS_TO", "weight": 0.9}
            for i in range(1, 12)
        ],
    }
    probe_code = (
        "import json, sys; "
        f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
        "from scripts.query_engine import expand_2hop_subgraph; "
        f"kg = {json.dumps(kg_fixture)}; "
        "scores, sub = expand_2hop_subgraph(kg, {'valve'}, {'c0'}, max_nodes=6); "
        "print(json.dumps({'scores': sorted(scores.items()), 'nodes': [n['id'] for n in sub['nodes']]}))"
    )
    outputs = []
    for seed in ("1", "42"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(proc.stdout.strip())
    assert outputs[0] == outputs[1]

    # 2. Empty LOCAL_DOC_KB_STORE env var and outside-CWD DEFAULT_VECTOR_CONFIG_PATH resolution
    env_empty = dict(os.environ)
    env_empty["LOCAL_DOC_KB_STORE"] = ""
    env_empty["LOCAL_DOC_KB_MANIFEST"] = ""
    check_code = (
        "import json, sys; "
        f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
        "import scripts; "
        "print(json.dumps({'store': scripts.DEFAULT_STORE_DIR.as_posix(), "
        "'manifest': scripts.DEFAULT_MANIFEST_PATH.as_posix(), "
        "'cfg_exists': scripts.DEFAULT_VECTOR_CONFIG_PATH.exists()}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        cwd=str(tmp_path),
        env=env_empty,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)
    assert info["store"] == ".kb_store"
    assert info["manifest"] == "assets/storage_manifest.json"
    assert info["cfg_exists"] is True


@dataclass
class _ParsedThemeButton:
    attrs: dict[str, str | None]
    svg_count: int = 0
    text_parts: list[str] = field(default_factory=list)


class _ThemeSelectorParser(HTMLParser):
    """Extract #themeSelector attributes, buttons, SVG counts, and visible text."""

    def __init__(self) -> None:
        super().__init__()
        self.in_selector = False
        self.selector_depth = 0
        self.selector_attrs: dict[str, str | None] | None = None
        self.current_button: _ParsedThemeButton | None = None
        self.buttons: list[_ParsedThemeButton] = []
        self.selector_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if not self.in_selector and tag == "div" and attr_map.get("id") == "themeSelector":
            self.in_selector = True
            self.selector_depth = 1
            self.selector_attrs = attr_map
            return
        if not self.in_selector:
            return
        self.selector_depth += 1
        if tag == "button":
            self.current_button = _ParsedThemeButton(attr_map)
        elif tag == "svg" and self.current_button is not None:
            self.current_button.svg_count += 1

    def handle_endtag(self, tag: str) -> None:
        if not self.in_selector:
            return
        if tag == "button" and self.current_button is not None:
            self.buttons.append(self.current_button)
            self.current_button = None
        self.selector_depth -= 1
        if self.selector_depth <= 0:
            self.in_selector = False

    def handle_data(self, data: str) -> None:
        if not self.in_selector:
            return
        stripped = data.strip()
        if stripped:
            self.selector_text.append(stripped)
            if self.current_button is not None:
                self.current_button.text_parts.append(stripped)


def test_dashboard_icon_only_three_way_theme_selector(tmp_path: Path) -> None:
    """Verify dashboard template, committed dashboard.html, and rendered HTML use an icon-only Light/Dark/System selector."""
    import re
    from scripts import PROJECT_ROOT
    from scripts.render_dashboard import render_empty_dashboard

    rendered_empty = tmp_path / "rendered_empty.html"
    code, _ = render_empty_dashboard(output_html_path=rendered_empty, store_dir=tmp_path / ".kb_store")
    assert code == 0

    for html_path in (
        PROJECT_ROOT / "assets" / "dashboard_template.html",
        PROJECT_ROOT / "dashboard.html",
        rendered_empty,
    ):
        html_text = html_path.read_text(encoding="utf-8")

        # Legacy text toggle must be completely removed
        assert "theme-toggle-btn" not in html_text
        assert "theme-label-text" not in html_text
        assert "[Theme:" not in html_text

        # Anti-FOUC script in <head> and live prefers-color-scheme listener
        head_match = re.search(r"<head>(.*?)</head>", html_text, re.DOTALL)
        assert head_match is not None
        head_html = head_match.group(1)
        assert "<script>" in head_html
        assert "local_doc_kb_theme" in head_html
        assert "prefers-color-scheme: dark" in head_html
        assert ':root[data-theme="light"]' in head_html
        assert re.search(r'themeMediaQuery\.addEventListener\(\s*["\']change["\']', html_text) is not None

        # Parse #themeSelector and assert 3 icon-only buttons with zero visible text
        parser = _ThemeSelectorParser()
        parser.feed(html_text)
        assert parser.selector_attrs is not None, f"Missing #themeSelector in {html_path}"
        assert parser.selector_text == [], f"Unexpected visible text in #themeSelector of {html_path}"
        assert parser.selector_attrs.get("role") == "group"
        assert parser.selector_attrs.get("aria-label") == "Color theme"
        assert len(parser.buttons) == 3

        expected = [
            ("themeBtnLight", "light", "Light theme"),
            ("themeBtnDark", "dark", "Dark theme"),
            ("themeBtnSystem", "system", "System theme"),
        ]
        for btn, (btn_id, theme_val, label) in zip(parser.buttons, expected):
            attrs = btn.attrs
            assert attrs.get("id") == btn_id
            assert attrs.get("type") == "button"
            assert attrs.get("data-theme") == theme_val
            assert attrs.get("title") == label
            assert attrs.get("aria-label") == label
            assert attrs.get("aria-pressed") == "false"
            assert "onclick" not in attrs
            assert btn.svg_count == 1
            assert btn.text_parts == []


def test_serve_dashboard_main_cli_startup(tmp_path: Path, monkeypatch, capsys) -> None:
    """Regression test: serve_dashboard.main() must emit listening JSON without NameError."""
    import json
    from scripts import serve_dashboard

    monkeypatch.setattr(serve_dashboard._DashboardHTTPServer, "serve_forever", lambda self: None)
    dash_path = tmp_path / "dashboard.html"
    rc = serve_dashboard.main(
        [
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--output-html",
            str(dash_path),
            "--store-dir",
            str(tmp_path / ".kb_store"),
            "--manifest-path",
            str(tmp_path / "manifest.json"),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "server_listening"
    assert payload["url"].startswith("http://127.0.0.1:")
    assert payload["dashboard_path"] == "dashboard.html"
    assert dash_path.exists()


def test_p1_p2_boundary_parity_and_cross_env_regressions(tmp_path: Path, monkeypatch) -> None:
    """Verify P1/P2 fixes: slug length parity, DOCX/PDF media parity, malformed JSON/profile fail-closed,
    stale vector invalidation, llm_client boundary guards, and serve_dashboard CORS/filename/URL parity."""
    import io
    import json
    import sqlite3
    import zipfile
    import pytest
    from PIL import Image
    from scripts import is_safe_id, load_manifest, slugify_kb_id
    from scripts.build_knowledge_graph import build_knowledge_graph, export_corpus_digest
    from scripts.index_vectors import index_vectors
    from scripts.ingest_documents import _extract_pdf_page_images, parse_docx_document
    from scripts.llm_client import _discover_ollama_model, _validate_http_url, parse_bool
    from scripts.query_engine import execute_query
    from scripts.render_dashboard import _image_to_data_uri, render_dashboard
    from scripts.serve_dashboard import _allowed_cors_origin, _format_base_url, _sanitize_filename

    # 1. slugify_kb_id must always satisfy is_safe_id even for >128-char KB names
    long_name = "Ultra Long Technical Equipment Operation And Maintenance Reference Manual " * 4
    long_slug = slugify_kb_id(long_name)
    assert len(long_slug) <= 128
    assert is_safe_id(long_slug)

    # 2. PDF CMYK image transcodes to valid PNG; corrupt PDF image stream is skipped (not dumped as fake .png)
    cmyk_buf = io.BytesIO()
    Image.new("CMYK", (16, 16), color=(10, 20, 30, 40)).save(cmyk_buf, format="JPEG")

    class _FakeImg:
        def __init__(self, data: bytes) -> None:
            self.data = data

    class _FakePage:
        images = [_FakeImg(cmyk_buf.getvalue()), _FakeImg(b"corrupt_non_image_stream")]

    pdf_media_dir = tmp_path / ".kb_store" / "media_kb" / "media"
    paths, figs = _extract_pdf_page_images(_FakePage(), pdf_media_dir, "docslug", "test.pdf", 1)
    assert len(paths) == 1 and len(figs) == 1
    assert _image_to_data_uri(paths[0], store_dir=tmp_path / ".kb_store", kb_id="media_kb").startswith(
        "data:image/png;base64,"
    )

    # 3. DOCX GIF + colliding media stems transcode to valid PNG with unique IDs and skip non-raster EMF
    gif_buf = io.BytesIO()
    Image.new("RGB", (12, 12), color=(50, 100, 150)).save(gif_buf, format="GIF")
    png_buf = io.BytesIO()
    Image.new("RGB", (12, 12), color=(150, 100, 50)).save(png_buf, format="PNG")
    docx_path = tmp_path / "media_parity.docx"
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>Section 1.1: Valve pressure is 25 psi.</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)
        zf.writestr("word/media/sub1/diagram.gif", gif_buf.getvalue())
        zf.writestr("word/media/sub2/diagram.png", png_buf.getvalue())
        zf.writestr("word/media/vector.emf", b"not_a_raster_image")
    docx_media_dir = tmp_path / ".kb_store" / "docx_kb" / "media"
    _, docx_figs = parse_docx_document(docx_path, docx_media_dir, max_chars=900, overlap_chars=100)
    assert len(docx_figs) == 2
    assert len({f["id"] for f in docx_figs}) == 2
    assert len({f["media_path"] for f in docx_figs}) == 2
    for fig in docx_figs:
        assert _image_to_data_uri(fig["media_path"], store_dir=tmp_path / ".kb_store", kb_id="docx_kb").startswith(
            "data:image/png;base64,"
        )

    # 4. Malformed manifest, chunks.json, domain_profile, and non-finite agent_ontology fail closed
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text('{"knowledge_bases": null}', encoding="utf-8")
    loaded_manifest = load_manifest(bad_manifest)
    assert isinstance(loaded_manifest["knowledge_bases"], dict)

    store_dir = tmp_path / ".kb_store"
    manifest_path = tmp_path / "manifest.json"
    doc = tmp_path / "sample.txt"
    doc.write_text("Section 1.1: Pump Rating\nFlow rate is 10 L/min.\n", encoding="utf-8")
    assert ingest_documents([doc], "Boundary KB", kb_id="bound_kb", store_dir=store_dir, manifest_path=manifest_path)[0] == 0
    assert index_vectors("bound_kb", store_dir=store_dir)[0] == 0

    # Re-ingestion with modified text invalidates stale vectors so query_engine fails closed until re-indexed
    doc.write_text("Section 1.1: Pump Rating\nFlow rate is 20 L/min.\n", encoding="utf-8")
    assert ingest_documents([doc], "Boundary KB", kb_id="bound_kb", store_dir=store_dir, manifest_path=manifest_path)[0] == 0
    q_stale_code, q_stale_res = execute_query("pump flow rate", kb_id="bound_kb", store_dir=store_dir, manifest_path=manifest_path)
    assert q_stale_code == 2 and q_stale_res["error_code"] == "VECTORS_INVALID"

    # Malformed --domain-profile items fail closed without leaving document_profile.json written
    bad_prof = tmp_path / "bad_domain_profile.json"
    bad_prof.write_text(json.dumps({"induced_domain_concepts": [{"label": "MissingNormalized"}]}), encoding="utf-8")
    prof_file = store_dir / "bound_kb" / "document_profile.json"
    prof_file.unlink(missing_ok=True)
    kg_code, kg_res = build_knowledge_graph("bound_kb", store_dir=store_dir, domain_profile_path=bad_prof)
    assert kg_code == 2 and kg_res["error_code"] == "INVALID_DOMAIN_PROFILE"
    assert not prof_file.exists()

    # Invalid --agent-ontology must not leave document_profile.json written on disk
    bad_ont = tmp_path / "bad_ont.json"
    bad_ont.write_text(json.dumps({"nodes": [{"id": "n1"}], "edges": [{"source": "n1", "target": "n2", "weight": "nan"}]}), encoding="utf-8")
    kg_code2, kg_res2 = build_knowledge_graph("bound_kb", store_dir=store_dir, agent_ontology_path=bad_ont)
    assert kg_code2 == 2 and kg_res2["error_code"] == "INVALID_AGENT_ONTOLOGY"
    assert not prof_file.exists()

    # Malformed chunks.json ("chunks": null) fails closed across index_vectors, build_kg, export_digest, query_engine
    bad_kb_dir = store_dir / "bad_chunks_kb"
    bad_kb_dir.mkdir(parents=True)
    (bad_kb_dir / "chunks.json").write_text('{"chunks": null}', encoding="utf-8")
    assert index_vectors("bad_chunks_kb", store_dir=store_dir)[0] == 2
    assert build_knowledge_graph("bad_chunks_kb", store_dir=store_dir)[0] == 2
    assert export_corpus_digest("bad_chunks_kb", store_dir=store_dir)["status"] == "error"

    # Malformed SQLite blob type returns VECTORS_INVALID instead of unhandled TypeError
    bad_db_dir = store_dir / "bound_kb"
    with sqlite3.connect(str(bad_db_dir / "vectors.db")) as conn:
        conn.execute(
            "CREATE TABLE chunk_vectors (row_idx INTEGER, embedding_dim INTEGER, vector_blob BLOB)"
        )
        conn.execute("INSERT INTO chunk_vectors VALUES (0, 384, NULL)")
        conn.commit()
    q_db_code, q_db_res = execute_query("pump flow rate", kb_id="bound_kb", store_dir=store_dir, manifest_path=manifest_path)
    assert q_db_code == 2 and q_db_res["error_code"] == "VECTORS_INVALID"

    # 5. render_dashboard handles "abstained": "false", None collections, and non-finite top_score safely
    r_code, _ = render_dashboard(
        {
            "kb_id": "bound_kb",
            "query_id": "q_nan",
            "query": "test",
            "answer": "ok",
            "abstained": "false",
            "top_score": float("nan"),
            "citations": None,
            "figures": None,
            "subgraph": None,
            "chunk_count": None,
        },
        output_html_path=tmp_path / "safe_nan.html",
        store_dir=store_dir,
    )
    assert r_code == 0
    rendered_html = (tmp_path / "safe_nan.html").read_text(encoding="utf-8")
    assert "GROUNDED" in rendered_html
    assert ": NaN" not in rendered_html

    # 6. llm_client URL port validation, strict parse_bool, and malformed /api/tags JSON guard
    with pytest.raises(ValueError):
        _validate_http_url("http://127.0.0.1:badport")
    with pytest.raises(ValueError):
        parse_bool(["not_a_bool"])
    with pytest.raises(ValueError):
        parse_bool(2)

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return self._body

    for bad_tags in (b"[]", b'{"models": null}', b'{"models": ["not_a_dict"]}'):
        monkeypatch.setattr("scripts.llm_client._open_http", lambda *_a, _b=bad_tags, **_kw: _FakeResp(_b))
        assert _discover_ollama_model("http://127.0.0.1:11434") is None

    # 7. serve_dashboard CORS port 0, Windows path filename sanitization, and 0.0.0.0 client URL
    assert _allowed_cors_origin("http://127.0.0.1:0", 80) is None
    assert _allowed_cors_origin("http://127.0.0.1", 80) == "http://127.0.0.1"
    assert _sanitize_filename(r"C:\Users\alice\Documents\manual.pdf") == "manual.pdf"
    assert _format_base_url("0.0.0.0", 8765) == "http://127.0.0.1:8765"
    assert _format_base_url("::", 8765) == "http://[::1]:8765"



