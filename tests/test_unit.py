"""Unit Tests for Ingestion, Chunking, Vector Indexing, Graph Extraction, and Edge Cases."""

from __future__ import annotations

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



