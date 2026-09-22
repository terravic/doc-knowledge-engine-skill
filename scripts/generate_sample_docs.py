#!/usr/bin/env python3
"""Generate sample multi-format technical and maintenance documents.

Creates four sample documents in assets/sample_docs/ for building a sample
Knowledge Base:
1. field_transceiver_vx900_manual.pdf (multi-page PDF with embedded raster schematics)
2. infusion_pump_sop_v4.md (Markdown device SOP with specification table)
3. telemetry_gateway_spec.txt (Plain text hardware telemetry specification)
4. pneumatic_valve_maintenance.docx (OpenXML Word document with embedded figure and table)
"""

from __future__ import annotations

import argparse
import io
import logging
from pathlib import Path
import sys
import zipfile

from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdf_canvas

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import to_relative_path

DEFAULT_OUTPUT_DIR = Path("assets/sample_docs")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("generate_sample_docs")


def _draw_schematic_png(title: str, subtitle: str, blocks: list[tuple[str, str]]) -> bytes:
    """Create a clean technical schematic diagram as PNG bytes using Pillow."""
    width, height = 640, 240
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Outer frame
    draw.rectangle([8, 8, width - 8, height - 8], outline=(56, 189, 248), width=2)
    draw.rectangle([14, 14, width - 14, 52], fill=(30, 41, 59), outline=(71, 85, 105))
    draw.text((24, 22), title, fill=(248, 250, 252))
    draw.text((380, 24), subtitle, fill=(148, 163, 184))

    # Draw connected schematic blocks
    box_w = 165
    box_h = 95
    start_x = 34
    y0 = 85
    for idx, (head, detail) in enumerate(blocks):
        x0 = start_x + idx * 198
        x1 = x0 + box_w
        y1 = y0 + box_h
        draw.rectangle([x0, y0, x1, y1], fill=(30, 41, 59), outline=(34, 197, 94), width=2)
        draw.text((x0 + 10, y0 + 16), head, fill=(56, 189, 248))
        draw.text((x0 + 10, y0 + 44), detail, fill=(226, 232, 240))
        if idx < len(blocks) - 1:
            arrow_y = y0 + box_h // 2
            draw.line([x1, arrow_y, x1 + 32, arrow_y], fill=(245, 158, 11), width=3)
            draw.polygon(
                [(x1 + 32, arrow_y), (x1 + 22, arrow_y - 6), (x1 + 22, arrow_y + 6)],
                fill=(245, 158, 11),
            )

    draw.text(
        (24, height - 30),
        "HARDWARE REFERENCE // VERIFIED CALIBRATION SCHEMATIC LAYOUT",
        fill=(148, 163, 184),
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_pdf_manual(output_path: Path) -> None:
    """Create multi-page Model VX-900 field manual PDF with embedded diagrams."""
    c = pdf_canvas.Canvas(str(output_path), pagesize=letter)
    width, height = letter

    # Page 1
    c.setFont("Helvetica-Bold", 15)
    c.drawString(50, height - 50, "MODEL VX-900 HF/50MHz FIELD TRANSCEIVER TECHNICAL MANUAL")
    c.setFont("Helvetica", 10)
    c.drawString(50, height - 68, "Document ID: DOC-VX900-MAN-REV3 | Field Engineering Reference")

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height - 100, "Chapter 1: Transceiver Architecture and Power Specifications")
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, height - 120, "Section 1.1: Supply Voltage and Transmitter Output Ratings")
    p1_lines = [
        "The Model VX-900 transceiver requires a regulated 13.8 VDC (+/- 15%) negative-ground power",
        "source capable of supplying 23 Amps continuous current during 100 Watt RF transmission.",
        "Maximum RF power output is 100 Watts on 160m through 6m amateur bands in SSB/CW/FM modes,",
        "and 25 Watts carrier output in AM mode. If supply voltage exceeds 15.8 VDC, the internal",
        "Over-Voltage Protection Crowbar Module triggers Fuse F101 interruption.",
        "See Section 3.4 on page 2 for Repeater Offset and CTCSS configuration prerequisites.",
        "See Section 4.2 on page 2 for Memory Channel 5 storage procedures.",
    ]
    y = height - 140
    c.setFont("Helvetica", 10)
    for line in p1_lines:
        c.drawString(50, y, line)
        y -= 15

    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, y - 12, "Section 1.2: Triple-Conversion Receiver IF Architecture")
    y -= 30
    c.setFont("Helvetica", 10)
    for line in [
        "The receiver subsystem utilizes a triple-conversion superheterodyne topology on HF bands",
        "with a 1st IF at 69.450 MHz, 2nd IF at 450 kHz, and 3rd IF at 24 kHz feeding the 32-bit",
        "floating-point IF DSP noise reducer (DNR). Refer to Figure 1 for the RF-to-DSP signal chain.",
    ]:
        c.drawString(50, y, line)
        y -= 15

    fig1_bytes = _draw_schematic_png(
        "Figure 1: VX-900 Triple-Conversion Receiver & PA Chain",
        "Page 1 Schematic",
        [
            ("1st IF Mixer", "69.450 MHz Roofing"),
            ("32-Bit IF DSP", "24 kHz DNR Filter"),
            ("Final PA Stage", "100W @ 13.8 VDC"),
        ],
    )
    c.drawImage(ImageReader(io.BytesIO(fig1_bytes)), 50, 120, width=480, height=180)
    c.showPage()

    # Page 2
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 50, "Chapter 3 & Chapter 4: Repeater Operation and Memory Channel Storage")

    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, height - 80, "Section 3.4: Repeater Offset and CTCSS Tone Configuration")
    y = height - 100
    c.setFont("Helvetica", 10)
    for line in [
        "Before storing a repeater frequency into memory, configure the standard repeater shift",
        "direction (-RPT or +RPT) via Menu Mode 08-12 (RPT SHIFT) and enable the 88.5 Hz CTCSS",
        "sub-audible encoder tone via Function Menu [TONE]. Standard 29 MHz FM repeater offset is",
        "100 kHz, whereas 50 MHz (6-meter) FM repeater offset is 1.70 MHz.",
    ]:
        c.drawString(50, y, line)
        y -= 15

    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, y - 14, "Section 4.2: Storing Repeater Frequencies into Memory Channel 5")
    y -= 32
    c.setFont("Helvetica", 10)
    for line in [
        "To store an active repeater frequency and CTCSS tone into Memory Channel 5, execute the",
        "following mandatory five-step calibration and storage sequence:",
        "Step 1: Select VFO Mode by pressing the [V/M] key once so 'VFO-A' appears on the LCD.",
        "Step 2: Tune the main VFO dial to the target repeater output frequency (for example, 53.450 MHz)",
        "and verify that the CTCSS tone icon ('TN') and repeater shift icon ('-RPT') are active.",
        "Step 3: Momentarily press the [MW] (Memory Write) key; the memory channel number flashes",
        "in the upper-right register of the display.",
        "Step 4: Within 10 seconds, rotate the [MULTI] function knob to select Memory Channel 05",
        "(displayed as 'M-05').",
        "Step 5: Press and hold the [MW] key for 2.0 seconds until a double confirmation beep sounds.",
        "Memory Channel 5 now retains the receive frequency, transmit shift offset, and CTCSS tone.",
        "Refer to Figure 2 for the Memory Channel 5 Write State Machine.",
    ]:
        c.drawString(50, y, line)
        y -= 15

    fig2_bytes = _draw_schematic_png(
        "Figure 2: Memory Channel 5 Storage Sequence (Section 4.2)",
        "Page 2 Flowchart",
        [
            ("1. VFO-A & Tone", "Set Freq + CTCSS"),
            ("2. Tap [MW] Key", "Rotate MULTI -> M-05"),
            ("3. Hold [MW] 2.0s", "Double Beep Locks Ch5"),
        ],
    )
    c.drawImage(ImageReader(io.BytesIO(fig2_bytes)), 50, 95, width=480, height=180)
    c.showPage()

    # Page 3
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 50, "Chapter 5: Thermal Protection, VSWR Foldback, and Pinout Specifications")
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, height - 82, "Section 5.1: VSWR Protection Foldback and Thermal Cutout")
    y = height - 102
    c.setFont("Helvetica", 10)
    for line in [
        "When antenna Voltage Standing Wave Ratio (VSWR) exceeds 2.0:1, the ALC protection circuit",
        "automatically reduces PA drive current to limit transmit output power to 35 Watts maximum.",
        "If the internal aluminum die-cast chassis heatsink temperature reaches 75 Degrees Celsius,",
        "twin 40mm axial cooling fans switch to High-Speed Mode (4200 RPM). At 90 Degrees Celsius,",
        "the Thermal Cutout Relay inhibits PTT transmission and displays 'HIGH TEMP WARNING'.",
        "See Section 1.1 on page 1 for baseline 100 Watt DC current requirements.",
    ]:
        c.drawString(50, y, line)
        y -= 15

    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, y - 14, "Section 5.2: Rear Panel 6-Pin Mini-DIN RTTY/DATA Connector Pinout")
    y -= 32
    c.setFont("Helvetica", 10)
    for line in [
        "Pin 1 (DATA IN): 10 kOhm impedance, 100 mVrms nominal audio input level.",
        "Pin 2 (GND): Chassis signal ground return.",
        "Pin 3 (PTT): Open-collector ground-to-transmit input (max 16 VDC, 20 mA).",
        "Pin 4 (FSK OUT / DATA OUT 9600): Fixed 9600 bps discriminator output (500 mVrms).",
        "Pin 5 (DATA OUT 1200): De-emphasized 1200 bps AFSK output (300 mVrms).",
        "Pin 6 (SQL): Squelch status open/closed indicator (+5V when squelch is open).",
    ]:
        c.drawString(50, y, line)
        y -= 15

    c.save()
    LOGGER.info("Generated PDF manual: %s", to_relative_path(output_path))


def generate_markdown_sop(output_path: Path) -> None:
    """Create Volumetric Infusion Pump SOP in Markdown."""
    content = """# Standard Operating Procedure: Model VP-900 Volumetric Infusion Pump Calibration

Document Code: SOP-VP900-V4
Department: Biomedical Engineering Maintenance Protocol

## Chapter 1: System Overview and Safety Interlocks

### Section 1.1: Intended Calibration Scope
The Model VP-900 Volumetric Infusion Pump utilizes a linear peristaltic finger mechanism driven by a 24 VDC brushless stepper motor. Preventive maintenance calibration must be executed every 12 months by certified biomedical engineering personnel using a digital flow analyzer and inline pressure manometer.

## Chapter 2: Occlusion Pressure and Ultrasonic Sensor Calibration

### Section 2.1: Downstream Occlusion Pressure Calibration
To calibrate the downstream piezoresistive strain-gauge occlusion sensor:
1. Enter Service Mode by holding `[MENU]` + `[SILENCE]` while powering on the VP-900 unit, then enter Service Access Code `7742`.
2. Prime a test administration set with sterile 0.9% sodium chloride calibration solution at `125 mL/hr`.
3. Close the downstream precision stopcock at `0.0 psi` baseline and zero the ADC register (`REG_OCC_ZERO = 0x04A0`).
4. Verify that the High Occlusion Alarm triggers at `11.5 psi` (`+/- 0.5 psi`, equivalent to `595 mmHg`).
5. Verify that the Low Occlusion Alarm triggers at `5.2 psi` (`+/- 0.4 psi`, equivalent to `269 mmHg`).
6. If downstream line pressure exceeds `14.0 psi`, the Emergency Bolus Relief Clutch automatically reverses the stepper motor by `18 steps` to evacuate line pressure. See Section 3.1 on page 1 for post-alarm KVO behavior.

### Section 2.2: Ultrasonic Air-in-Line (AIL) Detector Thresholds
The dual-channel 2.2 MHz ultrasonic transducer assembly monitors micro-bubbles and single air boluses across the administration tubing channel:

| Parameter Name | Register ID | Nominal Threshold | Tolerance | Alarm Response Action |
|---|---|---|---|---|
| Single Bubble Limit | `AIL_SINGLE_UL` | `50 uL` | `+/- 5 uL` | Immediate Pump Halt + Red Visual Alarm |
| Cumulative 15-Min Air | `AIL_CUMUL_UL` | `150 uL` | `+/- 10 uL` | Immediate Pump Halt + Audio Tone 85 dBA |
| Ultrasonic Drive Freq | `AIL_OSC_MHZ` | `2.20 MHz` | `+/- 0.05 MHz` | Fault Code `E-409` if transducer open |

## Chapter 3: Keep Vein Open (KVO) and Battery Failover

### Section 3.1: KVO (Keep Vein Open) Rate Transition Rules
When the programmed primary Volume To Be Infused (`VTBI`) reaches `0.0 mL`, the Model VP-900 automatically transitions to Keep Vein Open (`KVO`) delivery mode:
* For primary infusion rates greater than or equal to `10.0 mL/hr`, the KVO rate defaults to `3.0 mL/hr`.
* For primary infusion rates below `10.0 mL/hr`, the KVO rate equals `1.0 mL/hr` or the programmed primary rate, whichever is lower.
* Internal lithium-iron-phosphate (`LiFePO4`) backup battery (`12.8 VDC, 4400 mAh`) sustains continuous pumping at `25 mL/hr` for `9.5 hours` following AC mains disconnection.
"""
    output_path.write_text(content, encoding="utf-8")
    LOGGER.info("Generated Markdown SOP: %s", to_relative_path(output_path))


def generate_text_spec(output_path: Path) -> None:
    """Create industrial telemetry gateway specification in plain text."""
    content = """===============================================================================
MODEL TG-400 INDUSTRIAL TELEMETRY GATEWAY HARDWARE SPECIFICATION
Document ID: SPEC-TG400-REV2
Classification: Hardware Engineering Specification
===============================================================================

Chapter 1: Serial Bus Interface and Galvanic Isolation

Section 1.1: RS-485 Modbus RTU Interface Parameters
The Model TG-400 Telemetry Gateway provides dual optically isolated RS-485
half-duplex transceiver ports (Port A and Port B). Default serial communication
parameters are 115200 bps baud rate, 8 data bits, Even parity, and 1 stop bit (8E1).
Switchable 120 Ohm termination resistors are controlled via DIP Switch SW2-1 and SW2-2.
Continuous barrier galvanic isolation is rated at 2500 Vrms for 60 seconds between
field bus terminals and chassis logic ground.

Section 1.2: Hardware Watchdog Timer and Brownout Reset
The supervisory microcontroller monitors system heartbeat pulses on GPIO_14.
If the application firmware fails to strobe the watchdog pin within 1500 ms
(1.5 seconds), the hardware supervisor asserts NRESET for 250 ms and logs
Reset Cause Code 0x7E into non-volatile FRAM bank 0.
Brownout detection trips when the internal 3.3 VDC rail drops below 2.92 VDC.
See Section 1.1 on page 1 for RS-485 port isolation ratings.
"""
    output_path.write_text(content, encoding="utf-8")
    LOGGER.info("Generated plain-text specification: %s", to_relative_path(output_path))


def generate_docx_maintenance(output_path: Path) -> None:
    """Create a valid OpenXML .docx file containing paragraphs, tables, and an embedded PNG."""
    fig_bytes = _draw_schematic_png(
        "Figure 3: Series PV-12 Proportional Solenoid Valve Assembly",
        "DOCX Embedded Schematic",
        [
            ("24V Coil Drive", "24.5 Ohm Winding"),
            ("PTFE Valve Seat", "Max 350 PSIG"),
            ("Helium Leak Port", "< 1e-6 sccs"),
        ],
    )

    content_types_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

    rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

    doc_rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdImg1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image1.png"/>
</Relationships>"""

    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>
    <w:p><w:r><w:t>Series PV-12 Proportional Solenoid Valve Maintenance Manual</w:t></w:r></w:p>
    <w:p><w:r><w:t>Chapter 1: Electrical Coil and Pressure Specifications</w:t></w:r></w:p>
    <w:p><w:r><w:t>Section 1.1: Solenoid Actuator Coil Resistance and Operating Pressure</w:t></w:r></w:p>
    <w:p><w:r><w:t>The Series PV-12 proportional solenoid valve features a nominal coil winding resistance of 24.5 Ohms (+/- 0.8 Ohms) measured at 20 Degrees Celsius. Maximum allowable differential working pressure is 350 PSIG with dry nitrogen or medical-grade oxygen. Excitation PWM carrier frequency must be set to 1200 Hz. Refer to Figure 3 for the internal valve seat schematic.</w:t></w:r></w:p>
    <w:p><w:r><w:t>Section 2.3: Seat Leakage Helium Mass Spectrometer Purge Procedure</w:t></w:r></w:p>
    <w:p><w:r><w:t>Step 1: Evacuate the downstream test manifold to 5.0e-3 Torr using a dry scroll roughing pump. Step 2: Pressurize the upstream PV-12 inlet port with 100 PSIG Helium tracer gas. Step 3: Verify that internal PTFE seat leakage does not exceed 1.0e-6 std cc/sec. If leakage exceeds tolerance, replace the stem seal kit (Part Number PV12-SEAL-09) and torque the bonnet nut to 18.5 Nm. See Section 1.1 on page 1 for coil resistance verification.</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Component</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Specification</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Part Number</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Solenoid Coil Winding</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>24.5 Ohms @ 20C</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>PV12-COIL-24V</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Stem Seal Kit</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>18.5 Nm Bonnet Torque</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>PV12-SEAL-09</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/media/image1.png", fig_bytes)

    LOGGER.info("Generated DOCX maintenance manual: %s", to_relative_path(output_path))


def generate_all(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, str]:
    """Generate all sample dataset files and return a mapping of relative file paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "field_transceiver_vx900_manual.pdf"
    md_path = output_dir / "infusion_pump_sop_v4.md"
    txt_path = output_dir / "telemetry_gateway_spec.txt"
    docx_path = output_dir / "pneumatic_valve_maintenance.docx"

    generate_pdf_manual(pdf_path)
    generate_markdown_sop(md_path)
    generate_text_spec(txt_path)
    generate_docx_maintenance(docx_path)

    return {
        "pdf": to_relative_path(pdf_path),
        "md": to_relative_path(md_path),
        "txt": to_relative_path(txt_path),
        "docx": to_relative_path(docx_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate sample multi-format documents for local-doc-kb."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for sample documents.",
    )
    args = parser.parse_args(argv)
    generate_all(args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
