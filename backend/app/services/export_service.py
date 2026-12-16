"""SHA-256 signed JSON and PDF exports, plus the sign-off digest.

Urdu text is shaped with Pillow + raqm (Noto Nastaliq Urdu) and placed in the PDF as an image, because ReportLab cannot
shape Nastaʿlīq. Every PDF carries the content SHA-256 and the sign-off status in its footer.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend.app.agents.revenue_math import format_area
from backend.app.schemas.document import Document
from backend.app.services.storage_service import canonical_json, sha256_hex

FONT_PATH = Path(__file__).resolve().parents[3] / "ml_pipeline" / "assets" / "fonts" / "NotoNastaliqUrdu-Variable.ttf"
AMBER = (255, 214, 120)
RED = (245, 170, 170)
HEADERS = {
    "khewat_no": "نمبر کھیوٹ",
    "khatooni_no": "نمبر کھتونی",
    "owner_details": "نام مالک",
    "share_fraction": "حصہ",
    "land_area": "رقبہ",
}


def signoff_digest(doc: Document, image_hashes: dict[str, str], clerk_name: str, signed_at: str) -> str:
    payload = {
        "document_id": doc.id,
        "record": doc.record.model_dump(mode="json") if doc.record else None,
        "audit": doc.audit.model_dump(mode="json") if doc.audit else None,
        "images": image_hashes,
        "clerk_name": clerk_name,
        "signed_at": signed_at,
    }
    return sha256_hex(canonical_json(payload))


def export_json(doc: Document, image_hashes: dict[str, str], audit_log: list[dict[str, Any]]) -> tuple[bytes, str]:
    payload = {"document": doc.model_dump(mode="json"), "image_sha256": image_hashes, "audit_log": audit_log}
    digest = sha256_hex(canonical_json(payload))
    body = canonical_json({"payload": payload, "sha256": digest})
    return body, digest


def _font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(str(FONT_PATH), size, layout_engine=ImageFont.Layout.RAQM)
    except OSError:
        return ImageFont.load_default(size)


def render_table_image(doc: Document, width: int = 1600) -> Image.Image:
    rows = doc.record.rows if doc.record else []
    fields = list(HEADERS)
    widths = [0.12, 0.12, 0.44, 0.14, 0.18]  # right-to-left
    row_h, pad = 90, 14
    img = Image.new("RGB", (width, row_h * (len(rows) + 1) + 2), "white")
    draw = ImageDraw.Draw(img)

    def cell_x(i: int) -> tuple[int, int]:
        right = width - int(sum(widths[:i]) * width)
        return right - int(widths[i] * width), right

    for r in range(len(rows) + 1):
        y0 = r * row_h
        for i, field in enumerate(fields):
            x0, x1 = cell_x(i)
            if r == 0:
                fill, text = (230, 230, 230), HEADERS[field]
            else:
                row = rows[r - 1]
                value = format_area(row.land_area) if field == "land_area" else str(getattr(row, field))
                pending = field in row.reconstructed_flags and field not in row.verified_fields
                fill = (
                    RED
                    if field in row.illegible_fields and field not in row.verified_fields
                    else (AMBER if pending else "white")
                )
                text = value
            draw.rectangle([x0, y0, x1, y0 + row_h], fill=fill, outline="black", width=2)
            _draw_fitted(draw, text, (x0 + pad, x1 - pad), y0 + row_h // 2)
    return img


def render_khasra_image(doc: Document, width: int = 1600) -> Image.Image | None:
    """The khasra lines as a table (khewat, khasra, area), totals in bold rows; ``None`` when there are none."""
    lines = doc.record.khasra_lines if doc.record else []
    if not lines:
        return None
    headers = (("khewat_no", "Khewat"), ("khasra_no", "Khasra no."), ("area", "Area K-M-S"))
    widths = [0.2, 0.4, 0.4]  # right-to-left
    row_h, pad = 70, 14
    img = Image.new("RGB", (width, row_h * (len(lines) + 1) + 2), "white")
    draw = ImageDraw.Draw(img)
    for r in range(len(lines) + 1):
        y0 = r * row_h
        for i, (field, title) in enumerate(headers):
            right = width - int(sum(widths[:i]) * width)
            x0, x1 = right - int(widths[i] * width), right
            if r == 0:
                fill, text = (230, 230, 230), title
            else:
                ln = lines[r - 1]
                if field == "area":
                    text = format_area(ln.area)
                elif field == "khasra_no":
                    text = "Total" if ln.is_total else ln.khasra_no
                else:
                    text = ln.khewat_no
                pending = field in ln.reconstructed_flags and field not in ln.verified_fields
                unread = field in ln.illegible_fields and field not in ln.verified_fields
                fill = RED if unread else (AMBER if pending else ((240, 240, 240) if ln.is_total else "white"))
            draw.rectangle(
                [x0, y0, x1, y0 + row_h], fill=fill, outline="black", width=4 if r and lines[r - 1].is_total else 2
            )
            _draw_fitted(draw, text, (x0 + pad, x1 - pad), y0 + row_h // 2, size=26)
    return img


def _is_rtl(text: str) -> bool:
    return any("؀" <= ch <= "ۿ" or "ݐ" <= ch <= "ݿ" for ch in text)


def _draw_fitted(draw: ImageDraw.ImageDraw, text: str, x_range: tuple[int, int], y_mid: int, size: int = 30) -> None:
    style = {"direction": "rtl", "language": "ur"} if _is_rtl(text) else {"direction": "ltr"}
    font = _font(size)
    while size > 12 and draw.textlength(text, font=font, **style) > x_range[1] - x_range[0]:
        size -= 2
        font = _font(size)
    draw.text((x_range[1], y_mid), text, font=font, fill="black", anchor="rm", **style)


def export_pdf(doc: Document, overlay_png: bytes | None, content_sha: str) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=A4)
    pw, ph = A4
    margin = 36
    signed = doc.signoff is not None
    footer = f"Miras-AI | document {doc.id} | content SHA-256 {content_sha} | " + (
        f"signed off by {doc.signoff.clerk_name} at {doc.signoff.signed_at.isoformat()} "
        f"(sign-off SHA-256 {doc.signoff.sha256})"
        if signed
        else "NOT SIGNED OFF - DRAFT"
    )

    def page(image: Image.Image | None, title: str) -> None:
        pdf.setFont("Helvetica-Bold", 13)
        pdf.drawString(margin, ph - margin, title)
        if image is not None:
            max_w, max_h = pw - 2 * margin, ph - 3 * margin - 30
            scale = min(max_w / image.width, max_h / image.height)
            w, h = image.width * scale, image.height * scale
            pdf.drawImage(ImageReader(image), margin, ph - margin - 18 - h, w, h)
        pdf.setFont("Helvetica", 6)
        for i, chunk in enumerate(_wrap(footer, 150)):
            pdf.drawString(margin, margin - 8 - i * 8 + 16, chunk)
        if not signed:
            pdf.saveState()
            pdf.setFont("Helvetica-Bold", 60)
            pdf.setFillGray(0.85)
            pdf.translate(pw / 2, ph / 2)
            pdf.rotate(45)
            pdf.drawCentredString(0, 0, "DRAFT")
            pdf.restoreState()
        pdf.showPage()

    overlay = Image.open(io.BytesIO(overlay_png)).convert("RGB") if overlay_png else None
    page(overlay, f"{doc.filename} - restored page (amber = AI-reconstructed, red = manual entry)")
    page(render_table_image(doc), "Extracted Jamabandi rows")
    khasra = render_khasra_image(doc)
    if khasra is not None:
        page(khasra, "Khasra lines and areas (shaded = holding total)")
    if doc.audit:
        lines = [f"Audit status: {doc.audit.status.upper()} (LLM review: {'yes' if doc.audit.llm_used else 'no'})"]
        lines += [f"[{c.status.upper()}] {c.name}: {c.message}" for c in doc.audit.checks]
        if doc.audit.notes:
            lines += ["", "Notes: " + " ".join(doc.audit.notes)]
        if doc.audit.llm_notes:
            lines += ["", "Auditor notes (LLM, advisory): " + doc.audit.llm_notes]
        pdf.setFont("Helvetica-Bold", 13)
        pdf.drawString(margin, ph - margin, "Legal & arithmetic audit")
        pdf.setFont("Helvetica", 9)
        y = ph - margin - 24
        for line in lines:
            for chunk in _wrap(line, 110):
                pdf.drawString(margin, y, chunk.encode("latin-1", "replace").decode("latin-1"))
                y -= 13
        pdf.showPage()
    pdf.save()
    return buf.getvalue()


def _wrap(text: str, width: int) -> list[str]:
    return [text[i : i + width] for i in range(0, len(text), width)] or [""]


def png_bytes(array: np.ndarray) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", array)
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()
