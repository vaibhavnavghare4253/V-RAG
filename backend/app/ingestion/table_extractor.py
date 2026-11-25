from dataclasses import dataclass
from typing import Any, Dict, List
import pymupdf


@dataclass
class ExtractedTable:
    """Represents a structured table extracted from a PDF page."""

    page_number: int
    table_index: int
    bounding_box: Dict[str, float]  # {"x0": ..., "y0": ..., "x1": ..., "y1": ...}
    markdown: str
    rows: List[List[str]]


def _rows_to_markdown(rows: List[List[str]]) -> str:
    if not rows:
        return ""
    cleaned_rows = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in rows]
    header = cleaned_rows[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in cleaned_rows[1:]:
        # Pad or trim row to match header width
        padded = row + [""] * max(0, len(header) - len(row))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")
    return "\n".join(lines)


def extract_tables_from_pdf(pdf_bytes: bytes) -> List[ExtractedTable]:
    """Detect and extract structured tables with bounding boxes from PDF bytes."""
    if not pdf_bytes:
        return []

    extracted: List[ExtractedTable] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page_num, page in enumerate(doc, start=1):
            try:
                finder = page.find_tables()
                tables = finder.tables if finder else []
            except Exception:
                tables = []

            for idx, tbl in enumerate(tables):
                raw_rows = tbl.extract() or []
                if not raw_rows or len(raw_rows) < 2:
                    continue
                cleaned_rows = [
                    [(cell or "").replace("\n", " ").strip() for cell in row]
                    for row in raw_rows
                ]
                md = _rows_to_markdown(cleaned_rows)
                if not md.strip():
                    continue
                x0, y0, x1, y1 = [round(float(v), 2) for v in tbl.bbox]
                extracted.append(
                    ExtractedTable(
                        page_number=page_num,
                        table_index=idx,
                        bounding_box={"x0": x0, "y0": y0, "x1": x1, "y1": y1},
                        markdown=md,
                        rows=cleaned_rows,
                    )
                )
    return extracted

