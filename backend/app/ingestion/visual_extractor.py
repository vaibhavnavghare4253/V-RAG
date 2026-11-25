from dataclasses import dataclass
from typing import Dict, List, Tuple
import pymupdf


@dataclass
class ExtractedVisualAsset:
    """Represents a cropped figure, chart, or diagram region from a PDF page."""

    page_number: int
    asset_index: int
    asset_type: str  # "chart" or "figure"
    bounding_box: Dict[str, float]
    image_bytes: bytes
    nearby_text: str


def _rect_area(rect: pymupdf.Rect) -> float:
    return max(0.0, rect.width) * max(0.0, rect.height)


def _is_meaningful_region(rect: pymupdf.Rect, page_rect: pymupdf.Rect) -> bool:
    """Filter out tiny icons/lines and full-page background rects."""
    if rect.width < 40 or rect.height < 40:
        return False
    page_area = max(1.0, _rect_area(page_rect))
    ratio = _rect_area(rect) / page_area
    return 0.01 <= ratio <= 0.92


def _extract_nearby_caption(page: pymupdf.Page, rect: pymupdf.Rect) -> str:
    """Extract text near a visual region (especially captions directly above or below)."""
    expanded = pymupdf.Rect(
        max(0.0, rect.x0 - 20),
        max(0.0, rect.y0 - 45),
        min(page.rect.width, rect.x1 + 20),
        min(page.rect.height, rect.y1 + 55),
    )
    return (page.get_text("text", clip=expanded) or "").strip()


def extract_visual_assets_from_pdf(
    pdf_bytes: bytes,
    dpi: int = 150,
) -> Tuple[Dict[int, bytes], List[ExtractedVisualAsset]]:
    """Render page previews and extract cropped figures/charts with bounding boxes."""
    if not pdf_bytes:
        return {}, []

    page_renders: Dict[int, bytes] = {}
    assets: List[ExtractedVisualAsset] = []

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page_num, page in enumerate(doc, start=1):
            # Render page thumbnail
            page_pix = page.get_pixmap(dpi=100)
            page_renders[page_num] = page_pix.tobytes("png")

            candidate_rects: List[Tuple[pymupdf.Rect, str]] = []

            # 1. Embedded raster images
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                for r in page.get_image_rects(xref):
                    if _is_meaningful_region(r, page.rect):
                        candidate_rects.append((r, "figure"))

            # 2. Vector-drawn charts/diagrams via drawing clusters
            try:
                drawing_clusters = page.cluster_drawings()
            except Exception:
                drawing_clusters = []

            for cluster_rect in drawing_clusters:
                if _is_meaningful_region(cluster_rect, page.rect):
                    # Avoid duplicating an already-captured raster image
                    overlaps = any(
                        (cluster_rect & existing).get_area() > 0.5 * cluster_rect.get_area()
                        for existing, _ in candidate_rects
                    )
                    if not overlaps:
                        candidate_rects.append((cluster_rect, "chart"))

            # Crop and serialize each detected visual region
            for idx, (rect, default_type) in enumerate(candidate_rects):
                nearby = _extract_nearby_caption(page, rect)
                lowered = nearby.lower()
                asset_type = (
                    "chart"
                    if any(kw in lowered for kw in ("chart", "plot", "graph", "accuracy", "axis", "curve"))
                    else default_type
                )
                pix = page.get_pixmap(clip=rect, dpi=dpi)
                assets.append(
                    ExtractedVisualAsset(
                        page_number=page_num,
                        asset_index=idx,
                        asset_type=asset_type,
                        bounding_box={
                            "x0": round(float(rect.x0), 2),
                            "y0": round(float(rect.y0), 2),
                            "x1": round(float(rect.x1), 2),
                            "y1": round(float(rect.y1), 2),
                        },
                        image_bytes=pix.tobytes("png"),
                        nearby_text=nearby,
                    )
                )

    return page_renders, assets

