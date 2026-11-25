import abc
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional


class BaseOCREngine(abc.ABC):
    """Abstract OCR engine for scanned PDF pages or image regions."""

    @abc.abstractmethod
    def extract_text(self, image_bytes: bytes) -> str:
        """Run OCR on PNG/JPEG image bytes and return extracted text."""
        pass


class TesseractCLIOCREngine(BaseOCREngine):
    """Runs local `tesseract` CLI binary if installed on PATH."""

    def extract_text(self, image_bytes: bytes) -> str:
        if not image_bytes:
            return ""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
            tmp.write(image_bytes)
            tmp.flush()
            try:
                proc = subprocess.run(
                    ["tesseract", tmp.name, "stdout", "--psm", "6"],
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=False,
                )
                return (proc.stdout or "").strip()
            except Exception:
                return ""


class NoOpOCREngine(BaseOCREngine):
    """Graceful fallback when no local OCR binary is installed."""

    def extract_text(self, image_bytes: bytes) -> str:
        return ""


def get_ocr_engine() -> BaseOCREngine:
    """Return an available OCR engine (Tesseract CLI if present, else NoOp)."""
    if shutil.which("tesseract"):
        return TesseractCLIOCREngine()
    return NoOpOCREngine()

