"""Document ingestion: validation, native text extraction and OCR."""

import hashlib
import io
import re
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image, ImageOps, UnidentifiedImageError

from config import find_tesseract
from schemas.document_schema import ProcessedDocument

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_PDF_PAGES = 5
MAX_IMAGE_PIXELS = 40_000_000

OCR_TIMEOUT_SECONDS = 30  # per page or image
OCR_DPI = 300
OCR_MAX_SIDE_PX = 3600  # caps rendering of unusually large PDF pages
OCR_LANGUAGE = "eng"

# A page is OCRed if it has visible content but fewer than MIN_NATIVE_CHARS
# letters/digits, or is mostly image and has fewer than MIN_SCAN_PAGE_CHARS
# (a scan carrying only a digital header or stamp).
MIN_NATIVE_CHARS = 30
MIN_SCAN_PAGE_CHARS = 200
SCAN_IMAGE_COVERAGE = 0.5

EXTENSIONS = {".pdf": "pdf", ".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".txt": "txt"}

# PyMuPDF is not thread safe and Streamlit runs sessions in threads.
_PDF_LOCK = threading.Lock()

# Damaged PDFs are reported through our own errors, not MuPDF's stderr output.
pymupdf.TOOLS.mupdf_display_errors(False)

pytesseract.pytesseract.tesseract_cmd = find_tesseract()


class DocumentError(Exception):
    """A document that cannot be processed, with a stable error code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Extraction:
    text: str
    method: str
    page_count: int = 1
    ocr_pages: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_file(source: str | Path | bytes, filename: str | None = None) -> str:
    """Check extension, size and file signature. Returns the file type.

    ``source`` is a path, or the file's bytes (then ``filename`` is required).
    Page limits, encryption and corruption are checked during extraction.
    """
    _, file_type = _load(source, filename)
    return file_type


def _load(source: str | Path | bytes, filename: str | None) -> tuple[bytes, str]:
    if isinstance(source, bytes):
        if not filename:
            raise ValueError("filename is required when passing bytes")
        path = None
    else:
        path = Path(source)
        filename = filename or path.name

    file_type = EXTENSIONS.get(Path(filename).suffix.lower())
    if file_type is None:
        raise DocumentError(
            "unsupported_format",
            f"Unsupported format. Use one of: {', '.join(sorted(EXTENSIONS))}",
        )

    if path is None:
        data = source
    else:
        if not path.is_file():
            raise DocumentError("file_not_found", f"File not found: {path.name}")
        # Read one byte past the limit so oversized files are never fully loaded.
        with path.open("rb") as handle:
            data = handle.read(MAX_FILE_SIZE + 1)

    if not data:
        raise DocumentError("empty_file", "The file is empty.")
    if len(data) > MAX_FILE_SIZE:
        raise DocumentError("file_too_large", "The file is larger than 10 MB.")

    signature_ok = {
        "pdf": b"%PDF-" in data[:1024],
        "png": data.startswith(b"\x89PNG\r\n\x1a\n"),
        "jpeg": data.startswith(b"\xff\xd8\xff"),
        "txt": True,
    }[file_type]
    if not signature_ok:
        raise DocumentError(
            "invalid_content",
            f"The content is not a valid {file_type.upper()} file (corrupted or misnamed).",
        )
    return data, file_type


def calculate_checksum(source: str | Path | bytes) -> str:
    """SHA-256 hex digest of a file path or of raw bytes."""
    if isinstance(source, bytes):
        return hashlib.sha256(source).hexdigest()
    with Path(source).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def normalize_text(text: str) -> str:
    """Tidy whitespace and invisible characters without altering values.

    Deliberately avoids full NFKC folding, which rewrites characters such as
    superscripts and fractions into different numbers.
    """
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = re.sub(r"[ﬀ-ﬆ]", lambda m: unicodedata.normalize("NFKC", m[0]), text)
    text = text.replace("\f", "\n")
    text = "".join(
        char for char in text
        if char in "\n\t" or unicodedata.category(char) not in ("Cc", "Cf")
    )
    lines = (re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _ocr(image: Image.Image) -> str:
    try:
        return pytesseract.image_to_string(
            image, lang=OCR_LANGUAGE, timeout=OCR_TIMEOUT_SECONDS
        )
    except pytesseract.TesseractNotFoundError as error:
        raise DocumentError(
            "ocr_unavailable", "Tesseract is not installed or not on PATH."
        ) from error
    except pytesseract.TesseractError as error:  # subclass of RuntimeError
        raise DocumentError("ocr_failed", f"OCR failed: {error}") from error
    except RuntimeError as error:
        if "timeout" not in str(error).lower():
            raise
        raise DocumentError(
            "ocr_timeout", f"OCR did not finish within {OCR_TIMEOUT_SECONDS} seconds."
        ) from error


def _alnum_count(text: str) -> int:
    return sum(char.isalnum() for char in text)


def _needs_ocr(page: pymupdf.Page, native_text: str) -> bool:
    chars = _alnum_count(native_text)
    if chars >= MIN_SCAN_PAGE_CHARS:
        return False
    images = page.get_image_info()
    if chars < MIN_NATIVE_CHARS:
        # Drawings cover text exported as vector outlines. Blank pages have neither.
        return bool(images) or bool(page.get_drawings())
    area = abs(page.rect)
    covered = sum(abs(pymupdf.Rect(image["bbox"]) & page.rect) for image in images)
    return area > 0 and covered / area >= SCAN_IMAGE_COVERAGE


def _render_page(page: pymupdf.Page) -> Image.Image:
    longest_side = max(page.rect.width, page.rect.height)
    zoom = min(OCR_DPI / 72, OCR_MAX_SIDE_PX / longest_side)
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY)
    return Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)


def extract_pdf_text(data: bytes) -> Extraction:
    """Extract PDF text page by page, using OCR only where native text is missing."""
    with _PDF_LOCK:
        try:
            with pymupdf.open(stream=data, filetype="pdf") as document:
                return _extract_pages(document)
        except DocumentError:
            raise
        except Exception as error:  # MuPDF raises several unrelated types
            raise DocumentError("corrupted_file", "The PDF is corrupted.") from error


def _extract_pages(document: pymupdf.Document) -> Extraction:
    if document.needs_pass:
        raise DocumentError("password_protected", "The PDF is password protected.")
    page_count = document.page_count
    if page_count == 0:
        raise DocumentError("corrupted_file", "The PDF has no readable pages.")
    if page_count > MAX_PDF_PAGES:
        raise DocumentError(
            "too_many_pages",
            f"The PDF has {page_count} pages; the maximum is {MAX_PDF_PAGES}.",
        )

    texts, ocr_pages, native_pages = [], [], 0
    for number, page in enumerate(document, start=1):
        text = page.get_text("text", sort=True)
        if _needs_ocr(page, text):
            ocr_text = _ocr(_render_page(page))
            if _alnum_count(ocr_text) > _alnum_count(text):
                text = ocr_text
                ocr_pages.append(number)
        if number not in ocr_pages and text.strip():
            native_pages += 1
        texts.append(text)

    if ocr_pages:
        method = "hybrid" if native_pages else "ocr"
    else:
        method = "native_text"

    warnings = []
    if document.is_repaired:
        warnings.append("The PDF was damaged and repaired; text may be incomplete.")
    combined = "\n\n".join(texts)
    if warnings and not combined.strip():
        raise DocumentError("corrupted_file", "The PDF is corrupted.")
    return Extraction(combined, method, page_count, ocr_pages, warnings)


def extract_image_text(data: bytes) -> Extraction:
    """OCR a PNG or JPEG image."""
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise DocumentError("image_too_large", "The image dimensions are too large.")
            image.load()
            upright = ImageOps.exif_transpose(image)  # honour phone camera rotation
            if upright.has_transparency_data:
                # Transparent areas would otherwise turn black and hide dark text.
                rgba = upright.convert("RGBA")
                white = Image.new("RGBA", rgba.size, "white")
                upright = Image.alpha_composite(white, rgba)
            prepared = upright.convert("L")
    except Image.DecompressionBombError as error:
        raise DocumentError("image_too_large", "The image dimensions are too large.") from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise DocumentError("corrupted_file", "The image is corrupted.") from error
    return Extraction(_ocr(prepared), "ocr", ocr_pages=[1])


def _extract_plain_text(data: bytes) -> Extraction:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DocumentError("invalid_encoding", "The text file is not valid UTF-8.") from error
    if "\x00" in text:
        raise DocumentError("corrupted_file", "The text file contains binary data.")
    return Extraction(text, "plain_text")


def process_document(
    source: str | Path | bytes, filename: str | None = None
) -> ProcessedDocument:
    """Ingest one document and return its structured metadata.

    Problems with the document are returned as a ``failed`` result, not raised.
    """
    started = time.perf_counter()
    if filename is None:
        if isinstance(source, bytes):
            raise ValueError("filename is required when passing bytes")
        filename = Path(source).name

    metadata = {"document_id": str(uuid.uuid4()), "filename": Path(filename).name}
    try:
        data, file_type = _load(source, filename)
        metadata.update(file_type=file_type, checksum=calculate_checksum(data))
        if file_type == "pdf":
            result = extract_pdf_text(data)
        elif file_type == "txt":
            result = _extract_plain_text(data)
        else:
            result = extract_image_text(data)

        metadata["page_count"] = result.page_count
        text = normalize_text(result.text)
        if not text:
            raise DocumentError("empty_document", "No text was found in the document.")
        metadata.update(
            extraction_method=result.method,
            extracted_text=text,
            character_count=len(text),
            ocr_pages=result.ocr_pages,
            warnings=result.warnings,
            processing_status="success",
        )
    except DocumentError as error:
        metadata.update(
            processing_status="failed",
            error_code=error.code,
            error_message=error.message,
        )

    metadata["processing_time_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return ProcessedDocument(**metadata)
