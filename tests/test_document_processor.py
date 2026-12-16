import hashlib
import io
import shutil

import pymupdf
import pytest
import pytesseract
from PIL import Image

import config
import generate_samples as samples
from services import document_processor as dp
from services.pii_redaction import redact_pii

needs_tesseract = pytest.mark.skipif(
    shutil.which(pytesseract.pytesseract.tesseract_cmd) is None, reason="Tesseract is not installed"
)

BODY = "Reference ID: REQ-TEST-001\nTotal Amount Claimed: USD 123.45\nRequester: Test Person"


def pdf_of(*pages: str, **save_options) -> bytes:
    with pymupdf.open() as document:
        for text in pages:
            page = document.new_page()
            if text:
                page.insert_text((56, 72), text, fontsize=12)
        return document.tobytes(**save_options)


def image_bytes(image: Image.Image, image_format: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def assert_failed(result, code):
    assert result.processing_status == "failed"
    assert result.error_code == code
    assert result.error_message
    assert result.extracted_text == "" and result.character_count == 0


# --- supported formats -----------------------------------------------------

def test_digital_pdf_uses_native_text_without_ocr(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("OCR must not run on a digital page")

    monkeypatch.setattr(pytesseract, "image_to_string", fail)
    result = dp.process_document(samples.build_pdf(samples.DIGITAL), "a.pdf")
    assert result.processing_status == "success"
    assert result.extraction_method == "native_text"
    assert result.page_count == 1 and result.ocr_pages == []
    assert "REQ-2026-10421" in result.extracted_text
    assert "USD 775.75" in result.extracted_text
    assert result.character_count == len(result.extracted_text)
    assert result.processing_time_ms > 0
    assert result.document_id


@needs_tesseract
def test_scanned_pdf_uses_ocr():
    result = dp.process_document(samples.build_scanned_pdf(samples.SCANNED), "a.pdf")
    assert result.processing_status == "success", result.error_message
    assert result.extraction_method == "ocr" and result.ocr_pages == [1]
    assert "REQ-2026-10422" in result.extracted_text
    assert "364.49" in result.extracted_text


@needs_tesseract
def test_mixed_pdf_is_hybrid():
    with pymupdf.open(stream=pdf_of(BODY), filetype="pdf") as document:
        page = document.new_page()
        page.insert_image(page.rect, stream=samples.build_image(samples.IMAGE))
        data = document.tobytes()
    result = dp.process_document(data, "a.pdf")
    assert result.extraction_method == "hybrid"
    assert result.page_count == 2 and result.ocr_pages == [2]
    assert "REQ-TEST-001" in result.extracted_text
    assert "REQ-2026-10423" in result.extracted_text


@needs_tesseract
def test_scan_with_digital_header_is_still_ocred():
    with pymupdf.open(stream=samples.build_scanned_pdf(samples.SCANNED), filetype="pdf") as doc:
        doc[0].insert_text((56, 30), "Received by accounts department on 2026-12-04")
        data = doc.tobytes()
    result = dp.process_document(data, "a.pdf")
    assert result.ocr_pages == [1]
    assert "364.49" in result.extracted_text


@needs_tesseract
@pytest.mark.parametrize(
    "name,image_format", [("a.png", "PNG"), ("a.jpg", "JPEG"), ("a.JPEG", "JPEG")]
)
def test_images(name, image_format):
    result = dp.process_document(samples.build_image(samples.IMAGE, image_format), name)
    assert result.processing_status == "success", result.error_message
    assert result.extraction_method == "ocr" and result.page_count == 1
    assert "REQ-2026-10423" in result.extracted_text
    assert "239.95" in result.extracted_text


@needs_tesseract
def test_transparent_png_keeps_dark_text():
    gray = Image.open(io.BytesIO(samples.build_image(samples.IMAGE)))
    transparent = Image.new("RGBA", gray.size, (0, 0, 0, 0))
    transparent.putalpha(gray.point(lambda value: 255 - value))  # black ink, clear paper
    result = dp.process_document(image_bytes(transparent), "a.png")
    assert "REQ-2026-10423" in result.extracted_text


def test_text_file_with_bom(tmp_path):
    path = tmp_path / "note.txt"
    path.write_bytes("﻿Amount:  ₹ 1,200\r\n".encode("utf-8"))
    result = dp.process_document(path)
    assert result.processing_status == "success"
    assert result.filename == "note.txt" and result.file_type == "txt"
    assert result.extraction_method == "plain_text"
    assert result.extracted_text == "Amount: ₹ 1,200"


@needs_tesseract
def test_generated_samples_all_process(tmp_path):
    paths = samples.generate(tmp_path)
    assert len(paths) == 5
    for path in paths:
        result = dp.process_document(path)
        assert result.processing_status == "success", (path.name, result.error_message)


@needs_tesseract
@pytest.mark.parametrize("data,name,secrets", [
    (samples.build_scanned_pdf(samples.SCANNED), "a.pdf",
     ["Marcus", "Lindqvist", "Hannah", "Weiss", "@example", "555-0163", "778801234512"]),
    (samples.build_image(samples.IMAGE), "a.png",
     ["Aiko", "Tanaka", "Samuel", "Adeyemi", "@example", "555-0189", "310245998877"]),
])
def test_real_ocr_output_is_fully_redacted(data, name, secrets):
    redacted = redact_pii(dp.process_document(data, name).extracted_text).redacted_text
    for secret in secrets:
        assert secret not in redacted, redacted


# --- rejected input --------------------------------------------------------

@pytest.mark.parametrize("name", ["a.pdf", "a.png", "a.jpg", "a.txt"])
def test_empty_file(name):
    assert_failed(dp.process_document(b"", name), "empty_file")


def test_blank_text_file():
    assert_failed(dp.process_document(b" \n\t\n", "a.txt"), "empty_document")


def test_blank_pdf():
    assert_failed(dp.process_document(pdf_of(""), "a.pdf"), "empty_document")


@needs_tesseract
def test_blank_image():
    data = image_bytes(Image.new("L", (600, 400), 255))
    assert_failed(dp.process_document(data, "a.png"), "empty_document")


@pytest.mark.parametrize("name", ["a.docx", "a.gif", "a.exe", "noextension"])
def test_unsupported_format(name):
    assert_failed(dp.process_document(b"data", name), "unsupported_format")


@pytest.mark.parametrize("name", ["a.pdf", "a.png", "a.jpg"])
def test_wrong_signature(name):
    assert_failed(dp.process_document(b"not really this type", name), "invalid_content")


@pytest.mark.parametrize(
    "name,data",
    [
        ("a.pdf", b"%PDF-1.7\n garbage garbage"),
        ("a.png", b"\x89PNG\r\n\x1a\n" + b"garbage" * 10),
        ("a.jpg", b"\xff\xd8\xff" + b"garbage" * 10),
        ("a.txt", b"text\x00with binary"),
    ],
)
def test_corrupted(name, data):
    assert_failed(dp.process_document(data, name), "corrupted_file")


def test_truncated_jpeg():
    data = samples.build_image(samples.IMAGE, "JPEG")
    assert_failed(dp.process_document(data[: len(data) // 2], "a.jpg"), "corrupted_file")


def test_invalid_utf8():
    assert_failed(dp.process_document(b"caf\xe9", "a.txt"), "invalid_encoding")


def test_password_protected_pdf():
    data = pdf_of(
        BODY, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner"
    )
    assert_failed(dp.process_document(data, "a.pdf"), "password_protected")


def test_page_limit():
    assert dp.process_document(pdf_of(*[BODY] * 5), "a.pdf").page_count == 5
    assert_failed(dp.process_document(pdf_of(*[BODY] * 6), "a.pdf"), "too_many_pages")


@pytest.mark.parametrize("as_path", [True, False])
def test_size_limit(tmp_path, as_path):
    at_limit = b"a" * dp.MAX_FILE_SIZE
    for data, ok in [(at_limit, True), (at_limit + b"a", False)]:
        if as_path:
            (tmp_path / "big.txt").write_bytes(data)
            result = dp.process_document(tmp_path / "big.txt")
        else:
            result = dp.process_document(data, "big.txt")
        if ok:
            assert result.processing_status == "success"
        else:
            assert_failed(result, "file_too_large")


def test_huge_image_dimensions(monkeypatch):
    monkeypatch.setattr(dp, "MAX_IMAGE_PIXELS", 100)
    data = image_bytes(Image.new("L", (20, 20), 255))
    assert_failed(dp.process_document(data, "a.png"), "image_too_large")


def test_missing_file(tmp_path):
    assert_failed(dp.process_document(tmp_path / "gone.pdf"), "file_not_found")


def test_validate_file():
    assert dp.validate_file(pdf_of(BODY), "a.pdf") == "pdf"
    with pytest.raises(dp.DocumentError) as error:
        dp.validate_file(b"x", "a.zip")
    assert error.value.code == "unsupported_format"
    with pytest.raises(ValueError):
        dp.validate_file(b"x")


# --- OCR failures ----------------------------------------------------------

@pytest.mark.parametrize(
    "raised,code",
    [
        (RuntimeError("Tesseract process timeout"), "ocr_timeout"),
        (pytesseract.TesseractError(1, "boom"), "ocr_failed"),
        (pytesseract.TesseractNotFoundError(), "ocr_unavailable"),
    ],
)
def test_ocr_errors(monkeypatch, raised, code):
    def fail(*args, **kwargs):
        assert kwargs["timeout"] == dp.OCR_TIMEOUT_SECONDS
        raise raised

    monkeypatch.setattr(pytesseract, "image_to_string", fail)
    data = image_bytes(Image.new("L", (50, 50), 255))
    assert_failed(dp.process_document(data, "a.png"), code)


@needs_tesseract
def test_real_ocr_timeout(monkeypatch):
    monkeypatch.setattr(dp, "OCR_TIMEOUT_SECONDS", 0.001)
    result = dp.process_document(samples.build_image(samples.IMAGE), "a.png")
    assert_failed(result, "ocr_timeout")


def test_tesseract_location(monkeypatch, tmp_path):
    local = tmp_path / "tesseract"
    monkeypatch.setattr(config, "LOCAL_TESSERACT", local)
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    assert config.find_tesseract() == "tesseract"
    local.write_text("")
    assert config.find_tesseract() == str(local)
    monkeypatch.setenv("TESSERACT_CMD", "/custom/tesseract")
    assert config.find_tesseract() == "/custom/tesseract"


# --- checksum and normalisation --------------------------------------------

def test_checksum_consistency(tmp_path):
    data = samples.build_pdf(samples.DIGITAL)
    path = tmp_path / "a.pdf"
    path.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    assert dp.calculate_checksum(data) == expected
    assert dp.calculate_checksum(path) == expected

    first, second = dp.process_document(path), dp.process_document(data, "renamed.pdf")
    assert first.checksum == second.checksum == expected
    assert first.document_id != second.document_id
    assert dp.calculate_checksum(data + b" ") != expected


def test_normalize_text():
    raw = "  Total:  USD   10² \r\n\r\n\r\n\r\noﬃce​ ID\x07 A-1  "
    assert dp.normalize_text(raw) == "Total: USD 10²\n\noffice ID A-1"
