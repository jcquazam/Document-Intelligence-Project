"""Generate synthetic sample documents in data/samples/.

Every name, reference, address, phone and account number here is invented.
Emails use the reserved example.com domain and phones the fictional 555-01xx range.
"""

import io
import random
from pathlib import Path

import pymupdf
from PIL import Image

SAMPLES_DIR = Path(__file__).parent / "data" / "samples"

DIGITAL = """REIMBURSEMENT REQUEST

Reference ID: REQ-2026-10421
Date: 2026-12-01

Requester Name: Priya Raman
Email: priya.raman@example.com
Phone: +1-202-555-0147
Bank Account Number: 004512367890

Expense Category: Business Travel
Description: Flight and hotel for client workshop

Flight: USD 420.00
Hotel: USD 310.50
Taxi: USD 45.25
Total Amount Claimed: USD 775.75

Approver: Daniel Okafor
"""

SCANNED = """REIMBURSEMENT REQUEST

Reference ID: REQ-2026-10422
Date: 2026-12-03

Requester Name: Marcus Lindqvist
Email: marcus.lindqvist@example.com
Phone: +1-202-555-0163
Bank Account Number: 778801234512

Expense Category: Office Equipment
Description: Monitor and keyboard for remote work

Monitor: USD 289.99
Keyboard: USD 74.50
Total Amount Claimed: USD 364.49

Approver: Hannah Weiss
"""

IMAGE = """REIMBURSEMENT REQUEST

Reference ID: REQ-2026-10423
Date: 2026-12-07

Requester Name: Aiko Tanaka
Email: aiko.tanaka@example.com
Phone: +1-202-555-0189
Bank Account Number: 310245998877

Expense Category: Training
Description: Cloud certification exam fee

Exam Fee: USD 200.00
Study Guide: USD 39.95
Total Amount Claimed: USD 239.95

Approver: Samuel Adeyemi
"""

CONFLICTING = """REIMBURSEMENT REQUEST

Reference ID: REQ-2026-10424
Date: 2026-12-10

Requester Name: Jordan Ellis
Email: jordan.ellis@example.com
Phone: +1-202-555-0112
Bank Account Number: 560019283746

Expense Category: Client Entertainment
Description: Team dinner with client

Total Amount Claimed: USD 1,250.00

Itemised receipts:
  Dinner: USD 640.00
  Beverages: USD 185.00
  Service charge: USD 82.50
Receipt total: USD 907.50

Note: The covering email states the amount to be paid is USD 1,520.00.
"""


# The holder's name and address are deliberately unlabelled, and the deposit
# rows appear twice, as on many real statements.
STATEMENT = """EXAMPLE NATIONAL BANK
Monthly Account Statement

TAYLOR R MORGAN
48 Willow Creek Drive
Fairview, OH 44126

Account Number: 009912348765
Routing Number: 021000021
Statement Period: 2026-11-01 to 2026-11-30
Currency: USD

Account Summary
Opening Balance: 2,500.00
Total Deposits: 3,200.00
Total Withdrawals: 1,475.50
Interest Earned: 1.25
Service Charges: 12.00
Closing Balance: 4,213.75

Deposits and Credits
2026-11-05 Payroll deposit 3,200.00
2026-11-30 Interest earned 1.25

Daily Account Activity
Date Description Debit Credit Balance
2026-11-05 Payroll deposit 3,200.00 5,700.00
2026-11-09 Rent payment 1,200.00 4,500.00
2026-11-18 Grocery store 275.50 4,224.50
2026-11-30 Service charge 12.00 4,212.50
2026-11-30 Interest earned 1.25 4,213.75
"""


def build_pdf(text: str) -> bytes:
    """A one-page digital PDF with a selectable text layer."""
    with pymupdf.open() as document:
        page = document.new_page(width=595, height=842)  # A4
        page.insert_text((56, 72), text, fontname="helv", fontsize=12, lineheight=1.5)
        return document.tobytes(deflate=True, no_new_id=True)


def build_image(text: str, image_format: str = "PNG", dpi: int = 200) -> bytes:
    """The same page as a raster image."""
    with pymupdf.open(stream=build_pdf(text), filetype="pdf") as document:
        png = document[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY).tobytes("png")
    if image_format == "PNG":
        return png
    buffer = io.BytesIO()
    Image.open(io.BytesIO(png)).save(buffer, format=image_format, quality=90)
    return buffer.getvalue()


def build_scanned_pdf(text: str) -> bytes:
    """An image-only PDF with slight skew and speckle, imitating a scan."""
    page_image = Image.open(io.BytesIO(build_image(text)))
    page_image = page_image.rotate(0.6, resample=Image.Resampling.BICUBIC, fillcolor=255)
    rng = random.Random(7)  # fixed seed: the same samples every run
    pixels = page_image.load()
    for _ in range(page_image.width * page_image.height // 500):
        x, y = rng.randrange(page_image.width), rng.randrange(page_image.height)
        pixels[x, y] = rng.randrange(80, 200)
    buffer = io.BytesIO()
    page_image.save(buffer, format="JPEG", quality=80)
    with pymupdf.open() as document:
        page = document.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=buffer.getvalue())
        return document.tobytes(deflate=True, no_new_id=True)


def generate(directory: Path = SAMPLES_DIR) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    samples = {
        "reimbursement_request.pdf": build_pdf(DIGITAL),
        "scanned_reimbursement.pdf": build_scanned_pdf(SCANNED),
        "reimbursement_image.png": build_image(IMAGE),
        "conflicting_amounts.txt": CONFLICTING.encode("utf-8"),
        "bank_statement.pdf": build_pdf(STATEMENT),
    }
    paths = []
    for name, content in samples.items():
        path = directory / name
        path.write_bytes(content)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for sample in generate():
        print(f"{sample}  ({sample.stat().st_size:,} bytes)")
