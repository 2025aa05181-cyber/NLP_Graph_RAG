"""Page-aware parsing, bundled English OCR, and deterministic overlapping windows."""

from bisect import bisect_right
from contextlib import closing
from functools import lru_cache
from io import BytesIO
import re
from pathlib import Path
from threading import Lock

import pypdfium2 as pdfium
from PIL import Image, ImageOps
from rapidocr_onnxruntime import RapidOCR

SUPPORTED = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}
OCR_LOCK = Lock()
PDF_LOCK = Lock()


@lru_cache(maxsize=1)
def ocr_engine():
    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)


def recognize(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((2200, 2200))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    with OCR_LOCK:
        result, _ = ocr_engine()(buffer.getvalue())
    return "\n".join(line for _, line, confidence in result or [] if confidence >= .55)


def read_pages(filename, data):
    suffix = Path(filename).suffix.lower()
    if suffix == ".txt":
        try:
            return [data.decode("utf-8-sig")]
        except UnicodeDecodeError as exc:
            raise ValueError("Save plain text as UTF-8 and upload it again.") from exc
    if suffix in {".png", ".jpg", ".jpeg"}:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"PNG", "JPEG"}:
                raise ValueError("The file contents must be PNG or JPEG.")
            return [recognize(image)]
    if suffix != ".pdf":
        raise ValueError("Supported formats are PDF, UTF-8 TXT, PNG, and JPEG.")
    pages = []
    # PDFium calls are serialized because the underlying library is not thread-safe.
    with PDF_LOCK:
        with pdfium.PdfDocument(data) as document:
            for page in document:
                with closing(page):
                    with closing(page.get_textpage()) as text_page:
                        text = text_page.get_text_bounded()
                    if len(re.findall(r"\w+", text)) < 12:
                        scale = min(2.4, 2200 / max(page.get_size()))
                        with closing(page.render(scale=scale)) as bitmap:
                            text = recognize(bitmap.to_pil()) or text
                    pages.append(text)
    return pages


def chunks(filename, pages):
    # Keep source pagination while stripping Gutenberg header/footer and licence text from retrieval.
    parts = []
    offsets = []
    for page_number, page in enumerate(pages, 1):
        page = re.sub(r"(?<=\w)-\n(?=[a-z])", "", page)
        offsets.append(sum(len(part) + 1 for part in parts))
        parts.append(page)
    text = "\n".join(parts)
    start = re.search(r"(?im)^\*\*\* START OF (?:THIS |THE )?PROJECT GUTENBERG.*?\*\*\*", text, re.S)
    end = re.search(r"(?im)^\*\*\* END OF (?:THIS |THE )?PROJECT GUTENBERG.*?\*\*\*", text, re.S)
    lo = start.end() if start else 0
    hi = end.start() if end else len(text)
    words = list(re.compile(r"\S+").finditer(text, lo, hi))
    if not words:
        raise ValueError("No searchable text was found. Try a clearer scan or a text-bearing PDF.")
    is_pdf = Path(filename).suffix.lower() == ".pdf"
    is_image = Path(filename).suffix.lower() in {".png", ".jpg", ".jpeg"}
    size, overlap = (150, 25) if is_image else (220, 40)
    output = []
    index = 0
    while index < len(words):
        stop = min(index + size, len(words))
        if stop < len(words):
            for candidate in range(stop, stop - 28, -1):
                if re.search(r'[.!?][”"\'\)]*$', words[candidate - 1].group()):
                    stop = candidate
                    break
        lower, upper = words[index].start(), words[stop - 1].end()
        if is_pdf:
            first, last = bisect_right(offsets, lower), bisect_right(offsets, upper - 1)
            location = f"p. {first}" if first == last else f"pp. {first}–{last}"
        elif is_image:
            location = "image OCR"
        else:
            location = f"words {index + 1}–{stop}"
        output.append({"location": location, "text": " ".join(word.group() for word in words[index:stop])})
        if stop == len(words):
            break
        index = stop - overlap
    return output
