"""Download the three original files and typeset one source chapter as a short PDF."""

from contextlib import closing
from html import escape
from pathlib import Path
import re
from urllib.request import Request, urlopen

import pypdfium2 as pdfium
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

ROOT = Path(__file__).resolve().parent
NURSERY = "https://www.gutenberg.org/cache/epub/55040/pg55040.txt"
SCAN = ("https://upload.wikimedia.org/wikipedia/commons/1/11/"
        "Through_the_Looking-Glass%2C_and_What_Alice_Found_There_%28IA_throughlookinggl01carr%29.pdf")
SOURCE_FILES = {
    "wonderland.pdf": "https://ftp.gwdg.de/pub/misc/gutenberg/1/11/11-pdf.pdf",
    "looking-glass.txt": "https://www.gutenberg.org/cache/epub/12/pg12.txt",
}


def download(url):
    request = Request(url, headers={"User-Agent": "Group109-GraphRAG/1.0 (academic assignment)"})
    with urlopen(request, timeout=60) as response:
        return response.read()


def make_short_pdf(source, destination):
    normalized = source.replace("\r\n", "\n")
    match = re.search(r"(?ms)^IX\.\s+THE CHESHIRE-CAT\.\s+(.*?)^X\.\s+THE MAD TEA-PARTY\.", normalized)
    if not match:
        raise ValueError("Chapter IX boundaries changed in the source transcription.")
    styles = getSampleStyleSheet()
    body = [
        Paragraph('The Nursery “Alice”', styles["Title"]),
        Paragraph("Lewis Carroll · Chapter IX · The Cheshire-Cat", styles["Heading2"]),
    ]
    for paragraph in re.split(r"\n\s*\n", match[1].strip()):
        if paragraph.strip() == "[Illustration]":
            continue
        clean = " ".join(paragraph.replace("_", "").split())
        body.append(Paragraph(escape(clean), styles["BodyText"]))
    SimpleDocTemplate(str(destination), title="The Nursery Alice, Chapter IX", author="Lewis Carroll").build(body)


def make_image(source, destination):
    with pdfium.PdfDocument(source) as document:
        with closing(document[6]) as page:
            with closing(page.render(scale=3)) as bitmap:
                bitmap.to_pil().save(destination)


if __name__ == "__main__":
    directory = ROOT / "data"
    directory.mkdir(exist_ok=True)
    for name, url in SOURCE_FILES.items():
        (directory / name).write_bytes(download(url))
    make_short_pdf(download(NURSERY).decode("utf-8-sig"), directory / "nursery-alice-chapter-ix.pdf")
    make_image(download(SCAN), directory / "looking-glass-chess.png")
