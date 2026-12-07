"""Check final PDF structure, native objects, and exact screenshot embedding."""
import hashlib
import json
from pathlib import Path
import zipfile
from pypdf import PdfReader
from PIL import Image, ImageChops

here = Path(__file__).resolve().parent
pptx = here / "Final_Project_Nazarov.pptx"
pdf = here.parents[1] / "Final_Project_Nazarov.pdf"
reader = PdfReader(pdf)
assert len(reader.pages) == 12
texts = [page.extract_text() or "" for page in reader.pages]
assert all(len(t) > 60 for t in texts), "PDF should contain searchable text on every page"
assert "93,620%" in texts[-1]
with zipfile.ZipFile(pptx) as package:
    media = {hashlib.sha256(package.read(n)).hexdigest(): n
             for n in package.namelist() if "/media/" in n}
    screenshots = {}
    for filename in ("gallery.png", "results.png", "metrics.png"):
        source = here.parent / "screenshots" / filename
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert digest in media, f"Final original screenshot not embedded: {filename}"
        screenshots[filename] = {"sha256": digest, "pptx_part": media[digest]}
    chart_parts = [n for n in package.namelist() if "/charts/chart" in n and n.endswith(".xml")]
    assert len(chart_parts) == 8
    architecture_png = here / ".build" / "hw1-architecture.png"
    architecture_hash = hashlib.sha256(architecture_png.read_bytes()).hexdigest()
    assert architecture_hash in media, "Exact original HW1 architecture PNG must remain embedded"
    architecture_dimensions = Image.open(architecture_png).size
    assert architecture_dimensions == (3200, 2189)
source_figure = PdfReader(here.parent.parent / "report" / "figures" / "architecture-stages-v5.pdf").pages[0]
figure_stream = source_figure.get_contents().get_data()
embedded_form = reader.pages[3]["/Resources"]["/XObject"]["/HW1Architecture"].get_object()
assert embedded_form.get_data() == figure_stream, "Original HW1 PDF content stream must be preserved byte for byte"
unchanged_pages = []
baseline = here / ".build" / "before-hw1-review"
review = here / ".build" / "pdf-review"
if baseline.is_dir() and review.is_dir():
    for index in range(1, 13):
        if index != 4:
            before = Image.open(baseline / f"page-{index:02d}.png").convert("RGB")
            after = Image.open(review / f"page-{index:02d}.png").convert("RGB")
            assert ImageChops.difference(before, after).getbbox() is None, f"Unexpected render change on slide {index}"
            unchanged_pages.append(index)
result = {
    "slides": 12,
    "pdf_searchable_pages": 12,
    "editable_charts": 8,
    "screenshots": screenshots,
    "hw1_architecture_png_sha256": architecture_hash,
    "hw1_architecture_png_dimensions": architecture_dimensions,
    "hw1_vector_content_sha256": hashlib.sha256(figure_stream).hexdigest(),
    "hw1_vector_preserved_exactly": True,
    "slides_pixel_identical_to_previous_version": unchanged_pages,
    "pptx_sha256": hashlib.sha256(pptx.read_bytes()).hexdigest(),
    "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
    "pdf_renderer": "Microsoft PowerPoint",
    "visual_review_renderer": "Poppler, 96 dpi, all 12 pages",
}
(here / ".build" / "deliverable_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False))
