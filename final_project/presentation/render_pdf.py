"""Build the PDF preview from Artifact Tool's exact rendered slides.

PPTX remains the editable source; using the same slide rasters keeps the PDF
faithful to the inspected rendering on machines without PowerPoint.
"""
from pathlib import Path
import sys
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader

source, destination = map(Path, sys.argv[1:])
pages = sorted(source.glob("slide-??.png"))
if len(pages) != 12:
    raise ValueError(f"Expected 12 rendered slides, found {len(pages)}")
pdf = Canvas(str(destination), pagesize=(960, 540), pageCompression=1)
pdf.setTitle("Распознавание блюд на Android — итоговый проект")
pdf.setAuthor("Назаров")
for page in pages:
    pdf.drawImage(ImageReader(str(page)), 0, 0, width=960, height=540)
    pdf.showPage()
pdf.save()
print(destination)
