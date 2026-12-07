"""Preserve the exact submitted HW1 figure as a vector PDF Form on slide 4.

The PPTX contains its lossless 3200 px rendering. For the PDF, use the source
content stream unchanged, with its own cloned resources. Other pages retain
their existing content streams.
"""
from pathlib import Path
import sys
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject, ContentStream, DecodedStreamObject, DictionaryObject,
    FloatObject, NameObject, NumberObject,
)

target, source_path = map(Path, sys.argv[1:])
reader = PdfReader(target)
source = PdfReader(source_path).pages[0]
source_data = source.get_contents().get_data()
writer = PdfWriter()
writer.clone_document_from_reader(reader)
page = writer.pages[3]

# Remove the one raster figure invocation from this slide. Keep all native
# title/callout text, background geometry and other pages untouched.
xobjects = page["/Resources"].get("/XObject", {})
image_names = {name for name, ref in xobjects.items()
               if ref.get_object().get("/Subtype") == "/Image"}
content = ContentStream(page.get_contents(), writer)
content.operations = [(args, op) for args, op in content.operations
                      if not (op == b"Do" and args[0] in image_names)]
page.replace_contents(content)

form = DecodedStreamObject()
form.set_data(source_data)
form.update({
    NameObject("/Type"): NameObject("/XObject"),
    NameObject("/Subtype"): NameObject("/Form"),
    NameObject("/FormType"): NumberObject(1),
    NameObject("/BBox"): ArrayObject([FloatObject(v) for v in source.mediabox]),
    NameObject("/Resources"): source["/Resources"].clone(writer),
})
resources = page["/Resources"]
if "/XObject" not in resources:
    resources[NameObject("/XObject")] = DictionaryObject()
resources["/XObject"][NameObject("/HW1Architecture")] = writer._add_object(form)

# Exact same contain frame as build.mjs, expressed in the PDF's 72 dpi units.
left, top, frame_width, frame_height = [v * .75 for v in (306, 25, 950, 650)]
source_width, source_height = map(float, (source.mediabox.width, source.mediabox.height))
scale = min(frame_width / source_width, frame_height / source_height)
width, height = source_width * scale, source_height * scale
x = left + (frame_width - width) / 2
y = float(page.mediabox.height) - top - frame_height + (frame_height - height) / 2
overlay = DecodedStreamObject()
overlay.set_data(f"q\n{scale:.12f} 0 0 {scale:.12f} {x:.12f} {y:.12f} cm\n/HW1Architecture Do\nQ\n".encode("ascii"))
page[NameObject("/Contents")] = ArrayObject([page.raw_get("/Contents"), writer._add_object(overlay)])
staged = target.with_suffix(".vector.pdf")
with staged.open("wb") as output:
    writer.write(output)
result = PdfReader(staged)
assert result.pages[3]["/Resources"]["/XObject"]["/HW1Architecture"].get_object().get_data() == source_data
for index in range(len(reader.pages)):
    if index != 3:
        assert result.pages[index].get_contents().get_data() == reader.pages[index].get_contents().get_data()
staged.replace(target)
print("Exact HW1 vector form embedded on slide 4; all other page content streams unchanged")
