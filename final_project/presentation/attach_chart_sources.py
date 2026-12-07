"""Add source provenance to the native editable chart workbooks."""
import io
import json
import posixpath
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
from openpyxl import load_workbook
from openpyxl.styles import Font

pptx = Path(sys.argv[1])
sources = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
with zipfile.ZipFile(pptx) as zin:
    files = {name: zin.read(name) for name in zin.namelist()}
for chart, source in sources.items():
    # PowerPoint otherwise treats an omitted sourceLinked attribute as true,
    # overriding the authored short axis formats with the workbook precision.
    chart_xml = ET.fromstring(files[chart])
    chart_ns = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart"}
    for axis_format in chart_xml.findall(".//c:valAx/c:numFmt", chart_ns):
        axis_format.set("sourceLinked", "0")
    files[chart] = ET.tostring(chart_xml, encoding="utf-8", xml_declaration=True)
    relpath = posixpath.join(posixpath.dirname(chart), "_rels", posixpath.basename(chart) + ".rels")
    root = ET.fromstring(files[relpath])
    workbook_targets = [r.attrib["Target"] for r in root if r.attrib["Type"].endswith("/package")]
    if len(workbook_targets) != 1:
        raise ValueError(f"Expected one embedded workbook for {chart}")
    target = posixpath.normpath(posixpath.join(posixpath.dirname(chart), workbook_targets[0])).lstrip('/')
    original_workbook = files[target]
    wb = load_workbook(io.BytesIO(original_workbook))
    ws = wb.create_sheet("Source")
    ws["A1"] = "Data source"
    ws["A2"] = source
    ws["A3"] = "Values are a snapshot from the saved project measurements, not new phone measurements."
    ws.column_dimensions["A"].width = 120
    for sheet in wb.worksheets:
        for row in sheet:
            for cell in row:
                cell.font = Font(name="Arial", size=11)
    buf = io.BytesIO(); wb.save(buf)
    # Preserve the exact source decimal spellings: openpyxl's float writer
    # otherwise rounds some 17-digit cells while the chart cache stays exact.
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(original_workbook)) as original_zip:
        originals = {n: original_zip.read(n) for n in original_zip.namelist()
                     if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")}
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as updated_zip:
        updated = {n: updated_zip.read(n) for n in updated_zip.namelist()}
    for sheet_path, xml in originals.items():
        old_root = ET.fromstring(xml)
        values = {c.attrib["r"]: c.find("s:v", ns).text
                  for c in old_root.findall(".//s:c", ns)
                  if c.attrib.get("t", "n") == "n" and c.find("s:v", ns) is not None}
        new_root = ET.fromstring(updated[sheet_path])
        for cell in new_root.findall(".//s:c", ns):
            if cell.attrib.get("r") in values and cell.find("s:v", ns) is not None:
                cell.find("s:v", ns).text = values[cell.attrib["r"]]
        updated[sheet_path] = ET.tostring(new_root, encoding="utf-8", xml_declaration=True)
    final_buf = io.BytesIO()
    with zipfile.ZipFile(final_buf, "w", zipfile.ZIP_DEFLATED) as workbook_zip:
        for name, data in updated.items():
            workbook_zip.writestr(name, data)
    files[target] = final_buf.getvalue()
temp = pptx.with_suffix(".sources.pptx")
with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as zout:
    for name, data in files.items():
        zout.writestr(name, data)
temp.replace(pptx)
