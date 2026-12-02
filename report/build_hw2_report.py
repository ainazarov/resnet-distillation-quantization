"""Build the integrated HW2 report using the layout and figures of HW1."""

from pathlib import Path

import build_report as base
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, Fit, NameObject, RectangleObject
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.platypus import Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "report/HW2_Food101.md"
OUTPUT = ROOT / "HW2_Report_Nazarov.pdf"
ATTACHMENTS = {
    "README.md": ROOT / "README.md",
    "Android-README.md": ROOT / "android/README.md",
    "layers.csv": ROOT / "results/pilot/layers/layers.csv",
    "components.csv": ROOT / "results/pilot/components/components.csv",
    "stages.csv": ROOT / "results/pilot/stages/stages.csv",
    "HW2-README.md": ROOT / "hw2/README.md",
    "hw2-summary.csv": ROOT / "results/hw2/android/summary.csv",
    "hw2-report-metrics.csv": ROOT / "results/hw2/report_metrics.csv",
}


class HW2Report(base.Report):
    def table(self, markdown):
        header = markdown.splitlines()[0].strip("|").split("|")[0].strip()
        if header not in {"Вариант", "Память процесса"}:
            return super().table(markdown)
        # Wide result tables retain all four models and six independent metrics.
        # A compact font is confined to these tables; inherited HW1 layout stays
        # unchanged and table rows are kept together by the original paginator.
        lines = [[cell.strip() for cell in line.strip("|").split("|")]
                 for line in markdown.splitlines()]
        alignments = [TA_RIGHT if col.endswith(":") else TA_LEFT for col in lines[1]]
        data = []
        for index, row in enumerate([lines[0], *lines[2:]]):
            color, font = ("#FFFFFF", "UIB") if index == 0 else (base.INK, "UI")
            data.append([base.paragraph(base.inline(cell), 9.0, 12.0, color, font, align)
                         for cell, align in zip(row, alignments, strict=True)])
        table = Table(data, colWidths=[base.BODY * width for width in base.TABLE_WIDTHS[header]])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), HexColor(base.INK)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#FFFFFF"), HexColor(base.LIGHT)]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LINEBELOW", (0, -1), (-1, -1), .7, HexColor(base.GRID)),
        ]))
        _, height = table.wrap(base.BODY, 800)
        table.drawOn(self.c, base.M, base.H - self.y - height)
        self.advance(height, 10)

    def page(self):
        c = self.c
        c.setStrokeColor(HexColor(base.GRID))
        c.line(base.M, base.H - 40, base.W - base.M, base.H - 40)
        c.setFillColor(HexColor(base.TEAL))
        c.setFont("UIB", 8.1)
        c.drawString(base.M, base.H - 31, "НИУ ВШЭ   /   ДИСТИЛЛЯЦИЯ И УСКОРЕНИЕ МОДЕЛЕЙ")
        c.setFillColor(HexColor(base.SUB))
        c.drawRightString(base.W - base.M, base.H - 31, "ДОМАШНЕЕ ЗАДАНИЕ № 2")
        self.y = 56

    def save(self):
        self.c.save()
        self.stream.seek(0)
        writer = PdfWriter()
        writer.append(PdfReader(self.stream))
        for page, key, figure in self.figures:
            form = DecodedStreamObject()
            form.set_data(figure.get_contents().get_data())
            form.update({
                NameObject("/Type"): NameObject("/XObject"),
                NameObject("/Subtype"): NameObject("/Form"),
                NameObject("/BBox"): RectangleObject(figure.mediabox),
                NameObject("/Resources"): figure["/Resources"].clone(writer),
            })
            if "/Group" in figure:
                form[NameObject("/Group")] = figure["/Group"].clone(writer)
            resources = writer.pages[page]["/Resources"]
            if "/XObject" not in resources:
                resources[NameObject("/XObject")] = DictionaryObject()
            resources["/XObject"][key] = writer._add_object(form.flate_encode())
        for page, title, top in self.titles:
            writer.add_outline_item(title, page, fit=Fit.fit_horizontally(top))
        for name, path in ATTACHMENTS.items():
            attached = writer.add_attachment(name, path.read_bytes())
            if name in self.attachment_links:
                page, rect = self.attachment_links[name]
                base.add_attachment_link(writer, attached.pdf_object, page, rect)
        writer.add_metadata({
            "/Title": "Дистилляция и INT8-квантизация ResNet · ДЗ № 2",
            "/Subject": "Реализация, воспроизводимость и измерения ускорения на Android",
            "/Keywords": "Food-101, ResNet, Galaxy S24+, XNNPACK, INT8, HW2",
        })
        with OUTPUT.open("wb") as destination:
            writer.write(destination)
        print(OUTPUT)


def main():
    # These are module-local rendering settings; the HW1 source and PDF stay on
    # their original paths and the HW1 builder continues to work independently.
    base.SOURCE = SOURCE
    base.Report = HW2Report
    base.TABLE_WIDTHS.update({
        "Настройка": (.34, .66),
        "Показатель": (.30, .70),
        "Сравнение": (.30, .70),
        "Среда": (.25, .75),
        "Вариант": (.235, .11, .11, .11, .14, .14, .155),
        "Память процесса": (.32, .17, .17, .17, .17),
    })
    original_draw_group = base.draw_group

    def draw_group(report, group):
        original_draw_group(report, group)
        if group[0].startswith("**Код и воспроизведение.**"):
            report.attachment_link("HW2-README.md", "Команды, среды и карта доказательств HW2 (вложение)")
            report.attachment_link("hw2-summary.csv", "Новые измерения задержки и памяти (вложенный CSV)")
            report.attachment_link("hw2-report-metrics.csv", "Сводная таблица качества, размера, задержки и памяти (вложенный CSV)")

    base.draw_group = draw_group
    original_paginate = base.paginate

    def paginate(contents):
        # Keep the single final decision together; there is no page-count cap.
        if contents and contents[-1][0] == "Выбор модели для телефона":
            return original_paginate(contents[:-1]) + original_paginate(contents[-1:])
        return original_paginate(contents)

    base.paginate = paginate
    base.render()


if __name__ == "__main__":
    main()
