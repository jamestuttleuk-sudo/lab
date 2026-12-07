"""
NIKO map export â€” printable PDF and editable Excel from a vehicle map
---------------------------------------------------------------------
Both files carry the same two tables: the standard table (every function,
found or not) first, then the found table regrouped by CAN ID.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List

import vehiclemap
from vehiclemap import found_table, progress, standard_table

STD_COLS = [("Group", "group", 24), ("Function", "function", 34), ("Status", "status", 22),
            ("CAN ID", "canId", 30), ("Byte", "startByte", 12), ("Len", "length", 11),
            ("Order", "byteOrder", 18), ("Scale", "scale", 18), ("Offset", "offset", 16),
            ("Unit", "unit", 14), ("Rest / Active", "restActive", 26), ("Conf.", "confidence", 15),
            ("Verified", "verified", 18), ("Notes", "notes", 0)]
FOUND_COLS = [("CAN ID", "canId", 36), ("Bytes", "bytes", 22), ("Signal", "signal", 50), ("Decode", "decode", 70),
              ("Order", "byteOrder", 20), ("Status", "status", 26), ("Verified", "verified", 0)]


def _latin(text: Any) -> str:
    """Built-in PDF fonts are Latin-1 only."""
    return str(text if text is not None else "").replace("\u2013", "-").replace("\u2014", "-").encode(
        "latin-1", "replace").decode("latin-1")


def to_xlsx(doc: Dict[str, Any]) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    head_fill = PatternFill("solid", fgColor="102433")
    head_font = Font(bold=True, color="FFFFFF")
    fills = {"Confirmed": "D6F5EC", "Candidate": "FFF1CC", "Rejected": "F9D6D6"}

    def sheet(ws, title: str, cols: List[tuple], rows: List[Dict[str, Any]]) -> None:
        ws.title = title
        for c, (label, _, width) in enumerate(cols, 1):
            cell = ws.cell(row=1, column=c, value=label)
            cell.fill, cell.font = head_fill, head_font
            cell.alignment = Alignment(vertical="center")
            ws.column_dimensions[get_column_letter(c)].width = max(10, (width or 60) * 0.55)
        for r, row in enumerate(rows, 2):
            status = row.get("status", "")
            for c, (_, key, _) in enumerate(cols, 1):
                cell = ws.cell(row=r, column=c, value=row.get(key, ""))
                if status in fills:
                    cell.fill = PatternFill("solid", fgColor=fills[status])
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{max(len(rows) + 1, 2)}"

    sheet(wb.active, "Standard table", STD_COLS, standard_table(doc))
    sheet(wb.create_sheet(), "Found by CAN ID", FOUND_COLS, found_table(doc))
    info = wb.create_sheet("Vehicle")
    p = progress(doc)
    for i, (k, v) in enumerate([("Vehicle", doc["vehicleName"]), ("CAN baud (kbps)", doc["baudKbps"]),
                                ("Created", doc["createdAt"]), ("Updated", doc["updatedAt"]),
                                ("Confirmed", f"{p['confirmed']} of {p['ready']}"),
                                ("Candidates", p["candidates"]),
                                ("Summary", vehiclemap.summary_text(doc))], 1):
        info.cell(row=i, column=1, value=k).font = Font(bold=True)
        info.cell(row=i, column=2, value=v)
    info.column_dimensions["A"].width = 20
    info.column_dimensions["B"].width = 70
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def to_pdf(doc: Dict[str, Any]) -> bytes:
    from fpdf import FPDF
    from fpdf.enums import TableCellFillMode
    from fpdf.fonts import FontFace

    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.set_margins(10, 10, 10)
    pdf.add_page()
    page_w = pdf.w - 20

    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(16, 36, 51)
    pdf.cell(0, 9, _latin(f"NIKO CAN map - {doc['vehicleName']}"), new_x="LMARGIN", new_y="NEXT")
    p = progress(doc)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(90, 100, 110)
    pdf.cell(0, 6, _latin(f"CAN {doc['baudKbps']} kbps   |   {p['confirmed']} of {p['ready']} confirmed, "
                          f"{p['candidates']} candidate(s)   |   Updated {doc['updatedAt']}"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    def table(title: str, cols: List[tuple], rows: List[Dict[str, Any]]) -> None:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(16, 36, 51)
        pdf.cell(0, 8, _latin(title), new_x="LMARGIN", new_y="NEXT")
        if not rows:
            pdf.set_font("Helvetica", "I", 10)
            pdf.set_text_color(120, 120, 120)
            pdf.cell(0, 7, "Nothing decoded yet.", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
            return
        total = sum(w for _, _, w in cols if w)
        free = page_w - 0
        widths = [round(free * w / (total + 40), 1) if w else 0 for _, _, w in cols]
        widths = [w if w else round(page_w - sum(widths), 1) for w in widths]
        pdf.set_font("Helvetica", "", 8)
        with pdf.table(col_widths=tuple(widths), text_align="LEFT", line_height=4.6,
                       cell_fill_color=(238, 244, 247), cell_fill_mode=TableCellFillMode.ROWS,
                       headings_style=FontFace(emphasis="BOLD", color=(255, 255, 255), fill_color=(16, 36, 51))) as t:
            head = t.row()
            for label, _, _ in cols:
                head.cell(_latin(label), style=None)
            for row in rows:
                r = t.row()
                for _, key, _ in cols:
                    r.cell(_latin(row.get(key, "")))
        pdf.ln(4)

    table("Standard function table", STD_COLS, standard_table(doc))
    table("Found signals by CAN ID", FOUND_COLS, found_table(doc))
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 5, "Candidate = decoded but not yet confirmed by a live test on the vehicle.",
             new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
