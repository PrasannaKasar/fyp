"""Build fyp/FYP_Final_Report.docx (two passes: render with LibreOffice, read real page numbers,
rebuild with a static Contents / List of Figures / List of Tables).

Usage: venv/bin/python report/build_report.py
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from docxlib import Report  # noqa: E402

import c_front, c1, c2, c3, c4, c5, c6, c7, c8, c_back  # noqa: E402,E401

OUT = ROOT / "FYP_Final_Report.docx"
TITLE = "Quantized Dense Retrieval on Edge Devices"
SUBTITLE = "An INT8 Mixed-Precision Query Encoder for Memory-Constrained Retrieval"
FOOTER = "Quantized Dense Retrieval on Edge Devices"


def build(pages=None):
    R = Report(FOOTER)
    R.TITLE, R.SUBTITLE = TITLE, SUBTITLE
    c_front.title_page(R, ROOT)
    R.start_front_matter()
    c_front.certificates(R)
    c_front.abstract(R)
    c_front.contents(R, pages)
    c_front.abbreviations(R)
    R.start_body()
    for ch in (c1, c2, c3, c4, c5, c6, c7, c8):
        ch.build(R, ROOT)
    c_back.build(R, ROOT)
    c_front.fill_contents(R)
    return R


def render(docx):
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", td, str(docx)],
                       check=True, capture_output=True)
        pdf = Path(td) / (docx.stem + ".pdf")
        txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
        n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True,
                                                            text=True).stdout).group(1))
        final = ROOT / "report" / "FYP_Final_Report_preview.pdf"
        final.write_bytes(pdf.read_bytes())
    return txt.split("\f"), n


def norm(s):
    return re.sub(r"\s+", " ", s.replace(" ", " ")).strip().lower()


def find_pages(R, pages_txt):
    pg = [norm(p) for p in pages_txt]
    body0 = next(i for i, p in enumerate(pg) if p.startswith("chapter 1 introduction"))

    def roman(n):
        out = ""
        for v, s in [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]:
            while n >= v:
                out += s
                n -= v
        return out

    def label(i):
        return str(i - body0 + 1) if i >= body0 else roman(i)      # physical page 0 = title (unnumbered)

    found, cur = {}, 0
    for lvl, num, title in R.headings:
        if lvl == 1:
            if num.startswith("Appendix"):
                key = norm(f"{num} {title}")
            elif num:
                key = norm(f"chapter {num} {title}")
            else:
                key = norm(title)
            key = key[:40]
            for i in range(cur if num else 1, len(pg)):
                if pg[i].startswith(key):
                    found[("h", num, title)] = label(i)
                    cur = max(cur, i) if (num or i >= body0) else cur
                    break
        else:
            key = norm(f"{num} {title}")[:45]
            for i in range(cur, len(pg)):
                if key in pg[i]:
                    found[("h", num, title)] = label(i)
                    cur = i
                    break
    for kind, items in (("Figure", R.figures), ("Table", R.tables)):
        for lab, cap in items:
            k = norm(f"{kind} {lab}:")
            for i in range(body0, len(pg)):
                if k in pg[i]:
                    found[(kind, lab)] = label(i)
                    break
    return found, body0


if __name__ == "__main__":
    R = build()
    R.save(OUT)
    txt, n = render(OUT)
    pages, body0 = find_pages(R, txt)
    R = build(pages)
    R.save(OUT)
    txt, n = render(OUT)
    pages2, body0 = find_pages(R, txt)
    missing = [k for k in [("h", a[1], a[2]) for a in R.headings] if k not in pages2]
    print(f"pages: {n} total ({body0} front incl. title page, {n - body0} numbered from Chapter 1)")
    print("headings not located:", missing[:10])
    if pages2 != pages:
        R = build(pages2)
        R.save(OUT)
        txt, n = render(OUT)
        print("third pass; pages:", n)
    print("saved", OUT)
