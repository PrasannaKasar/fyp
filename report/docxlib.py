"""Small document engine for the VJTI report format (python-docx).

Implements the institute guidelines: A4, Times New Roman 12 pt, 1.5 line spacing, justified;
margins L 30 / R 20 / T 30 / B 22 mm (no header); chapters on a new page, 75 mm extra top space,
centred 18 pt bold number and title with ~25 mm gaps; sections 16 pt / subsections 14 pt bold,
left, ~15 mm above and below; ~2.5-line paragraph separation with a 12 mm first-line indent;
chapter-wise figure/table numbering (table title above, figure caption below); equations on
their own line, number flush right; lower-roman front matter, arabic body starting at 1 with the
first page of the Introduction unnumbered; footer "title .... page".

Inline markup in text: **bold**, *italic*, `code`.
"""
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt, RGBColor

FONT = "Times New Roman"
INLINE = re.compile(r"(\*\*.+?\*\*|\*.+?\*|`.+?`|_\{.+?\}|\^\{.+?\})")
CITE = re.compile(r"\[@([^\]]+)\]")


def _set_cell_shading(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def _field(run, instr):
    """Insert a field (e.g. PAGE) into a run."""
    for tag, text in (("begin", None), ("instr", instr), ("separate", None), ("text", "1"), ("end", None)):
        if tag == "instr":
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        elif tag == "text":
            el = OxmlElement("w:t")
            el.text = text
        else:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        run._r.append(el)


def _pg_num(section, fmt, start=None):
    sectPr = section._sectPr
    for old in sectPr.findall(qn("w:pgNumType")):
        sectPr.remove(old)
    el = OxmlElement("w:pgNumType")
    el.set(qn("w:fmt"), fmt)
    if start is not None:
        el.set(qn("w:start"), str(start))
    sectPr.append(el)


def _border_top(paragraph):
    pPr = paragraph._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    top = OxmlElement("w:top")
    for k, v in (("w:val", "single"), ("w:sz", "6"), ("w:space", "4"), ("w:color", "000000")):
        top.set(qn(k), v)
    bdr.append(top)
    pPr.append(bdr)


def _keep_with_next(p):
    p.paragraph_format.keep_with_next = True


def set_widths(t, widths_mm):
    """Fixed column widths that Word and LibreOffice both respect."""
    t.autofit = False
    tblPr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblPr.append(lay)
    grid = t._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths_mm):
        gc.set(qn("w:w"), str(int(Mm(w).twips)))
    for col, w in zip(t.columns, widths_mm):
        col.width = Mm(w)
        for c in col.cells:
            c.width = Mm(w)


class Report:
    def __init__(self, footer_title):
        self.doc = Document()
        self.footer_title = footer_title
        self.chapter = 0
        self.fig_n = 0
        self.tab_n = 0
        self.eq_n = 0
        self.headings = []        # (level, text) in order, for the static contents
        self.cite_order = []      # reference keys in order of first citation (IEEE numbering)
        self.figures = []         # captions
        self.tables = []
        self._styles()
        s = self.doc.sections[0]
        self._page(s)

    # ------------------------------------------------------------------ setup
    def _styles(self):
        st = self.doc.styles
        normal = st["Normal"]
        normal.font.name = FONT
        normal.font.size = Pt(12)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        pf = normal.paragraph_format
        pf.line_spacing = 1.5
        pf.space_after = Pt(0)
        pf.space_before = Pt(0)
        pf.widow_control = True
        for name in ("Heading 1", "Heading 2", "Heading 3"):
            h = st[name]
            h.font.name = FONT
            h.font.color.rgb = RGBColor(0, 0, 0)
            h.font.bold = True
            h.font.italic = False
            rpr = h.element.get_or_add_rPr()
            fonts = rpr.find(qn("w:rFonts"))
            if fonts is None:
                fonts = OxmlElement("w:rFonts")
                rpr.append(fonts)
            for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                fonts.set(qn(a), FONT)
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                if fonts.get(qn(a)) is not None:
                    del fonts.attrib[qn(a)]
        st["Heading 1"].font.size = Pt(18)
        st["Heading 2"].font.size = Pt(16)
        st["Heading 3"].font.size = Pt(14)

    def _page(self, s):
        s.page_width, s.page_height = Mm(210), Mm(297)
        s.left_margin, s.right_margin = Mm(30), Mm(20)
        s.top_margin, s.bottom_margin = Mm(30), Mm(22)
        s.header_distance = Mm(12)
        s.footer_distance = Mm(10)

    def _footer(self, s, show):
        s.footer.is_linked_to_previous = False
        f = s.footer
        p = f.paragraphs[0]
        p.text = ""
        if not show:
            return
        ts = p.paragraph_format.tab_stops
        from docx.shared import Inches
        ts.add_tab_stop(Inches(3.25), WD_TAB_ALIGNMENT.CLEAR)
        ts.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.CLEAR)
        ts.add_tab_stop(Mm(160), WD_TAB_ALIGNMENT.RIGHT)
        _border_top(p)
        r = p.add_run(self.footer_title + "\t")
        r.font.size = Pt(10)
        r = p.add_run()
        r.font.size = Pt(10)
        _field(r, "PAGE")

    # ------------------------------------------------------------- sections
    def start_front_matter(self):
        """Call after the title page: lower-roman numbering from i."""
        s = self.doc.add_section(WD_SECTION.NEW_PAGE)
        self._page(s)
        _pg_num(s, "lowerRoman", 1)
        s.different_first_page_header_footer = False
        self._footer(s, True)
        # title page section: no footer
        first = self.doc.sections[0]
        self._footer(first, False)

    def start_body(self):
        s = self.doc.add_section(WD_SECTION.NEW_PAGE)
        self._page(s)
        _pg_num(s, "decimal", 1)
        s.different_first_page_header_footer = True      # page "1" not printed
        self._footer(s, True)
        s.first_page_footer.is_linked_to_previous = False
        s.first_page_footer.paragraphs[0].text = ""
        self.body_started = True

    # ---------------------------------------------------------------- text
    def cite(self, text):
        def rep(m):
            nums = []
            for k in m.group(1).replace("@", "").split(","):
                k = k.strip()
                if k not in self.cite_order:
                    self.cite_order.append(k)
                nums.append(self.cite_order.index(k) + 1)
            return ", ".join(f"[{n}]" for n in nums)
        return CITE.sub(rep, text)

    def _runs(self, p, text, size=None, color=None):
        text = self.cite(text)
        for part in INLINE.split(text):
            if not part:
                continue
            if part.startswith("**") and part.endswith("**"):
                r = p.add_run(part[2:-2])
                r.bold = True
            elif part.startswith("`") and part.endswith("`"):
                r = p.add_run(part[1:-1])
                r.font.name = "Courier New"
                r._element.rPr.rFonts.set(qn("w:eastAsia"), "Courier New")
                r.font.size = Pt((size or 12) - 1)
                continue
            elif part.startswith("*") and part.endswith("*") and len(part) > 2:
                r = p.add_run(part[1:-1])
                r.italic = True
            elif part[:2] in ("_{", "^{") and part.endswith("}"):
                r = p.add_run(part[2:-1])
                r.font.subscript = part[0] == "_"
                r.font.superscript = part[0] == "^"
            else:
                r = p.add_run(part)
            if size:
                r.font.size = Pt(size)
            if color:
                r.font.color.rgb = RGBColor.from_string(color)

    def para(self, text, indent=True, align="justify", size=None, space_after=12, keep=False, space_before=0):
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                        "left": WD_ALIGN_PARAGRAPH.LEFT, "right": WD_ALIGN_PARAGRAPH.RIGHT}[align]
        if indent:
            pf.first_line_indent = Mm(12)
        pf.space_after = Pt(space_after)
        pf.space_before = Pt(space_before)
        self._runs(p, text, size)
        return p

    def bullets(self, items, numbered=False):
        for i, it in enumerate(items, 1):
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pf.left_indent = Mm(10)
            pf.first_line_indent = Mm(-6)
            pf.space_after = Pt(6 if i < len(items) else 12)
            pf.tab_stops.add_tab_stop(Mm(10))
            self._runs(p, (f"{i}." if numbered else "•") + "\t" + it)

    def page_break(self):
        p = self.doc.add_paragraph()
        p.add_run().add_break(WD_BREAK.PAGE)

    # ------------------------------------------------------------- headings
    def chapter_heading(self, title):
        self.chapter += 1
        self.prefix = None
        self.fig_n = self.tab_n = self.eq_n = 0
        self.sec = 0
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.page_break_before = True
        pf.space_before = Mm(75 - 30 + 30)      # 75 mm additional top space below the 30 mm margin
        pf.space_after = Mm(25)
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _keep_with_next(p)
        r = p.add_run(f"Chapter {self.chapter}")
        r.bold = True
        r.font.size = Pt(18)
        h = self.doc.add_paragraph(style="Heading 1")
        h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        h.paragraph_format.space_before = Pt(0)
        h.paragraph_format.space_after = Mm(25)
        h.paragraph_format.keep_with_next = True
        r = h.add_run(title)
        r.font.size = Pt(18)
        self.headings.append((1, f"{self.chapter}", title))

    def unnumbered_heading(self, title, toc=True, new_page=True, top_mm=0):
        """Front-matter / back-matter heading (centred, 18 pt bold)."""
        h = self.doc.add_paragraph(style="Heading 1")
        pf = h.paragraph_format
        pf.page_break_before = new_page
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.space_before = Mm(top_mm)
        pf.space_after = Mm(10)
        pf.keep_with_next = True
        r = h.add_run(title)
        r.font.size = Pt(18)
        if toc:
            self.headings.append((1, "", title))

    def section(self, title):
        self.sec += 1
        self.sub = 0
        num = f"{self.chapter}.{self.sec}"
        h = self.doc.add_paragraph(style="Heading 2")
        pf = h.paragraph_format
        pf.space_before = Mm(15)
        pf.space_after = Mm(15)
        pf.keep_with_next = True
        h.add_run(f"{num} {title}").font.size = Pt(16)
        self.headings.append((2, num, title))

    def subsection(self, title):
        self.sub += 1
        num = f"{self.chapter}.{self.sec}.{self.sub}"
        h = self.doc.add_paragraph(style="Heading 3")
        pf = h.paragraph_format
        pf.space_before = Mm(15)
        pf.space_after = Mm(15)
        pf.keep_with_next = True
        h.add_run(f"{num} {title}").font.size = Pt(14)
        self.headings.append((3, num, title))

    def appendix_heading(self, roman, title):
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.page_break_before = True
        pf.space_before = Mm(20)
        pf.space_after = Mm(8)
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _keep_with_next(p)
        r = p.add_run(f"Appendix {roman}")
        r.bold = True
        r.font.size = Pt(18)
        h = self.doc.add_paragraph(style="Heading 1")
        h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        h.paragraph_format.space_after = Mm(10)
        h.paragraph_format.keep_with_next = True
        h.add_run(title).font.size = Pt(18)
        self.headings.append((1, f"Appendix {roman}", title))
        self.prefix = roman
        self.fig_n = self.tab_n = self.eq_n = 0

    # ------------------------------------------------------ figures, tables
    def figure(self, path, caption, width_mm=150, source=None, label=None):
        self.fig_n += 1
        lab = label or f"{getattr(self, 'prefix', None) or self.chapter}.{self.fig_n}"
        p = self.doc.add_paragraph()
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.line_spacing = 1.0
        p.add_run().add_picture(str(path), width=Mm(width_mm))
        c = self.doc.add_paragraph()
        c.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.line_spacing = 1.15
        c.paragraph_format.space_after = Pt(14)
        r = c.add_run(f"Figure {lab}: ")
        r.bold = True
        r.font.size = Pt(11)
        self._runs(c, caption, size=11)
        if source:
            c.add_run("\n")
            self._runs(c, source, size=10)
        self.figures.append((lab, caption))
        return lab

    def table(self, caption, header, rows, widths_mm=None, size=10, align=None, source=None):
        self.tab_n += 1
        lab = f"{getattr(self, 'prefix', None) or self.chapter}.{self.tab_n}"
        c = self.doc.add_paragraph()
        c.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.line_spacing = 1.15
        c.paragraph_format.space_before = Pt(6)
        c.paragraph_format.space_after = Pt(4)
        c.paragraph_format.keep_with_next = True
        r = c.add_run(f"Table {lab}: ")
        r.bold = True
        r.font.size = Pt(11)
        self._runs(c, caption, size=11)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        if widths_mm:
            set_widths(t, widths_mm)
        for i, row in enumerate([header] + rows):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.text = ""
                p = cell.paragraphs[0]
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.space_before = Pt(1)
                if align and align[j] == "r":
                    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                elif align and align[j] == "c":
                    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
                else:
                    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
                if i == 0:
                    rr = p.add_run(self.cite(str(val)))
                    rr.bold = True
                    rr.font.size = Pt(size)
                    _set_cell_shading(cell, "E7E6E6")
                else:
                    self._runs(p, str(val), size=size)
                if widths_mm:
                    cell.width = Mm(widths_mm[j])
            trPr = t.rows[i]._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit")
            cs.set(qn("w:val"), "true")
            trPr.append(cs)
            if i == 0:
                th = OxmlElement("w:tblHeader")
                th.set(qn("w:val"), "true")
                trPr.append(th)
            if i < len(rows):        # keep the table on one page
                for c in t.rows[i].cells:
                    for cp in c.paragraphs:
                        cp.paragraph_format.keep_with_next = True
        after = self.doc.add_paragraph()
        after.paragraph_format.space_after = Pt(6)
        after.paragraph_format.line_spacing = 1.0
        if source:
            self._runs(after, source, size=10)
        self.tables.append((lab, caption))
        return lab

    def equation(self, text):
        self.eq_n += 1
        lab = f"({self.chapter}.{self.eq_n})"
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_before = Pt(6)
        pf.space_after = Pt(12)
        pf.tab_stops.add_tab_stop(Mm(80), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Mm(160), WD_TAB_ALIGNMENT.RIGHT)
        p.add_run("\t")
        if isinstance(text, str):
            self._runs(p, text)
        else:                                   # an <m:oMath> element from omml.omath(...)
            p._p.append(text)
        p.add_run("\t" + lab)
        return lab

    def code(self, text, size=9):
        for line in text.strip("\n").split("\n"):
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.line_spacing = 1.0
            pf.space_after = Pt(0)
            pf.left_indent = Mm(4)
            r = p.add_run(line if line else " ")
            r.font.name = "Courier New"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Courier New")
            r.font.size = Pt(size)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # --------------------------------------------------- static contents
    def contents_entry(self, text, page, level=1, bold=False):
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing = 1.15
        pf.space_after = Pt(3 if level > 1 else 5)
        pf.left_indent = Mm({1: 0, 2: 8, 3: 18}[level])
        pf.tab_stops.add_tab_stop(Mm(160), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        r = p.add_run(f"{text}\t{page}")
        r.bold = bold
        r.font.size = Pt(12 if level == 1 else 11.5)

    def save(self, path):
        self.doc.save(path)
