"""Tiny builder for Office Math (OMML) so the report's equations are real Word equations: proper fractions,
sub- and superscripts, n-ary sums, radicals and accents. Each helper returns an XML string fragment;
omath(...) wraps the pieces into one <m:oMath> element ready to insert into a paragraph.
"""
from xml.sax.saxutils import escape

from docx.oxml import parse_xml

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _j(parts):
    return "".join(parts) if isinstance(parts, (list, tuple)) else parts


def v(s):
    """Math run, italic (variables)."""
    return f'<m:r><m:t xml:space="preserve">{escape(s)}</m:t></m:r>'


def t(s):
    """Upright run (function names, numbers, words, operators)."""
    return f'<m:r><m:rPr><m:sty m:val="p"/><m:nor/></m:rPr><m:t xml:space="preserve">{escape(s)}</m:t></m:r>'


def b(s):
    """Bold upright run (indicator 1)."""
    return f'<m:r><m:rPr><m:sty m:val="b"/><m:nor/></m:rPr><w:rPr><w:b/></w:rPr><m:t xml:space="preserve">{escape(s)}</m:t></m:r>'


def sub(base, s):
    return f"<m:sSub><m:e>{_j(base)}</m:e><m:sub>{_j(s)}</m:sub></m:sSub>"


def sup(base, s):
    return f"<m:sSup><m:e>{_j(base)}</m:e><m:sup>{_j(s)}</m:sup></m:sSup>"


def subsup(base, lo, hi):
    return f"<m:sSubSup><m:e>{_j(base)}</m:e><m:sub>{_j(lo)}</m:sub><m:sup>{_j(hi)}</m:sup></m:sSubSup>"


def frac(num, den):
    return f"<m:f><m:num>{_j(num)}</m:num><m:den>{_j(den)}</m:den></m:f>"


def d(x, beg="(", end=")"):
    return (f'<m:d><m:dPr><m:begChr m:val="{escape(beg)}"/><m:endChr m:val="{escape(end)}"/></m:dPr>'
            f"<m:e>{_j(x)}</m:e></m:d>")


def nary(chr_, lo, hi, body):
    hide = ("" if lo else '<m:subHide m:val="1"/>') + ("" if hi else '<m:supHide m:val="1"/>')
    return (f'<m:nary><m:naryPr><m:chr m:val="{chr_}"/><m:limLoc m:val="undOvr"/>{hide}</m:naryPr>'
            f"<m:sub>{_j(lo)}</m:sub><m:sup>{_j(hi)}</m:sup><m:e>{_j(body)}</m:e></m:nary>")


def rad(x):
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{_j(x)}</m:e></m:rad>'


def hat(x):
    return f'<m:acc><m:accPr><m:chr m:val="&#770;"/></m:accPr><m:e>{_j(x)}</m:e></m:acc>'


def omath(*parts):
    xml = f'<m:oMath xmlns:m="{M}" xmlns:w="{W}">{"".join(_j(p) for p in parts)}</m:oMath>'
    return parse_xml(xml)
