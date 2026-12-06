"""Front matter: title page (Specimen A), statement, approval sheet, certificate, declaration
(Specimen C), acknowledgement, abstract, contents, lists of figures and tables, abbreviations."""
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Mm, Pt

STUDENTS = [("Karan P. Shah", "231070058"), ("Darshit Shah", "231070057"), ("Prasanna Kasar", "231070024"),
            ("Aaditya Joil", "231080033")]
GUIDE = "Dr. Madhav Chandane"
DEGREE = "Bachelor of Technology in Computer Engineering and Information Technology"
DEPT = "Department of Computer Engineering and Information Technology"
AY = "2026–2027"


def _c(R, text, size=12, bold=False, italic=False, after=0, before=0):
    p = R.doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_after = Pt(after)
    pf.space_before = Pt(before)
    pf.line_spacing = 1.15
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    return p


def title_page(R, root):
    _c(R, "Final Report", 13, True, before=10)
    _c(R, "on", 13, True, after=14)
    _c(R, R.TITLE, 22, True, after=4)
    _c(R, R.SUBTITLE, 15, True, after=22)
    _c(R, "Submitted", 12, True)
    _c(R, "in partial fulfillment of", 12, True)
    _c(R, "the requirements for the degree of", 12, True)
    _c(R, DEGREE, 12, True, after=18)
    _c(R, "by", 13, True, italic=True, after=8)
    for name, roll in STUDENTS:
        p = _c(R, "", 15)
        r = p.add_run(name)
        r.bold = True
        r.font.size = Pt(15)
        r = p.add_run(f"  ({roll})")
        r.font.size = Pt(13)
    _c(R, "Under the Guidance of", 12, before=14, after=2)
    _c(R, GUIDE, 15, True, after=10)
    p = R.doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    p.add_run().add_picture(str(root / "VJTi_LOGO.jpeg"), width=Mm(40))
    _c(R, DEPT.upper(), 11)
    _c(R, "VEERMATA JIJABAI TECHNOLOGICAL INSTITUTE", 13, True)
    _c(R, "(An Autonomous Institute Affiliated to Mumbai University)", 11)
    _c(R, "(Central Technological Institute, Maharashtra State)", 11)
    _c(R, "Matunga, MUMBAI – 400019", 11, after=8)
    _c(R, f"A.Y. {AY}", 12)


def _signature_table(R):
    R.doc.add_paragraph().paragraph_format.space_after = Pt(6)
    t = R.doc.add_table(rows=1 + len(STUDENTS), cols=3)
    t.style = "Table Grid"
    from docx.enum.table import WD_TABLE_ALIGNMENT
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(("Name of Candidate", "Roll No.", "Signature")):
        c = t.cell(0, j)
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
    for i, (n, roll) in enumerate(STUDENTS, 1):
        t.cell(i, 0).text = n
        t.cell(i, 1).text = roll
    from docxlib import set_widths
    set_widths(t, (70, 40, 50))
    for row in t.rows:
        row.height = Mm(8)
        for c in row.cells:
            c.paragraphs[0].paragraph_format.line_spacing = 1.0


def _sig_block(R, left, right, space_mm=22):
    p = R.doc.add_paragraph()
    p.paragraph_format.space_before = Mm(space_mm)
    p.paragraph_format.line_spacing = 1.15
    from docx.enum.text import WD_TAB_ALIGNMENT
    p.paragraph_format.tab_stops.add_tab_stop(Mm(160), WD_TAB_ALIGNMENT.RIGHT)
    l1, l2 = left
    r1, r2 = right
    p.add_run(f"{l1}\t{r1}\n")
    a = p.add_run(l2)
    a.bold = True
    a.italic = True
    p.add_run("\t")
    b = p.add_run(r2)
    b.bold = True
    b.italic = True


def _place_date(R, before=14):
    p = R.doc.add_paragraph()
    p.paragraph_format.space_before = Mm(before)
    p.paragraph_format.line_spacing = 1.15
    p.add_run("Place: ")
    p.add_run("Veermata Jijabai Technological Institute, Mumbai.").italic = True
    p.add_run("\nDate:")


def certificates(R):
    T = f"“{R.TITLE}: {R.SUBTITLE}”"
    # Statement of candidate
    R.unnumbered_heading("Statement of Candidate", new_page=False)
    R.para(f"We, the undersigned candidates, hereby declare that the project work entitled **{T}** submitted in "
           f"partial fulfillment of the requirements for the award of the degree of {DEGREE}, is a record of our "
           f"original work carried out during the academic year {AY}.")
    R.para("We further declare that the contents of this report are based on our own efforts and have not been "
           "submitted to any other institute or university for the award of any degree or diploma. All sources of "
           "information used in this project have been duly acknowledged, and no part of this work has been copied "
           "or plagiarised from existing literature without proper citation. Every measurement reported here was "
           "produced by the code in the project repository, and the results files from which each number is taken "
           "are named in the text.")
    _signature_table(R)
    _place_date(R, 25)

    # Approval sheet
    R.unnumbered_heading("Approval Sheet")
    R.para(f"This is to certify that the project report entitled **{T}** submitted by the following candidates in "
           f"partial fulfillment of the requirements for the award of the degree of **{DEGREE}** is approved.")
    R.para(f"The project work has been carried out under the supervision of **{GUIDE}**, {DEPT}, Veermata Jijabai "
           "Technological Institute (VJTI), Mumbai. The report has been examined and is hereby approved as meeting "
           "the requirements prescribed by the institute.")
    _signature_table(R)
    _sig_block(R, (GUIDE, "B.Tech. Supervisor"), ("", "Examiner"), 18)
    _sig_block(R, ("", "Examiner"), ("", "Examiner"), 18)
    _place_date(R, 10)

    # Certificate
    R.unnumbered_heading("Certificate")
    R.para(f"This is to certify that the project entitled **{T}** submitted by the following students has been "
           f"carried out under the supervision of **{GUIDE}**, {DEPT}, Veermata Jijabai Technological Institute "
           f"(VJTI), Mumbai, in partial fulfillment of the requirements for the award of the degree of **{DEGREE}** "
           f"for the academic year {AY}.")
    R.para("The work embodied in this project report is original and has not been submitted to any other institute "
           "or university for the award of any degree or diploma.")
    _signature_table(R)
    _sig_block(R, (GUIDE, "B.Tech. Supervisor"), ("", "Examiner"), 14)
    _sig_block(R, ("", "Examiner"), ("", "Examiner"), 14)
    p = R.doc.add_paragraph()
    p.paragraph_format.space_before = Mm(8)
    p.add_run("College Seal/Stamp").bold = True
    _place_date(R, 6)

    # Declaration (Specimen C)
    R.unnumbered_heading("Declaration of the Student")
    R.para("We declare that this written submission represents our ideas in our own words and where others’ "
           "ideas or words have been included, we have adequately cited and referenced the original sources.")
    R.para("We also declare that we have adhered to all principles of academic honesty and integrity and have not "
           "misrepresented or fabricated or falsified any idea / data / fact / source in our submission.")
    R.para("We understand that any violation of the above will be cause for disciplinary action by the Institute "
           "and can also evoke penal action from the sources which have thus not been properly cited or from whom "
           "proper permission has not been taken when needed.")
    _signature_table(R)
    _place_date(R, 20)

    # Acknowledgement
    R.unnumbered_heading("Acknowledgement")
    R.para(f"We would like to express our sincere gratitude to our project guide, **{GUIDE}**, {DEPT}, VJTI "
           "Mumbai, for his continuous support, valuable guidance and encouragement throughout the course of this "
           "project. His questions on how quantization changes what a retrieval system can and cannot do, and on "
           "how results should be measured and reported honestly, shaped both the direction and the outcome of "
           "our work.")
    R.para(f"We extend our thanks to all faculty members and staff of the {DEPT} for their help and cooperation "
           "during the development of the project.")
    R.para("We acknowledge the authors of Dense Passage Retrieval and of the quantized-index training method on "
           "which this work builds, for releasing their models and code, and the open-source projects it depends "
           "on: PyTorch, Hugging Face Transformers, FAISS, ONNX Runtime, NumPy, Matplotlib and Docker. The passage "
           "embeddings were computed on the free GPU and CPU sessions provided by Kaggle.")
    R.para("We would also like to thank our peers and friends for their support, collaboration and motivation "
           "throughout this journey. Finally, we express our heartfelt gratitude to our families for their "
           "unwavering encouragement, patience and belief in us, which gave us the strength to complete this "
           "project successfully.")
    _signature_table(R)
    _place_date(R, 6)


def abstract(R):
    R.unnumbered_heading("Abstract")
    R.para("Open-domain question answering systems first retrieve, from a large text collection, the few passages "
           "that may contain the answer. Dense Passage Retrieval (DPR) does this with two BERT encoders that map "
           "questions and passages to 768-dimensional vectors and an inner-product search over the stored passage "
           "vectors. DPR is accurate, but its memory grows linearly with the corpus: every passage costs 3,072 bytes "
           "in FP32, so the 21-million-passage Wikipedia corpus needs about 64 GB, and even a one-million-passage "
           "pipeline peaks at 3.7 GB of RAM. Such a system cannot run on phones, single-board computers or IoT "
           "devices.")
    R.para("This project studies what quantization makes possible on such edge devices. We reproduced DPR on nested "
           "corpus subsets of one thousand to one million Wikipedia passages with the Natural Questions development "
           "set (6,489 questions), and measured eight FAISS index types, from exact FP32 search to the quantized "
           "QHNSW index (IVF + HNSW + product quantization) used by Tan et al. (AAAI-26), inside emulated devices with "
           "512 MB, 4 GB and 6 GB of RAM. Index quantization alone is not enough: the QHNSW index is 26 times smaller "
           "than the flat FP32 index, but the FP32 query encoder still needs 926 MB, and the simple PyTorch INT8 "
           "encoder loses six points of top-1 accuracy and still needs 652 MB.")
    R.para("We therefore propose an INT8 mixed-precision query encoder that runs on ONNX Runtime. A per-layer "
           "sensitivity scan shows that two of the encoder’s 72 weight matrices, the feed-forward output "
           "projections of layers 9 and 10, cause 89 per cent of the INT8 error, and an activation analysis traces "
           "this to extreme outliers carried by the [SEP] token, consistent with earlier findings on BERT. Keeping "
           "only these two layers in FP32 gives a 118.5 MB encoder whose question vectors have a mean cosine "
           "similarity of 0.995 to FP32, against 0.926 for the PyTorch INT8 baseline. In Docker containers with hard "
           "memory limits, the full pipeline with the QHNSW index over one million passages peaks at 331 MB, is the "
           "only configuration tested that runs on the 512 MB device, uses 53 per cent less RAM and 64 per cent less "
           "storage than the PyTorch INT8 pipeline, and answers a query in 8.5 ms on the 4-core profile. On the rebuilt "
           "100,000-passage corpus the encoder loses only 0.7 points of top-1 accuracy with exact search (82.9 against "
           "83.7 per cent) and 0.9 points on the quantized index (72.3 against 73.2 per cent), where the PyTorch INT8 "
           "encoder loses 23.4 points.")
    p = R.para("**Layout of the report.** Chapter 1 introduces the problem, objectives and contributions. Chapter 2 "
               "reviews dense retrieval, vector compression and transformer quantization and identifies the gaps. "
               "Chapter 3 presents the proposed solution and system architecture. Chapter 4 describes the baseline "
               "reproduction and index quantization study, Chapter 5 the INT8 mixed-precision encoder and Chapter 6 "
               "the edge-device simulation and experimental setup. Chapter 7 presents and discusses the results, and "
               "Chapter 8 summarises the work and states the conclusions and future work.")
    R.para("**Keywords:** dense passage retrieval, quantization, INT8, mixed precision, product quantization, HNSW, "
           "BERT, activation outliers, ONNX Runtime, edge devices, Docker.", indent=False)


def contents(R, pages):
    pages = pages or {}
    R.unnumbered_heading("Contents", toc=False)
    for lvl, num, title in R.pending_headings if hasattr(R, "pending_headings") else []:
        pass
    R._contents_anchor = len(R.doc.paragraphs)
    R.contents_pages = pages
    # placeholder entries are written after the body is known (see fill_contents)
    R.doc.add_paragraph()._p.set("{urn:x}anchor", "contents")
    R.unnumbered_heading("List of Figures")
    R.doc.add_paragraph()._p.set("{urn:x}anchor", "figures")
    R.unnumbered_heading("List of Tables")
    R.doc.add_paragraph()._p.set("{urn:x}anchor", "tables")


def abbreviations(R):
    R.unnumbered_heading("List of Abbreviations and Notation")
    rows = [
        ("ANN", "Approximate Nearest Neighbour (search)"), ("BERT", "Bidirectional Encoder Representations from "
         "Transformers"), ("BM25", "Best Matching 25, a sparse (term-based) ranking function"),
        ("[CLS]", "Classification token placed at the start of every BERT input; its final state is the DPR vector"),
        ("[SEP]", "Separator token placed at the end of every BERT segment"), ("CPU / GPU", "Central / Graphics "
         "Processing Unit"), ("DPR", "Dense Passage Retrieval"), ("FAISS", "Facebook AI Similarity Search library"),
        ("FFN", "Feed-Forward Network (the two linear layers with GELU in every BERT block)"),
        ("FP32 / FP16", "32-bit / 16-bit floating point"), ("GELU", "Gaussian Error Linear Unit activation"),
        ("HNSW", "Hierarchical Navigable Small World graph"), ("INT8 / INT4", "8-bit / 4-bit integer"),
        ("IoT", "Internet of Things"), ("IVF", "Inverted File index (clustering-based partition of the vectors)"),
        ("MIPS", "Maximum Inner Product Search"), ("NQ", "Natural Questions dataset"),
        ("ONNX", "Open Neural Network Exchange format"), ("OOM", "Out Of Memory (process killed by the kernel)"),
        ("PQ", "Product Quantization; PQ96 = 96 one-byte sub-codes per vector"),
        ("QHNSW", "Quantized HNSW: IVF with an HNSW coarse quantizer and PQ codes"),
        ("RAM / RSS", "Random-Access Memory / Resident Set Size of a process"), ("SQ", "Scalar Quantization"),
        ("q, p", "Question vector and passage vector (768-dimensional)"), ("s", "Quantization scale (step size)"),
        ("top-k / answer@k", "Fraction of questions for which a passage among the first k retrieved contains an answer"),
        ("nprobe, efSearch", "Search-time settings: IVF lists visited, HNSW candidate-list size"),
    ]
    t = R.doc.add_table(rows=len(rows), cols=2)
    from docxlib import set_widths
    set_widths(t, (38, 122))
    for i, (a, b) in enumerate(rows):
        t.cell(i, 0).text = a
        t.cell(i, 1).text = b
        for j, w in enumerate((38, 122)):
            c = t.cell(i, j)
            c.width = Mm(w)
            c.paragraphs[0].paragraph_format.line_spacing = 1.15
            c.paragraphs[0].paragraph_format.space_after = Pt(2)
            for r in c.paragraphs[0].runs:
                r.font.size = Pt(11)
                r.bold = j == 0


def fill_contents(R):
    """Replace the anchor paragraphs with the static contents / lists (called after the body is built)."""
    pages = R.contents_pages
    body = R.doc.element.body
    anchors = {p._p.get("{urn:x}anchor"): p for p in R.doc.paragraphs if p._p.get("{urn:x}anchor")}

    def insert_before(anchor, build_fn):
        start = len(R.doc.paragraphs)
        build_fn()
        new = R.doc.paragraphs[start:]
        for p in new:
            anchor._p.addprevious(p._p)
        anchor._p.attrib.pop("{urn:x}anchor", None)
        anchor._p.getparent().remove(anchor._p)

    def contents_fn():
        for lvl, num, title in R.headings:
            pg = pages.get(("h", num, title), "")
            if lvl == 1 and num and not num.startswith("Appendix"):
                text = f"{num} {title}"
            elif lvl == 1 and num:
                text = f"{num}: {title}"
            else:
                text = f"{num} {title}" if num else title
            R.contents_entry(text, pg, level=lvl, bold=(lvl == 1))

    def list_fn(kind, items):
        def f():
            for lab, cap in items:
                cap = cap.replace("**", "").replace("`", "")
                R.contents_entry(f"{lab} {cap}", pages.get((kind, lab), ""), level=1)
        return f

    insert_before(anchors["contents"], contents_fn)
    insert_before(anchors["figures"], list_fn("Figure", R.figures))
    insert_before(anchors["tables"], list_fn("Table", R.tables))
