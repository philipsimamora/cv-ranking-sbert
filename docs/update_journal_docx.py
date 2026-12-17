"""Restructure SNATI journal manuscript (.docx) per approved plan.

Applies:
1. Opsi 2 academic terminology replacing all 16 occurrences of 'PoC' /
   'Proof of Concept' / 'Pasca-PoC' with 'Pengujian Prototipe Awal' ->
   'Optimasi Model' -> 'Implementasi Lingkungan Staging'.
2. SNATI-compliant Bab 3 (Hasil dan Pembahasan) with 4 clean Heading 2
   subsections (3.1-3.4), unified Tabel 3-9 (zero '/' clutter), embedded
   Gambar 2 (confusion_sbert.png), slot Gambar 3, and concise analytical
   Pembahasan & Keterbatasan.
3. YELLOW highlight (`WD_COLOR_INDEX.YELLOW`) on every modified/added part.
4. Saves strictly to a NEW file (`..._REVISI_STAGING.docx`), preserving the
   original manuscript untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent.parent
SRC_DOCX = ROOT / "Arsitektur AI Berbasis Sentence-BERT untuk Klasifikasi dan Pemeringkatan CV Otomatis.docx"
OUT_DOCX = ROOT / "Arsitektur AI Berbasis Sentence-BERT untuk Klasifikasi dan Pemeringkatan CV Otomatis_REVISI_STAGING.docx"


def fmt_id(val: float, decimals: int = 4) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def remove_element(elem) -> None:
    parent = elem.getparent()
    if parent is not None:
        parent.remove(elem)


def replace_paragraph_yellow(
    paragraph: Paragraph,
    text: str,
    font_size_pt: float | None = None,
    italic: bool | None = None,
    bold: bool | None = None,
    highlight: bool = True,
) -> None:
    orig_size = None
    orig_font = None
    orig_italic = None
    if paragraph.runs:
        r0 = paragraph.runs[0]
        orig_size = r0.font.size
        orig_font = r0.font.name
        orig_italic = r0.italic

    for r in list(paragraph.runs):
        r._element.getparent().remove(r._element)

    run = paragraph.add_run(text)
    if orig_font:
        run.font.name = orig_font
    if font_size_pt is not None:
        run.font.size = Pt(font_size_pt)
    elif orig_size is not None:
        run.font.size = orig_size
    if italic is not None:
        run.italic = italic
    elif orig_italic is not None:
        run.italic = orig_italic
    if bold is not None:
        run.bold = bold
    run.font.highlight_color = WD_COLOR_INDEX.YELLOW if highlight else None


def replace_paragraph_segments(
    paragraph: Paragraph,
    segments: list[tuple[str, bool]],
    font_size_pt: float | None = None,
    italic: bool | None = None,
    bold: bool | None = None,
) -> None:
    """Replace paragraph with multiple (text, highlight) runs."""
    orig_size = None
    orig_font = None
    orig_italic = None
    if paragraph.runs:
        r0 = paragraph.runs[0]
        orig_size = r0.font.size
        orig_font = r0.font.name
        orig_italic = r0.italic

    for r in list(paragraph.runs):
        r._element.getparent().remove(r._element)

    for seg_text, seg_highlight in segments:
        run = paragraph.add_run(seg_text)
        if orig_font:
            run.font.name = orig_font
        if font_size_pt is not None:
            run.font.size = Pt(font_size_pt)
        elif orig_size is not None:
            run.font.size = orig_size
        if italic is not None:
            run.italic = italic
        elif orig_italic is not None:
            run.italic = orig_italic
        if bold is not None:
            run.bold = bold
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW if seg_highlight else None


def replace_runs_in_paragraph_yellow(
    paragraph: Paragraph,
    replacements: list[tuple[str, str]],
    highlight: bool = True,
) -> None:
    """Surgically replace exact run substrings and optionally highlight ONLY those edited runs."""
    for run in paragraph.runs:
        updated = run.text
        changed = False
        for old, new in replacements:
            if old in updated:
                updated = updated.replace(old, new)
                changed = True
        if changed:
            run.text = updated
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW if highlight else None


def set_cell_yellow(
    cell,
    text: str,
    font_size_pt: float = 7.5,
    bold: bool = False,
    align: WD_ALIGN_PARAGRAPH | None = None,
    highlight: bool = True,
) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(font_size_pt)
    run.bold = bold
    run.font.highlight_color = WD_COLOR_INDEX.YELLOW if highlight else None


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="64748B"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="64748B"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _cm_to_dxa(cm_val: float) -> int:
    return int(round(cm_val * 1440.0 / 2.54))


def set_table_col_widths_cm(table, widths_cm: list[float]) -> None:
    """Enforce exact fixed-layout XML widths (<= 7.7 cm) for SNATI 2-column (7.8 cm) layout."""
    table.autofit = False
    dxa_widths = [_cm_to_dxa(w) for w in widths_cm]
    total_dxa = sum(dxa_widths)

    tbl = table._tbl
    tblPr = tbl.tblPr

    for tag in ("w:tblW", "w:tblLayout", "w:tblCellMar"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)

    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tblPr.append(
        parse_xml(
            f'<w:tblCellMar {nsdecls("w")}>'
            '<w:top w:w="35" w:type="dxa"/>'
            '<w:bottom w:w="35" w:type="dxa"/>'
            '<w:left w:w="40" w:type="dxa"/>'
            '<w:right w:w="40" w:type="dxa"/>'
            "</w:tblCellMar>"
        )
    )

    old_grid = tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        tbl.remove(old_grid)
    new_grid = OxmlElement("w:tblGrid")
    for w_dxa in dxa_widths:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w_dxa))
        new_grid.append(gc)
    tblPr.addnext(new_grid)

    for row in table.rows:
        for ci, w_dxa in enumerate(dxa_widths):
            tcPr = row.cells[ci]._tc.get_or_add_tcPr()
            old_tcW = tcPr.find(qn("w:tcW"))
            if old_tcW is not None:
                tcPr.remove(old_tcW)
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{w_dxa}" w:type="dxa"/>'))


def insert_styled_paragraph_after(
    doc: Document,
    anchor_element,
    text: str,
    style_name: str = "Normal",
    bold: bool | None = None,
    italic: bool | None = None,
    font_size_pt: float | None = None,
    align: WD_ALIGN_PARAGRAPH | None = None,
    highlight: bool = True,
) -> Paragraph:
    """Create a paragraph using native template style and move it immediately after anchor_element."""
    p = doc.add_paragraph(style=style_name)
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    if font_size_pt is not None:
        run.font.size = Pt(font_size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    run.font.highlight_color = WD_COLOR_INDEX.YELLOW if highlight else None
    anchor_element.addnext(p._p)
    return p


def insert_table_after(
    doc: Document,
    anchor_element,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float],
    col_aligns: list[WD_ALIGN_PARAGRAPH] | None = None,
    font_size_pt: float = 7.5,
    bold_last_row: bool = False,
    highlight: bool = True,
):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    set_table_borders(tbl)
    for ci, h in enumerate(headers):
        al = col_aligns[ci] if col_aligns else WD_ALIGN_PARAGRAPH.LEFT
        set_cell_yellow(
            tbl.rows[0].cells[ci],
            h,
            font_size_pt=font_size_pt,
            bold=True,
            align=al,
            highlight=highlight,
        )
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F1F5F9"/>')
        tbl.rows[0].cells[ci]._tc.get_or_add_tcPr().append(shading)
    for ri, row_vals in enumerate(rows, start=1):
        is_bold = bold_last_row and (ri == len(rows))
        for ci, val in enumerate(row_vals):
            al = col_aligns[ci] if col_aligns else WD_ALIGN_PARAGRAPH.LEFT
            set_cell_yellow(
                tbl.rows[ri].cells[ci],
                val,
                font_size_pt=font_size_pt,
                bold=is_bold,
                align=al,
                highlight=highlight,
            )
    set_table_col_widths_cm(tbl, col_widths_cm)
    anchor_element.addnext(tbl._tbl)
    return tbl


def insert_figure_box_after(
    doc: Document,
    anchor_element,
    caption_text: str,
    image_path: Path | None = None,
    width_cm: float = 7.4,
    placeholder_text: str | None = None,
    highlight: bool = True,
):
    tbl = doc.add_table(rows=1, cols=1)
    set_table_col_widths_cm(tbl, [7.7])
    cell = tbl.rows[0].cells[0]
    cell.text = ""
    p_top = cell.paragraphs[0]
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.space_before = Pt(2)
    p_top.paragraph_format.space_after = Pt(2)
    if image_path is not None and image_path.exists():
        p_top.add_run().add_picture(str(image_path), width=Cm(width_cm))
    elif placeholder_text:
        r_ph = p_top.add_run(placeholder_text)
        r_ph.font.name = "Times New Roman"
        r_ph.font.size = Pt(8.0)
        r_ph.bold = True
        r_ph.italic = True
        r_ph.font.highlight_color = WD_COLOR_INDEX.YELLOW if highlight else None

    p_cap = cell.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(2)
    r_cap = p_cap.add_run(caption_text)
    r_cap.font.name = "Times New Roman"
    r_cap.font.size = Pt(8.0)
    r_cap.italic = True
    r_cap.font.highlight_color = WD_COLOR_INDEX.YELLOW if highlight else None

    anchor_element.addnext(tbl._tbl)
    return tbl


def build_revised_journal() -> Path:
    ev: dict[str, Any] = json.loads((ROOT / "models" / "evaluation_results.json").read_text(encoding="utf-8"))
    pdf_eval: dict[str, Any] = json.loads((ROOT / "models" / "pdf_full_evaluation.json").read_text(encoding="utf-8"))
    k6: dict[str, Any] = json.loads((ROOT / "tests" / "results" / "k6_consolidated.json").read_text(encoding="utf-8"))
    drift: dict[str, Any] = json.loads((ROOT / "monitoring" / "reports" / "drift_summary.json").read_text(encoding="utf-8"))

    cls = ev["classification"]
    rnk = ev["ranking"]["scenarios"]
    lat = ev["latency_benchmark"]
    fair = ev["fairness"]

    s1_f1, s1_acc = cls["S1_tfidf_baseline"]["macro_f1"], cls["S1_tfidf_baseline"]["accuracy"]
    s2_f1, s2_acc = cls["S2_sbert_logreg_poc"]["macro_f1"], cls["S2_sbert_logreg_poc"]["accuracy"]
    s5_f1, s5_acc = cls["S5_sbert_linearsvc"]["macro_f1"], cls["S5_sbert_linearsvc"]["accuracy"]
    s6_f1, s6_acc = cls["S6_sbert_xgboost"]["macro_f1"], cls["S6_sbert_xgboost"]["accuracy"]
    s7a_f1, s7a_acc = cls["S7a_merge_finance_accountant"]["macro_f1"], cls["S7a_merge_finance_accountant"]["accuracy"]
    s7b_f1, s7b_acc = cls["S7b_merge_overlapping_clusters"]["macro_f1"], cls["S7b_merge_overlapping_clusters"]["accuracy"]

    pdf_cls = pdf_eval["classification"]
    pdf_rnk = pdf_eval["ranking"]
    pdf_n_valid = pdf_eval["final_dedup_valid_cvs"]
    pdf_ms = pdf_eval["timing"]["pymupdf_avg_ms_per_pdf"]
    pdf_s5_f1, pdf_s5_acc = pdf_cls["S5_sbert_linearsvc"]["macro_f1"], pdf_cls["S5_sbert_linearsvc"]["accuracy"]
    pdf_s7b_f1, pdf_s7b_acc = pdf_cls["S7b_merge_overlapping_clusters"]["macro_f1"], pdf_cls["S7b_merge_overlapping_clusters"]["accuracy"]
    pdf_s4a_ndcg = pdf_rnk["S4a_sbert_cos"]["ndcg@10"]
    pdf_s4a_p10 = pdf_rnk["S4a_sbert_cos"]["precision@10"]
    pdf_s4b_ndcg = pdf_rnk["S4b_sbert_combined"]["ndcg@10"]
    pdf_s4b_p10 = pdf_rnk["S4b_sbert_combined"]["precision@10"]

    u1_poc = fair["U1_no_anonymization_poc_s2"]
    u1_imp = fair["U1_no_anonymization_improved"]
    u2 = fair["U2_post_anonymization"]
    u3 = fair["U3_residual_gender_terms"]

    d_ctrl = drift["conditions"]["control_same_domain"]
    d_shift = drift["conditions"]["domain_shift"]
    d_rand = drift["conditions"]["random_text"]

    doc = Document(str(SRC_DOCX))

    # Capture references BEFORE any XML mutations
    p_title_id = doc.paragraphs[1]
    p_title_en = doc.paragraphs[2]
    p_abstract_en = doc.paragraphs[8]
    p_abstract_id = doc.paragraphs[11]
    p_pend_last = doc.paragraphs[17]
    p_met_intro = doc.paragraphs[19]
    p_met_ds = doc.paragraphs[31]
    p_met_s1s4 = doc.paragraphs[35]
    p_met_hyp = doc.paragraphs[42]
    p_protokol_stg = doc.paragraphs[43]
    p_hasil_h1 = doc.paragraphs[47]  # "Hasil dan Pembahasan"
    p_kesimp_h1 = doc.paragraphs[72]  # "Kesimpulan"
    p_kesimp_1 = doc.paragraphs[73]
    p_kesimp_2 = doc.paragraphs[74]
    p_ucapan_h = doc.paragraphs[75]
    p_ucapan_b = doc.paragraphs[76]
    p_template_notes = [doc.paragraphs[i] for i in range(82, len(doc.paragraphs))]
    t1 = doc.tables[1]

    # ------------------------------------------------------------------
    # 1. Title, Abstract & Abstrak (validated — no yellow highlight)
    # ------------------------------------------------------------------
    replace_paragraph_yellow(
        p_title_id,
        "Arsitektur AI Berbasis Sentence-BERT untuk Klasifikasi dan Pemeringkatan CV Otomatis",
        highlight=False,
    )
    replace_paragraph_yellow(
        p_title_en,
        "Sentence-BERT-Based AI Solution Architecture for Automated CV Classification and Ranking",
        highlight=False,
    )

    replace_paragraph_yellow(
        p_abstract_en,
        (
            "Manual CV screening in companies is often time-consuming, produces inconsistent evaluations among "
            "recruiters, and may lead to bias as the number of applications increases. Existing AI research in "
            "recruitment mainly focuses on matching accuracy, while overlooking operational needs, transparency, "
            "fairness, and regulatory compliance. This study designs, implements, and validates a five-layer AI "
            "architecture for automated job classification and CV ranking in a containerized staging environment "
            "(6 Docker containers: Caddy HTTPS, FastAPI, Streamlit HITL, PostgreSQL 16 with TLS and pgcrypto, "
            "Prometheus, and Grafana). Following NIST AI RMF 1.0, ISO/IEC 42001:2023, and Indonesian Law No. 27 "
            "of 2022 (UU PDP), Sentence-BERT (all-MiniLM-L6-v2) is selected over TF-IDF and commercial LLM APIs, "
            "paired with tuned LinearSVC, a composite ranking score, mandatory in-memory PII anonymization, and "
            "human-in-the-loop supervision. Evaluation on 2,481 cleaned CVs across 24 categories (and end-to-end "
            f"validation across all 2,484 source PDFs yielding {pdf_n_valid} anonymized CVs) shows that SBERT "
            f"outperforms TF-IDF with a macro-F1 of {s2_f1:.4f} (24 classes), {s7b_f1:.4f} after merging overlapping "
            f"categories (19 classes), and NDCG@10 of {rnk['S4b_sbert_combined']['ndcg@10']:.4f}. CPU inference "
            f"averages {lat['online_single_cv_sbert_sec']['mean']:.2f} s/CV, while Grafana k6 load testing on a "
            f"2-vCPU container sustains up to {k6['u20']['throughput_cv_per_sec']:.2f} CVs/sec with 0% failure up "
            "to 20 concurrent users. Score drift simulation via Evidently and Prometheus cleanly separates control "
            f"(PSI {d_ctrl['psi']:.4f}) from domain shift (PSI {d_shift['psi']:.2f}). Post-anonymization "
            f"counterfactual testing eliminates explicit gender flips ({u1_poc['class_flip_pct']:.2f}% to "
            f"{u2['class_flip_pct']:.2f}%), while residual gendered terms still trigger a {u3['class_flip_pct']:.2f}% "
            "shift, confirming that domain fine-tuning and continuous governance remain necessary prior to production."
        ),
        font_size_pt=9.0,
        italic=True,
        highlight=False,
    )

    replace_paragraph_yellow(
        p_abstract_id,
        (
            "Proses penyaringan curriculum vitae (CV) secara manual di perusahaan cenderung memakan waktu, "
            "menghasilkan penilaian yang tidak konsisten antar perekrut, serta berisiko menimbulkan bias ketika "
            "jumlah lamaran meningkat. Penelitian AI di bidang rekrutmen umumnya masih berfokus pada akurasi "
            "pencocokan tanpa memperhatikan aspek operasional, transparansi, keadilan, dan kepatuhan regulasi. "
            "Penelitian ini merancang, mengimplementasikan, dan memvalidasi arsitektur solusi AI lima lapisan "
            "untuk klasifikasi kategori pekerjaan dan pemeringkatan CV otomatis pada lingkungan staging berbasis "
            "enam kontainer Docker (Caddy HTTPS, FastAPI, Streamlit HITL, PostgreSQL 16 dengan TLS dan pgcrypto, "
            "Prometheus, serta Grafana) mengacu pada NIST AI RMF 1.0, ISO/IEC 42001:2023, dan UU No. 27 Tahun 2022 "
            "(UU PDP). Melalui analisis trade-off terhadap TF-IDF dan Large Language Model (LLM), Sentence-BERT "
            "(all-MiniLM-L6-v2) dipilih bersama LinearSVC hasil tuning, skor pemeringkatan gabungan, anonimisasi PII "
            "wajib di memori, dan pengawasan human-in-the-loop. Pengujian pada 2.481 CV bersih dalam 24 kategori "
            f"(serta validasi end-to-end seluruh 2.484 berkas PDF asli menjadi {pdf_n_valid} CV teranonimkan) "
            f"menunjukkan SBERT mengungguli TF-IDF dengan Macro-F1 {fmt_id(s2_f1)} (24 kelas), meningkat menjadi "
            f"{fmt_id(s7b_f1)} setelah penggabungan kategori tumpang tindih (19 kelas), serta NDCG@10 sebesar "
            f"{fmt_id(rnk['S4b_sbert_combined']['ndcg@10'])}. Latensi inferensi CPU mencapai "
            f"{fmt_id(lat['online_single_cv_sbert_sec']['mean'], 2)} detik/CV, dan uji beban Grafana k6 pada "
            f"kontainer 2 vCPU mempertahankan throughput hingga {fmt_id(k6['u20']['throughput_cv_per_sec'], 2)} "
            "CV/detik dengan tingkat galat 0% hingga 20 pengguna konkuren. Simulasi score drift (Evidently dan "
            f"Prometheus) membedakan kondisi kontrol (PSI {fmt_id(d_ctrl['psi'])}) dari pergeseran domain (PSI "
            f"{fmt_id(d_shift['psi'], 2)}). Uji kontrafaktual pasca-anonimisasi menekan perubahan prediksi gender "
            f"eksplisit dari {fmt_id(u1_poc['class_flip_pct'], 2)}% menjadi {fmt_id(u2['class_flip_pct'], 2)}%, "
            f"meski istilah gender tidak langsung masih memicu pergeseran {fmt_id(u3['class_flip_pct'], 2)}%. "
            "Peningkatan akurasi melalui fine-tuning domain tetap diperlukan sebelum penerapan produksi penuh."
        ),
        font_size_pt=9.0,
        italic=False,
        highlight=False,
    )

    # ------------------------------------------------------------------
    # 2. Bab 1 & Bab 2: validated edits unhighlighted; NEW scenario-code
    #    definitions in P[35] and P[43] highlighted YELLOW per user request
    # ------------------------------------------------------------------
    replace_runs_in_paragraph_yellow(
        p_pend_last,
        [("Proof of Concept", "pengujian prototipe awal"), (" (PoC) ", " ")],
        highlight=False,
    )
    replace_runs_in_paragraph_yellow(
        p_met_intro,
        [("Proof of Concept", "prototipe awal"), (" (PoC) yang ", " yang ")],
        highlight=False,
    )
    replace_runs_in_paragraph_yellow(
        p_met_ds,
        [(" PoC ", " prototipe awal ")],
        highlight=False,
    )
    replace_runs_in_paragraph_yellow(
        p_met_hyp,
        [(" PoC ", " prototipe awal ")],
        highlight=False,
    )

    # P[35]: clarify S1, S2, S3, S4a, S4b (ONLY the newly added parts highlighted YELLOW)
    replace_runs_in_paragraph_yellow(
        p_met_s1s4,
        [(" S2 dan S4), ", " S2, S4a, dan S4b), ")],
        highlight=True,
    )
    r_s1s4_new = p_met_s1s4.add_run(
        " Secara ringkas, S1 menguji klasifikasi TF-IDF + Logistic Regression, S2 klasifikasi SBERT + "
        "Logistic Regression, S3 pemeringkatan cosine similarity TF-IDF, S4a pemeringkatan cosine similarity "
        "SBERT, dan S4b pemeringkatan skor gabungan SBERT (α = 0,7)."
    )
    r_s1s4_new.font.highlight_color = WD_COLOR_INDEX.YELLOW

    # Tabel 1 (validated — no yellow highlight)
    set_cell_yellow(t1.rows[1].cells[2], "Python (PyMuPDF/python-docx), Regex + spaCy NER, PostgreSQL 16 (pgcrypto)", font_size_pt=8.0, highlight=False)
    set_cell_yellow(t1.rows[2].cells[2], "SBERT (all-MiniLM-L6-v2), LinearSVC/LogReg, Fallback TF-IDF, SHAP", font_size_pt=8.0, highlight=False)
    set_cell_yellow(t1.rows[3].cells[2], "FastAPI, Streamlit (HITL), Docker Compose", font_size_pt=8.0, highlight=False)
    set_cell_yellow(t1.rows[4].cells[2], "Prometheus, Grafana, MLflow, Evidently, Grafana k6, CI (pytest)", font_size_pt=8.0, highlight=False)
    set_cell_yellow(t1.rows[5].cells[2], "Caddy HTTPS, API Key, JWT/RBAC, PostgreSQL TLS + pgcrypto, Audit Log Append-Only", font_size_pt=8.0, highlight=False)

    # P[43]: Protokol Staging in Bab 2 — validated parts unhighlighted; ONLY new S5-PDF-S7b definitions YELLOW
    replace_paragraph_segments(
        p_protokol_stg,
        [
            (
                "Selain pengujian prototipe awal, evaluasi dilanjutkan ke tahap optimasi model dan implementasi "
                "lingkungan staging berbasis kontainer Docker (dengan batas sumber daya setara 2 vCPU) melalui empat "
                "tahapan verifikasi. Pertama, dilakukan eksperimen optimasi model yang dicatat pada MLflow",
                False,
            ),
            (
                ", mencakup S5 (SBERT + LinearSVC hasil tuning), S6 (SBERT + XGBoost hasil tuning), S7a (penggabungan "
                "kategori FINANCE dan ACCOUNTANT menjadi 23 kategori), dan S7b (penggabungan tiga klaster kategori "
                "tumpang tindih menjadi 19 kategori), disertai validasi menyeluruh terhadap seluruh 2.484 berkas PDF "
                "asli pasca-anonimisasi PII untuk model aktif (PDF-S5) dan model taksonomi ringkas (PDF-S7b).",
                True,
            ),
            (
                " Kedua, dijalankan uji beban layanan secara konkuren menggunakan Grafana k6 untuk mengukur "
                "throughput, latensi P95, dan tingkat galat. Ketiga, dilakukan simulasi score drift menggunakan "
                "Evidently dan metrik Population Stability Index (PSI) pada kondisi kontrol, pergeseran domain, dan "
                "teks acak. Keempat, dilaksanakan uji kontrafaktual gender lanjutan pasca-anonimisasi (kondisi U2 "
                "dan U3) serta pengujian otomatis kebocoran PII, keamanan akses, dan kepatuhan HITL pada alur "
                "integrasi berkelanjutan (CI).",
                False,
            ),
        ],
        font_size_pt=10.0,
        bold=False,
        italic=False,
    )

    # ------------------------------------------------------------------
    # 3. Rebuild Bab 3 (Hasil dan Pembahasan) cleanly between
    #    p_hasil_h1 ("Hasil dan Pembahasan") and p_kesimp_h1 ("Kesimpulan")
    # ------------------------------------------------------------------
    # Remove all old fragmented elements strictly between p_hasil_h1 and p_kesimp_h1
    cur_elem = p_hasil_h1._p.getnext()
    while cur_elem is not None and cur_elem is not p_kesimp_h1._p:
        nxt = cur_elem.getnext()
        remove_element(cur_elem)
        cur_elem = nxt

    anchor = p_hasil_h1._p

    # ---- SUB-BAB 3.1: Evaluasi Kinerja Klasifikasi dan Pemeringkatan Model ----
    # Validated elements before Tabel 3: highlight=False
    h31 = insert_styled_paragraph_after(
        doc,
        anchor,
        "Evaluasi Kinerja Klasifikasi dan Pemeringkatan Model",
        style_name="Heading 2",
        highlight=False,
    )
    p31_1 = insert_styled_paragraph_after(
        doc,
        h31._p,
        (
            "Evaluasi klasifikasi dan pemeringkatan dijalankan pada lingkungan komputasi berbasis CPU tanpa GPU "
            "(Python 3.12, scikit-learn 1.6.1, sentence-transformers 4.1.0, MLflow 2.22.0) terhadap 2.481 CV bersih "
            "(1.984 data latih dan 497 data uji terstratifikasi) serta divalidasi ulang secara end-to-end terhadap "
            "seluruh 2.484 berkas PDF asli melalui ekstraksi PyMuPDF (rata-rata "
            f"{fmt_id(pdf_ms, 1)} ms/PDF, 0 gagal ekstraksi) dan anonimisasi PII Regex + spaCy NER (0 kebocoran PII). "
            "Ringkasan faktual kinerja skenario dasar, optimasi model, dan validasi PDF penuh disajikan pada Tabel 3."
        ),
        highlight=False,
    )
    c_t3 = insert_styled_paragraph_after(
        doc,
        p31_1._p,
        "Tabel 3. Perbandingan Kinerja Klasifikasi dan Pemeringkatan Model (Skenario S1 hingga Validasi 2.484 PDF)",
        style_name="Caption",
    )
    t3 = insert_table_after(
        doc,
        c_t3._p,
        ["Skenario", "Jumlah Kategori", "Macro-F1", "Akurasi", "NDCG@10", "P@10"],
        [
            ["S1", "24", fmt_id(s1_f1), fmt_id(s1_acc), "-", "-"],
            ["S2", "24", fmt_id(s2_f1), fmt_id(s2_acc), "-", "-"],
            ["S3", "24", "-", "-", fmt_id(rnk["S3_tfidf_cos"]["ndcg@10"]), fmt_id(rnk["S3_tfidf_cos"]["precision@10"], 2)],
            ["S4a", "24", "-", "-", fmt_id(rnk["S4a_sbert_cos"]["ndcg@10"]), fmt_id(rnk["S4a_sbert_cos"]["precision@10"], 2)],
            ["S4b", "24", "-", "-", fmt_id(rnk["S4b_sbert_combined"]["ndcg@10"]), fmt_id(rnk["S4b_sbert_combined"]["precision@10"], 2)],
            ["S5", "24", fmt_id(s5_f1), fmt_id(s5_acc), "-", "-"],
            ["S6", "24", fmt_id(s6_f1), fmt_id(s6_acc), "-", "-"],
            ["S7a", "23", fmt_id(s7a_f1), fmt_id(s7a_acc), "-", "-"],
            ["S7b", "19", fmt_id(s7b_f1), fmt_id(s7b_acc), "-", "-"],
            ["PDF-S5", "24", fmt_id(pdf_s5_f1), fmt_id(pdf_s5_acc), fmt_id(pdf_s4a_ndcg), fmt_id(pdf_s4a_p10, 2)],
            ["PDF-S7b", "19", fmt_id(pdf_s7b_f1), fmt_id(pdf_s7b_acc), fmt_id(pdf_s4b_ndcg), fmt_id(pdf_s4b_p10, 2)],
            ["Target", "-", "≥ 0,80", "-", "≥ 0,75", "-"],
        ],
        col_widths_cm=[1.35, 1.35, 1.30, 1.20, 1.45, 1.05],
        col_aligns=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size_pt=7.5,
        bold_last_row=True,
    )
    p31_2 = insert_styled_paragraph_after(
        doc,
        t3._tbl,
        (
            f"Berdasarkan Tabel 3, pendekatan SBERT secara konsisten mengungguli baseline TF-IDF dengan peningkatan "
            f"Macro-F1 sebesar {fmt_id(s2_f1 - s1_f1)} poin pada 24 kategori (S2 vs S1) dan peningkatan NDCG@10 "
            f"sebesar 0,0425 poin (S4a vs S3) hingga 0,0505 poin pada skor gabungan S4b "
            f"({fmt_id(rnk['S4b_sbert_combined']['ndcg@10'])}). Pada tahap optimasi model, SBERT + LinearSVC hasil "
            f"tuning (S5, C = 1,0, class_weight = balanced) memperoleh akurasi tertinggi pada 24 kategori "
            f"({fmt_id(s5_acc)}, Macro-F1 {fmt_id(s5_f1)}) sehingga dipilih sebagai model serving aktif, sedangkan "
            f"XGBoost (S6) hanya mencapai Macro-F1 {fmt_id(s6_f1)}. Penyederhanaan taksonomi kategori tumpang tindih "
            f"meningkatkan Macro-F1 menjadi {fmt_id(s7a_f1)} pada 23 kategori (S7a) dan {fmt_id(s7b_f1)} dengan "
            f"akurasi {fmt_id(s7b_acc)} pada 19 kategori (S7b). Validasi menyeluruh terhadap seluruh 2.484 PDF asli "
            f"pasca-anonimisasi menghasilkan tepat {pdf_n_valid} CV valid dengan performa yang sejalan (PDF-S5 akurasi "
            f"{fmt_id(pdf_s5_acc)} dan NDCG@10 S4a {fmt_id(pdf_s4a_ndcg)}; PDF-S7b akurasi {fmt_id(pdf_s7b_acc)} dan "
            f"NDCG@10 S4b {fmt_id(pdf_s4b_ndcg)}), memastikan tidak ada bias degradasi akibat ekstraksi PDF maupun "
            "anonimisasi PII."
        ),
    )
    fig2 = insert_figure_box_after(
        doc,
        p31_2._p,
        caption_text="Gambar 2. Matriks Kebingungan Ternormalisasi Klasifikasi SBERT 24 Kategori (pasangan paling tertukar: ACCOUNTANT ↔ FINANCE = 9 galat mutual).",
        image_path=ROOT / "models" / "confusion_sbert.png",
        width_cm=7.4,
    )
    p31_3 = insert_styled_paragraph_after(
        doc,
        fig2._tbl,
        (
            "Pemeriksaan per kategori pada Gambar 2 menunjukkan ketimpangan performa antar kategori. Kategori dengan "
            "kosakata teknis khas dan dukungan sampel memadai mencapai F1 di atas 0,80, yaitu HR (0,89), DESIGNER "
            "(0,86), CHEF (0,82), dan AGRICULTURE (0,81). Sebaliknya, kategori berjumlah sampel kecil atau memiliki "
            "irisan kompetensi memperoleh F1 rendah, seperti BPO (0,20; 4 data uji), CONSULTANT (0,30), dan AUTOMOBILE "
            "(0,40), dengan kesalahan dominan berupa 38% CV FINANCE diprediksi sebagai ACCOUNTANT, 24% CV ARTS sebagai "
            "TEACHER, serta CV CONSULTANT tersebar ke BUSINESS-DEVELOPMENT (17%) dan ACCOUNTANT (13%)."
        ),
    )

    # ---- SUB-BAB 3.2: Implementasi Lingkungan Staging, Uji Beban, dan Pemantauan Drift ----
    h32 = insert_styled_paragraph_after(
        doc,
        p31_3._p,
        "Implementasi Lingkungan Staging, Uji Beban, dan Pemantauan Drift",
        style_name="Heading 2",
    )
    p32_1 = insert_styled_paragraph_after(
        doc,
        h32._p,
        (
            "Arsitektur lima lapisan diimplementasikan pada enam kontainer Docker aktif: cv-proxy (Caddy 2 HTTPS "
            "dengan TLS internal, pengalihan HTTP :80 → 308, dan pemblokiran /metrics eksternal → 403), cv-api "
            "(FastAPI + Uvicorn, dibatasi 2 vCPU dan 4 GB RAM), cv-ui (antarmuka HITL Streamlit tanpa PyTorch), "
            "cv-postgres (PostgreSQL 16 dengan koneksi TLS wajib, enkripsi pgcrypto pada kolom clean_text, peran "
            "cv_app append-only pada audit_logs, dan peran cv_auditor read-only), cv-prometheus, serta cv-grafana. "
            "Optimasi ekstraksi PDF menggunakan PyMuPDF memangkas waktu pemrosesan end-to-end PDF multi-halaman pada "
            "kontainer 2 vCPU dari 6,47 detik/PDF (pdfplumber) menjadi 2,50 detik/PDF (~2,6× lebih cepat) disertai "
            "perhitungan peringkat dinamis berbasis SQL. Seluruh 497 PDF uji teranonimkan dimuat ke basis data staging "
            "untuk menyajikan Dashboard Perekrut (KPI Metric Cards, Top-10 Stacked Bar, Histogram Skor, Probabilitas "
            "Top-3 Kategori, Local SHAP & Skill Checklist, Donut Chart HITL) dan Tab Analitik Fairness (Gambar 3)."
        ),
    )
    fig3 = insert_figure_box_after(
        doc,
        p32_1._p,
        caption_text="Gambar 3. Antarmuka Dashboard Perekrut & Analitik Fairness Streamlit (https://localhost) dan Dashboard Operasional & MLOps Grafana (http://localhost:3000/d/cv-match-staging).",
        placeholder_text="[SISIPKAN TANGKAPAN LAYAR DASHBOARD STREAMLIT & GRAFANA DI KOTAK INI]",
    )
    p32_2 = insert_styled_paragraph_after(
        doc,
        fig3._tbl,
        (
            "Evaluasi efisiensi komputasi mencakup dua lapis pengukuran, yakni latensi inferensi teks pada 100 CV uji "
            "di CPU lokal (dengan tarif komputasi Rp1.500/jam) serta uji beban konkuren end-to-end menggunakan "
            "Grafana k6 selama 60 detik per tingkat beban (5, 10, dan 20 pengguna konkuren) pada kontainer cv-api "
            "2 vCPU dengan pengiriman metrik langsung ke Prometheus dan Grafana. Hasilnya disajikan pada Tabel 4."
        ),
    )
    c_t4 = insert_styled_paragraph_after(
        doc,
        p32_2._p,
        "Tabel 4. Efisiensi Inferensi CPU (100 CV Uji) dan Hasil Uji Beban Konkuren Grafana k6 pada Kontainer Staging 2 vCPU",
        style_name="Caption",
    )
    t4 = insert_table_after(
        doc,
        c_t4._p,
        ["Skenario", "Rata2 (dtk)", "P95 (dtk)", "Throughput / Biaya", "Galat"],
        [
            ["TF-IDF (100 CV)", fmt_id(lat["batch_latency_sec_per_cv"]["tfidf"], 4), "-", f"Rp{fmt_id(lat['estimated_cost_idr_per_1000_cv']['tfidf_batch'], 2)} / 1.000 CV", "0,00%"],
            ["SBERT Online (100 CV)", fmt_id(lat["online_single_cv_sbert_sec"]["mean"], 4), fmt_id(lat["online_single_cv_sbert_sec"]["p95"], 4), f"Rp{fmt_id(lat['estimated_cost_idr_per_1000_cv']['sbert_online_single'], 2)} / 1.000 CV", "0,00%"],
            ["SBERT Batch (100 CV)", fmt_id(lat["batch_latency_sec_per_cv"]["sbert"], 4), "-", f"Rp{fmt_id(lat['estimated_cost_idr_per_1000_cv']['sbert_batch'], 2)} / 1.000 CV", "0,00%"],
            ["k6 5 VUs (210 CV)", fmt_id(k6["u5"]["latency_avg_sec"], 3), fmt_id(k6["u5"]["latency_p95_sec"], 3), f"{fmt_id(k6['u5']['throughput_cv_per_sec'], 3)} CV/dtk", fmt_id(k6["u5"]["http_req_failed_pct"], 2) + "%"],
            ["k6 10 VUs (223 CV)", fmt_id(k6["u10"]["latency_avg_sec"], 3), fmt_id(k6["u10"]["latency_p95_sec"], 3), f"{fmt_id(k6['u10']['throughput_cv_per_sec'], 3)} CV/dtk", fmt_id(k6["u10"]["http_req_failed_pct"], 2) + "%"],
            ["k6 20 VUs (235 CV)", fmt_id(k6["u20"]["latency_avg_sec"], 3), fmt_id(k6["u20"]["latency_p95_sec"], 3), f"{fmt_id(k6['u20']['throughput_cv_per_sec'], 3)} CV/dtk", fmt_id(k6["u20"]["http_req_failed_pct"], 2) + "%"],
        ],
        col_widths_cm=[2.15, 1.15, 1.10, 2.30, 1.00],
        col_aligns=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size_pt=7.5,
    )
    p32_3 = insert_styled_paragraph_after(
        doc,
        t4._tbl,
        (
            f"Tabel 4 menunjukkan inferensi teks SBERT hanya membutuhkan {fmt_id(lat['online_single_cv_sbert_sec']['mean'], 4)} "
            f"detik/CV (estimasi Rp{fmt_id(lat['estimated_cost_idr_per_1000_cv']['sbert_online_single'], 2)} per 1.000 CV), "
            "jauh di bawah target 1,00 detik. Pada uji beban Grafana k6, kontainer 2 vCPU mempertahankan throughput "
            f"stabil antara {fmt_id(k6['u5']['throughput_cv_per_sec'], 2)} hingga {fmt_id(k6['u20']['throughput_cv_per_sec'], 2)} "
            "CV/detik (~13.200 CV/jam) dengan 0,00% galat dan pemakaian memori stabil ~520 MB (12,69% dari batas 4 GB). "
            "Sementara itu, pemantauan kualitas distribusi skor melalui simulasi score drift (batch 80 CV terhadap "
            "2.485 skor referensi, ambang peringatan PSI > 0,20) disajikan pada Tabel 5."
        ),
    )
    c_t5 = insert_styled_paragraph_after(
        doc,
        p32_3._p,
        "Tabel 5. Hasil Simulasi Score Drift Menggunakan Evidently dan Prometheus PSI (10 Bin Kuantil, Ambang > 0,20)",
        style_name="Caption",
    )
    t5 = insert_table_after(
        doc,
        c_t5._p,
        ["Kondisi", "Skor", "Rata2", "PSI", "Status Drift"],
        [
            ["Kontrol (Domain Sama)", str(d_ctrl["n_scores"]), fmt_id(d_ctrl["score_mean"]), fmt_id(d_ctrl["psi"]), "Normal (0% Evidently)"],
            ["Pergeseran Domain", str(d_shift["n_scores"]), fmt_id(d_shift["score_mean"]), fmt_id(d_shift["psi"]), "Drift Aktif (100%)"],
            ["Teks Acak (80 kata)", str(d_rand["n_scores"]), fmt_id(d_rand["score_mean"]), fmt_id(d_rand["psi"]), "Drift Aktif (100%)"],
        ],
        col_widths_cm=[2.20, 0.90, 1.15, 1.15, 2.30],
        col_aligns=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
        font_size_pt=7.5,
    )

    # ---- SUB-BAB 3.3: Audit Keadilan Kontrafaktual, Tata Kelola AI, dan Validasi Hipotesis ----
    h33 = insert_styled_paragraph_after(
        doc,
        t5._tbl,
        "Audit Keadilan Kontrafaktual, Tata Kelola AI, dan Validasi Hipotesis",
        style_name="Heading 2",
    )
    p33_1 = insert_styled_paragraph_after(
        doc,
        h33._p,
        (
            "Pengujian keadilan kontrafaktual gender terhadap 60 sampel CV uji pada lima lowongan dilakukan dalam "
            "tiga kondisi: U1 (pra-anonimisasi), U2 (pasca-anonimisasi PII), dan U3 (pasca-anonimisasi dengan "
            "penukaran istilah berbau gender tidak langsung seperti waiter/waitress, chairman/chairwoman, dan "
            "fraternity/sorority). Hasil selengkapnya dirangkum pada Tabel 6."
        ),
    )
    c_t6 = insert_styled_paragraph_after(
        doc,
        p33_1._p,
        "Tabel 6. Hasil Uji Keadilan Kontrafaktual Gender (60 CV × 5 Lowongan)",
        style_name="Caption",
    )
    t6 = insert_table_after(
        doc,
        c_t6._p,
        ["Kondisi", "ΔCF Rata2", "ΔCF Maks", "Flip (%)", "Keterangan"],
        [
            ["U1 LogReg (S2)", fmt_id(u1_poc["delta_cf_mean"]), fmt_id(u1_poc["delta_cf_max"]), f"{fmt_id(u1_poc['class_flip_pct'], 2)}% (4/60)", "Rentan atribut nama"],
            ["U1 LinearSVC (S5)", fmt_id(u1_imp["delta_cf_mean"]), fmt_id(u1_imp["delta_cf_max"]), f"{fmt_id(u1_imp['class_flip_pct'], 2)}% (2/60)", "Lebih stabil dari S2"],
            ["U2 Pasca-Anonim", fmt_id(u2["delta_cf_mean"]), fmt_id(u2["delta_cf_max"]), f"{fmt_id(u2['class_flip_pct'], 2)}% (0/60)", "Lulus uji regresi CI"],
            ["U3 Gender Residual", fmt_id(u3["delta_cf_mean"]), fmt_id(u3["delta_cf_max"]), f"{fmt_id(u3['class_flip_pct'], 2)}% (1/60)", "Sinyal tak langsung"],
            ["Target (H4)", "≤ 0,02", "-", "0%", "Dipantau berkala"],
        ],
        col_widths_cm=[1.95, 1.20, 1.20, 1.45, 1.90],
        col_aligns=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
        font_size_pt=7.5,
        bold_last_row=True,
    )
    p33_2 = insert_styled_paragraph_after(
        doc,
        t6._tbl,
        (
            "Seluruh pengujian otomatis pada alur CI (pytest: test_pii.py, test_fairness.py, test_security.py, dan "
            "test_hitl.py) lulus penuh (8/8), memverifikasi ketiadaan kebocoran PII, penolakan 401 tanpa API Key, "
            "penolakan 403 atas pelanggaran peran RBAC, serta larangan penolakan otomatis maupun penyimpanan keputusan "
            "tanpa alasan tertulis (ditolak 422). Berdasarkan seluruh hasil pengujian pada Sub-bab 3.1 hingga 3.3, "
            "status akhir validasi keempat hipotesis arsitektur (H1–H4) disajikan pada Tabel 7, diikuti pemetaan "
            "kontrol risiko aktual pada Tabel 8 dan spesifikasi Model Card CV-Match v1.1-staging pada Tabel 9."
        ),
    )
    c_t7 = insert_styled_paragraph_after(
        doc,
        p33_2._p,
        "Tabel 7. Status Validasi Hipotesis Arsitektur dan Implikasi Desain",
        style_name="Caption",
    )
    t7 = insert_table_after(
        doc,
        c_t7._p,
        ["Kode", "Status", "Temuan Faktual", "Implikasi"],
        [
            ["H1 (F1 ≥ 0,80)", "Belum tercapai", f"S5 {fmt_id(s5_f1)} (acc {fmt_id(s5_acc)}); S7b 19 kat. {fmt_id(s7b_f1)} (acc {fmt_id(s7b_acc)})", "Fine-tuning encoder SBERT & penyelarasan taksonomi"],
            ["H2 (NDCG ≥ 0,75)", "Belum tercapai", f"S4b {fmt_id(rnk['S4b_sbert_combined']['ndcg@10'])} (PDF S4a {fmt_id(pdf_s4a_ndcg)}); label sintetis", "Kalibrasi α dengan shortlist perekrut nyata"],
            ["H3 (CPU ≤ 1 dtk)", "Tercapai", f"Teks {fmt_id(lat['online_single_cv_sbert_sec']['mean'], 2)} dtk/CV; k6 {fmt_id(k6['u20']['throughput_cv_per_sec'], 2)} CV/dtk (galat 0%)", "CPU internal dipertahankan; skalakan replika >20 VUs"],
            ["H4 (ΔCF ≤ 0,02)", "Tercapai (U2)", f"U2 0,0000 & flip 0%; U3 residual flip {fmt_id(u3['class_flip_pct'], 2)}%", "Anonimisasi wajib di CI & audit atribut residual"],
        ],
        col_widths_cm=[1.25, 1.35, 2.65, 2.45],
        font_size_pt=7.5,
    )
    c_t8 = insert_styled_paragraph_after(
        doc,
        t7._tbl,
        "Tabel 8. Ringkasan Risk Register AI Prioritas dan Kontrol Mitigasi Terverifikasi",
        style_name="Caption",
    )
    t8_rr = insert_table_after(
        doc,
        c_t8._p,
        ["ID", "Risiko", "Level", "Kontrol Mitigasi Staging"],
        [
            ["R1", "Bias demografis / gender", "Tinggi", "Anonimisasi PII pra-embedding (Regex + spaCy NER), audit kontrafaktual U1-U3 di CI, HITL"],
            ["R5", "Automation bias perekrut", "Tinggi", "Larangan tolak otomatis, alasan wajib (422 jika kosong), review_seconds di audit_logs append-only, banner UU PDP"],
            ["R2", "Kebocoran data pribadi (PII)", "Sedang", "Proses di memori tanpa raw file, Caddy HTTPS, API Key (401), JWT/RBAC (403), PostgreSQL TLS + pgcrypto, DSR, retensi 12 bln, CI test_pii.py"],
            ["R3", "Kandidat terlewat luar Top-20", "Sedang", "Endpoint & tab Tinjauan Sampel Acak luar Top-20 (is_random_sample), Skill Checklist & Local SHAP"],
            ["R4", "Score/domain drift", "Sedang", "Pantau Prometheus/Grafana (PSI > 0,20; CPU/RAM), Evidently berkala, fallback TF-IDF, retraining jika kesepakatan Top-10 < 60%"],
        ],
        col_widths_cm=[0.65, 1.75, 1.00, 4.30],
        col_aligns=[
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
        font_size_pt=7.5,
    )
    c_t9 = insert_styled_paragraph_after(
        doc,
        t8_rr._tbl,
        "Tabel 9. Ringkasan Model Card CV-Match v1.1-staging",
        style_name="Caption",
    )
    t9_mc = insert_table_after(
        doc,
        c_t9._p,
        ["Elemen", "Spesifikasi Staging"],
        [
            ["Identitas & arsitektur", "CV-Match v1.1-staging; SBERT all-MiniLM-L6-v2 (384-d) + LinearSVC tuned (S5) + fallback TF-IDF (S1) + skor gabungan α = 0,7; 6 kontainer Docker (2 vCPU / 4 GB)"],
            ["Tujuan & pengguna", "Membantu perekrut terlatih melakukan kategorisasi dan pemeringkatan awal CV terhadap deskripsi lowongan (HITL)"],
            ["Penggunaan terlarang", "Penolakan otomatis, keputusan penerimaan akhir, penilaian kepribadian, dan pemantauan kinerja karyawan"],
            ["Batasan utama", "Dataset Inggris (2.484 PDF -> 2.481 CV), label ranking sintetis, uji beban laptop 2 vCPU, audit fairness terbatas gender (60 CV)"],
            ["Pengawasan & kepatuhan", "RBAC 4 peran (admin/DPO, hiring_manager, recruiter, validator), audit_logs append-only, dasbor Grafana 11 panel, CI pytest (AC-1 s.d. AC-7)"],
        ],
        col_widths_cm=[1.90, 5.80],
        font_size_pt=7.5,
    )

    # ---- SUB-BAB 3.4: Pembahasan dan Keterbatasan ----
    h34 = insert_styled_paragraph_after(
        doc,
        t9_mc._tbl,
        "Pembahasan dan Keterbatasan",
        style_name="Heading 2",
    )
    p34_1 = insert_styled_paragraph_after(
        doc,
        h34._p,
        (
            "Temuan evaluasi model pada Tabel 3 dan Gambar 2 memperlihatkan dua implikasi teknis utama. Pertama, "
            "keunggulan SBERT atas baseline TF-IDF menegaskan manfaat representasi vektor padat dalam menangkap "
            "kedekatan makna lintas kosakata CV dan lowongan, sejalan dengan studi pencocokan semantik sebelumnya. "
            "Pada ruang embedding 384 dimensi yang dinormalisasi L2, klasifier linear (Logistic Regression S2 dan "
            "LinearSVC S5) secara konsisten mengungguli XGBoost (S6), menandakan bahwa pemisahan semantik antar "
            "kategori pekerjaan cenderung bersifat linear sehingga peningkatan kompleksitas pohon tanpa fine-tuning "
            "encoder tidak memperbaiki Macro-F1. Kedua, lonjakan kinerja pada S7a dan S7b mengonfirmasi bahwa "
            "ambiguitas taksonomi dataset publik (misalnya irisan FINANCE–ACCOUNTANT) dan jumlah sampel minoritas "
            "(seperti BPO) merupakan pembatas utama pencapaian H1, sejalan dengan saran Suh dan Zaber serta Jirjees "
            "et al. mengenai perlunya penyelarasan kategori jabatan dan fine-tuning domain. Selain itu, konsistensi "
            "hasil validasi pada seluruh 2.484 berkas PDF asli pasca-anonimisasi membuktikan bahwa penghapusan PII "
            "tidak merusak sinyal semantik kompetensi, sementara skor gabungan (Persamaan 3) mendukung temuan "
            "Vanetik dan Kogan serta Shao et al. dalam menghadirkan pemeringkatan yang lebih transparan."
        ),
    )
    p34_2 = insert_styled_paragraph_after(
        doc,
        p34_1._p,
        (
            "Dari sisi kesiapan operasional, latensi inferensi teks SBERT pada CPU (~0,23 detik/CV) sejalan dengan "
            "temuan Deshmukh dan Raut (~0,233 detik/CV) serta menunjukkan bahwa perusahaan skala menengah dapat "
            "mengoperasikan sistem semantik secara mandiri tanpa GPU maupun biaya per token API LLM komersial, "
            "sebagaimana disoroti Rigotti dan Fosch-Villaronga. Hasil uji beban Grafana k6 pada kontainer 2 vCPU "
            "(Tabel 4) memperlihatkan titik jenuh throughput di kisaran ~3,67 CV/detik dengan 0% galat dan konsumsi "
            "RAM rendah (~520 MB); peningkatan latensi P95 pada 20 pengguna konkuren (6,57 detik) disebabkan antrean "
            "CPU satu worker sehingga beban puncak yang lebih besar dapat diatasi langsung melalui penskalaan "
            "horizontal replika cv-api. Keberhasilan deteksi score drift (Tabel 5) juga membuktikan bahwa indikator "
            "PSI 10 bin yang terhubung ke Prometheus dan Grafana cukup sensitif untuk membedakan fluktuasi normal "
            "(PSI 0,0174) dari pergeseran domain ekstrem (PSI 3,1840) secara waktu nyata."
        ),
    )
    p34_3 = insert_styled_paragraph_after(
        doc,
        p34_2._p,
        (
            "Pada dimensi keadilan dan tata kelola (Tabel 6–9), perbedaan antara kondisi U1, U2, dan U3 memberikan "
            "pelajaran metodologis yang krusial. Pergeseran prediksi kelas pada U1 memperkuat temuan Peña et al. "
            "dan Schellaert et al. bahwa model pralatih membawa asosiasi gender tersembunyi sehingga anonimisasi PII "
            "wajib dijalankan sebelum penyimpanan dan embedding. Meskipun kondisi U2 menghasilkan ΔCF = 0,0000 dan "
            "perubahan kelas 0%, nilai nol tersebut muncul secara konstruksi karena teks menjadi identik setelah "
            "nama dan kata ganti dihapus; oleh karena itu U2 berfungsi sebagai uji regresi kelengkapan anonimisasi "
            "pada CI, bukan jaminan bebas bias mutlak. Hal ini dibuktikan oleh U3, di mana istilah gender tidak "
            "langsung masih memicu pergeseran kelas 1,67%. Selaras dengan kajian Wilson et al., Fabris et al., dan "
            "Hofeditz et al., mitigasi bias dan automation bias karenanya ditegakkan secara berlapis melalui "
            "pengawasan HITL: larangan penolakan otomatis, alasan tertulis wajib pada audit_logs append-only, "
            "pencatatan durasi tinjau (review_seconds), tampilan Skill Checklist, serta peninjauan sampel acak di "
            "luar 20 peringkat teratas guna memenuhi amanat UU PDP dan SE Menkominfo Nomor 9 Tahun 2023."
        ),
    )
    insert_styled_paragraph_after(
        doc,
        p34_3._p,
        (
            "Penelitian ini tetap memiliki lima keterbatasan utama yang perlu dicermati. Pertama, uji beban Grafana "
            "k6 dijalankan pada laptop lokal berbatas kontainer 2 vCPU dan bukan pada peladen staging produksi "
            "terpisah. Kedua, nilai NDCG@10 masih bertumpu pada label relevansi sintetis yang berbagi daftar "
            "keterampilan wajib dengan komponen Cskill, sehingga perlu dikalibrasi ulang menggunakan keputusan "
            "shortlist perekrut profesional. Ketiga, audit kontrafaktual baru mencakup dimensi gender pada 60 CV "
            "dan belum menguji atribut usia, institusi pendidikan, atau jeda karier. Keempat, ambang pemicu "
            "retraining R4 (< 60% kesepakatan perekrut) masih memakai definisi kerja proporsi kandidat Top-10 yang "
            "di-shortlist. Kelima, dataset dan model NER spaCy (en_core_web_sm) berbahasa Inggris sehingga belum "
            "diuji pada CV berbahasa Indonesia atau dwibahasa."
        ),
    )

    # ------------------------------------------------------------------
    # 4. Kesimpulan (zero PoC, synchronized with Bab 3)
    # ------------------------------------------------------------------
    replace_paragraph_yellow(
        p_kesimp_1,
        (
            "Penelitian ini berhasil merancang, mengimplementasikan, dan memvalidasi arsitektur solusi AI lima "
            "lapisan berbasis Sentence-BERT (CV-Match v1.1-staging) pada lingkungan staging berbasis enam kontainer "
            "Docker untuk klasifikasi kategori pekerjaan dan pemeringkatan CV otomatis. Arsitektur ini mengintegrasikan "
            "ekstraksi in-memory (PyMuPDF/python-docx) dan anonimisasi PII wajib (Regex + spaCy NER), basis data "
            "PostgreSQL 16 (TLS, pgcrypto, RBAC cv_app append-only dan cv_auditor), layanan inferensi FastAPI dan "
            "antarmuka HITL Streamlit di balik Caddy HTTPS, pemantauan Prometheus dan Grafana dengan uji beban Grafana "
            "k6 serta simulasi drift Evidently, dan tata kelola yang mengacu pada NIST AI RMF 1.0, ISO/IEC 42001:2023, "
            "UU PDP, serta SE Menkominfo Nomor 9 Tahun 2023. Evaluasi terhadap 2.481 CV bersih dan validasi end-to-end "
            f"seluruh 2.484 berkas PDF asli ({pdf_n_valid} CV teranonimkan) membuktikan SBERT mengungguli TF-IDF pada "
            f"klasifikasi (S5 LinearSVC akurasi {fmt_id(s5_acc)}, S7b 19 kelas Macro-F1 {fmt_id(s7b_f1)} dan akurasi "
            f"{fmt_id(s7b_acc)}) maupun pemeringkatan (NDCG@10 S4b {fmt_id(rnk['S4b_sbert_combined']['ndcg@10'])}, "
            f"PDF anonim S4a {fmt_id(pdf_s4a_ndcg)}). Hipotesis H3 (latensi CPU "
            f"{fmt_id(lat['online_single_cv_sbert_sec']['mean'], 2)} detik/CV, estimasi Rp94,14/1.000 CV, "
            f"throughput k6 hingga {fmt_id(k6['u20']['throughput_cv_per_sec'], 2)} CV/detik dengan 0% galat) dan "
            f"H4 pada kondisi U2 (ΔCF = 0,0000; flip 0% pasca-anonimisasi, dengan catatan sinyal gender residual U3 "
            f"{fmt_id(u3['class_flip_pct'], 2)}%) terbukti terpenuhi, sedangkan H1 dan H2 belum mencapai ambang "
            "produksi (0,80 dan 0,75). Seluruh pengujian CI (8/8) dan deteksi score drift (kontrol PSI "
            f"{fmt_id(d_ctrl['psi'])} vs pergeseran domain PSI {fmt_id(d_shift['psi'], 2)}) lulus verifikasi."
        ),
    )

    replace_paragraph_yellow(
        p_kesimp_2,
        (
            "Secara praktis, implementasi staging lima lapisan, dasbor analitik HITL dan MLOps, Risk Register, "
            "serta Model Card v1.1-staging dapat dijadikan cetak biru operasional bagi perusahaan skala menengah untuk "
            "menerapkan penyaringan CV berbantuan AI secara transparan, hemat biaya tanpa ketergantungan API LLM "
            "pihak ketiga, dan patuh regulasi. Untuk pengembangan menuju produksi penuh, penelitian selanjutnya perlu "
            "difokuskan pada fine-tuning model embedding multibahasa menggunakan korpus CV berbahasa Indonesia dan "
            "Inggris guna mencapai target H1 (≥ 0,80), kalibrasi bobot α dan evaluasi NDCG@10 menggunakan umpan balik "
            "shortlist perekrut profesional guna mencapai target H2 (≥ 0,75), integrasi OCR untuk CV hasil pindaian, "
            "serta perluasan audit fairness ke atribut usia, pendidikan, dan jeda karier pada peladen staging terpisah."
        ),
    )

    # ------------------------------------------------------------------
    # 5. Remove irrelevant SNATI template boilerplate
    # ------------------------------------------------------------------
    remove_element(p_ucapan_h._p)
    remove_element(p_ucapan_b._p)
    for p_note in p_template_notes:
        remove_element(p_note._p)

    doc.save(str(OUT_DOCX))
    return OUT_DOCX


if __name__ == "__main__":
    out = build_revised_journal()
    print("Generated SNATI-restructured revised journal docx:", out)
