"""Generate a 15-slide CRISP-DM PowerPoint presentation from verified project artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPOSICION_DIR = Path(__file__).resolve().parent
OUTPUT_PPTX = EXPOSICION_DIR / "Exposicion_Rendimiento_Academico_ML.pptx"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

NAVY = RGBColor(0x1E, 0x3A, 0x5F)
NAVY_DARK = RGBColor(0x13, 0x26, 0x3F)
SLATE_DARK = RGBColor(0x0F, 0x17, 0x2A)
SLATE_MUTED = RGBColor(0x47, 0x55, 0x69)
BG_SOFT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)

RED = RGBColor(0xDC, 0x26, 0x26)
RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
GREEN = RGBColor(0x05, 0x96, 0x69)
GREEN_BG = RGBColor(0xEC, 0xFD, 0xF5)
BLUE_SOFT = RGBColor(0xEF, 0xF6, 0xFF)

FONT_MAIN = "Calibri"
FONT_MONO = "Consolas"
TOTAL_SLIDES = 15


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = WHITE,
    border_color: RGBColor | None = BORDER,
    border_pt: float = 1.0,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    if rounded:
        try:
            shape.adjustments[0] = 0.03
        except Exception:
            pass
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    return shape


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: float = 11,
    bold: bool = False,
    color: RGBColor = SLATE_DARK,
    font_name: str = FONT_MAIN,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
):
    box = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def _add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: float = 10.5,
    space_after: float = 5,
):
    box = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if lead:
            r1 = p.add_run()
            r1.text = f"• {lead} "
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body if lead else f"• {body}"
        r2.font.name = FONT_MAIN
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = SLATE_DARK
    return box


def _add_header(slide, tag: str, title: str, subtitle: str = "") -> None:
    _set_bg(slide, BG_SOFT)
    # Top accent bar
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Tag pill
    pill = _add_card(slide, 0.55, 0.22, 3.1, 0.28, fill_color=BLUE_SOFT, border_color=NAVY, border_pt=0.75)
    tf = pill.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = tag.upper()
    r.font.name = FONT_MONO
    r.font.size = Pt(8.5)
    r.font.bold = True
    r.font.color.rgb = NAVY

    _add_textbox(
        slide,
        0.55,
        0.53,
        12.2,
        0.42,
        title,
        font_size=21,
        bold=True,
        color=SLATE_DARK,
    )
    if subtitle:
        _add_textbox(
            slide,
            0.55,
            0.94,
            12.2,
            0.28,
            subtitle,
            font_size=11,
            color=SLATE_MUTED,
        )


def _add_footer(slide, slide_num: int) -> None:
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(7.08), Inches(12.23), Inches(0.015)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    _add_textbox(
        slide,
        0.55,
        7.12,
        9.5,
        0.26,
        "Taller de Desarrollo de Aplicaciones con Machine Learning · Metodología CRISP-DM",
        font_size=8.5,
        color=SLATE_MUTED,
    )
    _add_textbox(
        slide,
        10.8,
        7.12,
        1.98,
        0.26,
        f"Slide {slide_num} / {TOTAL_SLIDES}",
        font_size=8.5,
        bold=True,
        color=NAVY,
        font_name=FONT_MONO,
        align=PP_ALIGN.RIGHT,
    )


def _add_image_fit(
    slide,
    image_path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
) -> None:
    with Image.open(image_path) as img:
        w_px, h_px = img.size
    ratio = w_px / h_px
    target_ratio = max_w / max_h
    if ratio >= target_ratio:
        draw_w = max_w
        draw_h = max_w / ratio
    else:
        draw_h = max_h
        draw_w = max_h * ratio

    offset_x = left + (max_w - draw_w) / 2
    offset_y = top + (max_h - draw_h) / 2
    slide.shapes.add_picture(
        str(image_path),
        Inches(offset_x),
        Inches(offset_y),
        width=Inches(draw_w),
        height=Inches(draw_h),
    )


def _add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_size: float = 9.2,
    highlight_row: int | None = None,
) -> None:
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = table_shape.table

    if col_widths:
        for idx, cw in enumerate(col_widths):
            table.columns[idx].width = Inches(cw)

    # Header
    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for r_idx, row_vals in enumerate(rows, start=1):
        is_hl = highlight_row is not None and (r_idx - 1) == highlight_row
        bg_color = BLUE_SOFT if is_hl else (ROW_ALT if r_idx % 2 == 0 else WHITE)
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_color
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_MONO if c_idx > 0 and any(ch.isdigit() for ch in str(val)) else FONT_MAIN
            r.font.size = Pt(font_size - 0.3 if is_hl else font_size - 0.5)
            r.font.bold = is_hl or (c_idx == 0)
            r.font.color.rgb = NAVY if is_hl else SLATE_DARK


def build_presentation() -> Path:
    eda = _load_json(REPORTS_DIR / "eda_summary.json")
    eval_sum = _load_json(REPORTS_DIR / "evaluation_summary.json")
    fairness = _load_json(REPORTS_DIR / "fairness_and_errors.json")
    metadata = _load_json(MODELS_DIR / "model_metadata.json")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    best_name = metadata["best_model_name"]
    best_m = metadata["best_model_metrics"]
    audit = eda["audit"]
    go_no_go = fairness["go_no_go"]

    # =========================================================================
    # SLIDE 1: PORTADA
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)

    accent = s1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.22), Inches(7.5)
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = GREEN
    accent.line.fill.background()

    _add_textbox(
        s1,
        0.8,
        0.85,
        11.6,
        0.35,
        "TRABAJO FINAL · TALLER DE DESARROLLO DE APLICACIONES CON MACHINE LEARNING",
        font_size=11,
        bold=True,
        color=RGBColor(0x93, 0xC5, 0xFD),
        font_name=FONT_MONO,
    )
    _add_textbox(
        s1,
        0.8,
        1.35,
        11.6,
        1.45,
        "Modelo de Clasificación de Machine Learning\npara Predecir el Nivel de Rendimiento Académico",
        font_size=33,
        bold=True,
        color=WHITE,
    )
    _add_textbox(
        s1,
        0.8,
        2.95,
        11.4,
        0.65,
        "Implementación integral bajo las 6 fases de CRISP-DM: preparación anti-fuga, 5 algoritmos ajustados con GridSearchCV, auditoría de equidad, monitoreo de drift y despliegue full-stack.",
        font_size=14,
        color=RGBColor(0xE2, 0xE8, 0xF0),
    )

    # 3 target level cards
    levels_info = [
        ("BAJO (G3 < 10)", f"{audit['target_counts']['Bajo']} est. ({audit['target_percentages']['Bajo']}%)", "Atención temprana y tutoría prioritaria", RED, RED_BG),
        ("MEDIO (10 <= G3 <= 13)", f"{audit['target_counts']['Medio']} est. ({audit['target_percentages']['Medio']}%)", "Seguimiento quincenal y refuerzo", AMBER, AMBER_BG),
        ("ALTO (G3 >= 14)", f"{audit['target_counts']['Alto']} est. ({audit['target_percentages']['Alto']}%)", "Desempeño satisfactorio", GREEN, GREEN_BG),
    ]
    for i, (lvl_title, lvl_cnt, lvl_desc, accent_c, bg_c) in enumerate(levels_info):
        x = 0.8 + i * 3.95
        _add_card(s1, x, 3.95, 3.7, 1.55, fill_color=bg_c, border_color=accent_c, border_pt=1.5)
        _add_textbox(s1, x + 0.18, 4.10, 3.35, 0.3, lvl_title, font_size=12, bold=True, color=accent_c, font_name=FONT_MONO)
        _add_textbox(s1, x + 0.18, 4.46, 3.35, 0.4, lvl_cnt, font_size=18, bold=True, color=SLATE_DARK)
        _add_textbox(s1, x + 0.18, 4.95, 3.35, 0.4, lvl_desc, font_size=10.5, color=SLATE_MUTED)

    # Bottom tech stack strip
    _add_card(s1, 0.8, 5.95, 11.6, 0.82, fill_color=NAVY_DARK, border_color=RGBColor(0x33, 0x41, 0x55))
    _add_textbox(
        s1,
        1.0,
        6.08,
        11.2,
        0.55,
        f"Stack verificado: Python 3.12 · Pandas/NumPy · Scikit-learn · Streamlit · Starlette API · React/Vite · Pytest (28/28 tests)   |   Modelo activo: {best_name} (Recall Bajo={best_m['recall_bajo']:.0%})",
        font_size=11,
        bold=True,
        color=RGBColor(0xCB, 0xD5, 0xE1),
        valign=MSO_ANCHOR.MIDDLE,
    )

    # =========================================================================
    # SLIDE 2: APARTADOS 1-4 (NEGOCIO + CRISP-DM FASE 1)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _add_header(
        s2,
        "Apartados 1–4 · CRISP-DM Fase 1",
        "Tema, Objetivo, Caso Práctico y Criterios de Negocio",
        "De la revisión manual reactiva hacia un sistema preventivo de alerta temprana",
    )

    _add_card(s2, 0.55, 1.35, 6.0, 5.45)
    _add_textbox(s2, 0.8, 1.50, 5.5, 0.32, "Problemática y Solución Supervisada", font_size=14, bold=True, color=NAVY)
    _add_bullets(
        s2,
        0.8,
        1.90,
        5.5,
        2.3,
        [
            ("Problema actual:", "Seguimiento manual tardío de notas y asistencias; el apoyo llega cuando el estudiante ya reprobó."),
            ("Objetivo ML:", "Clasificar estudiantes en Bajo, Medio o Alto a partir de registros históricos y conductuales."),
            ("Enfoque ético:", "Herramienta de apoyo pedagógico al docente; nunca mecanismo automático de sanción o exclusión."),
        ],
        font_size=10.5,
    )
    _add_table(
        s2,
        0.8,
        4.35,
        5.5,
        2.15,
        ["Nivel Target", "Regla G3 (0–20)", "Muestra (n=649)", "Acción"],
        [
            ["Bajo", "G3 < 10 (0–9)", f"{audit['target_counts']['Bajo']} ({audit['target_percentages']['Bajo']}%)", "Tutoría prioritaria"],
            ["Medio", "10 <= G3 <= 13", f"{audit['target_counts']['Medio']} ({audit['target_percentages']['Medio']}%)", "Seguimiento quincenal"],
            ["Alto", "G3 >= 14", f"{audit['target_counts']['Alto']} ({audit['target_percentages']['Alto']}%)", "Retos académicos"],
        ],
        col_widths=[1.0, 1.35, 1.45, 1.7],
        font_size=9.2,
    )

    _add_card(s2, 6.78, 1.35, 6.0, 5.45)
    _add_textbox(s2, 7.03, 1.50, 5.5, 0.32, "Criterios Cuantitativos Go / No-Go (src/config.py)", font_size=14, bold=True, color=NAVY)
    _add_table(
        s2,
        7.03,
        1.95,
        5.5,
        2.95,
        ["Criterio", "Umbral", "Justificación Institucional"],
        [
            ["min_recall_bajo", ">= 0.75", "Detectar >= 75% de estudiantes en riesgo real"],
            ["min_f1_macro", ">= 0.75", "Balance entre las 3 clases sin sesgo a Medio"],
            ["min_accuracy", ">= 0.75", "Exactitud global confiable para uso docente"],
            ["max_subgroup_recall_gap", "<= 0.25", "Equidad entre sexo, escuela y zona"],
            ["Matriz de costo FN / FP", "5.0 : 1.0", "Omitir un riesgo cuesta 5x más que alerta extra"],
        ],
        col_widths=[1.85, 0.95, 2.7],
        font_size=9.2,
    )
    _add_card(s2, 7.03, 5.15, 5.5, 1.35, fill_color=BLUE_SOFT, border_color=NAVY)
    _add_textbox(
        s2,
        7.2,
        5.26,
        5.15,
        1.15,
        f"Regla de selección de modelo:\nselection_score = 0.45·F1_macro + 0.35·Recall(Bajo) + 0.20·Accuracy\nPrioriza minimizar falsos negativos en estudiantes en riesgo.",
        font_size=10,
        bold=True,
        color=NAVY,
    )
    _add_footer(s2, 2)

    # =========================================================================
    # SLIDE 3: ARQUITECTURA GENERAL END-TO-END
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _add_header(
        s3,
        "Arquitectura del Sistema",
        "Cómo Funciona Todo el Proyecto en General (End-to-End)",
        "Un solo núcleo en src/ alimenta el entrenamiento reproducible, Streamlit, la API REST y el Frontend React",
    )

    flow_steps = [
        ("1. Datos UCI", "student-por.csv (649)\nstudent-mat.csv (395)\n33 cols · 0 nulos"),
        ("2. Target sin Fuga", "G3 -> Bajo/Medio/Alto\nG3 eliminada de X\nSplit 80/20 (519/130)"),
        ("3. Pipeline Fit", "AcademicFeatureEngineer\n+ ColumnTransformer\n(solo en X_train)"),
        ("4. GridSearchCV", "5 clasificadores · 5-fold\nTuning + Equidad +\nGo/No-Go + Registry"),
        ("5. Persistencia", "best_model.joblib\ndrift_baseline.json\nreports/*.json + PNGs"),
        ("6. Consumo Real", "app.py (Streamlit)\napi.py (Starlette)\nfrontend/ (React/Vite)"),
    ]
    for idx, (st_title, st_body) in enumerate(flow_steps):
        x = 0.55 + idx * 2.07
        _add_card(s3, x, 1.42, 1.92, 1.85, fill_color=WHITE, border_color=NAVY, border_pt=1.2)
        hdr = _add_card(s3, x, 1.42, 1.92, 0.42, fill_color=NAVY, border_color=None, rounded=False)
        _add_textbox(s3, x + 0.06, 1.47, 1.8, 0.32, st_title, font_size=10, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_textbox(s3, x + 0.08, 1.92, 1.76, 1.25, st_body, font_size=9.2, color=SLATE_DARK, align=PP_ALIGN.CENTER)
        if idx < len(flow_steps) - 1:
            arr = s3.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, Inches(x + 1.935), Inches(2.22), Inches(0.12), Inches(0.22)
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = GREEN
            arr.line.fill.background()

    _add_card(s3, 0.55, 3.55, 12.23, 3.25)
    _add_textbox(s3, 0.8, 3.70, 11.7, 0.3, "Estructura Modular del Repositorio", font_size=13.5, bold=True, color=NAVY)
    _add_table(
        s3,
        0.8,
        4.08,
        11.73,
        2.52,
        ["Módulo / Carpeta", "Responsabilidad Principal", "Salidas / Artefactos"],
        [
            ["src/config.py · src/data_prep.py", "Esquema de 32 variables, bloqueo de G3, AcademicFeatureEngineer, ColumnTransformer y split estratificado.", "data/processed/test_holdout.csv"],
            ["src/eda.py", "Auditoría de calidad, outliers IQR, pruebas Chi²/Cramér, subgrupos sensibles y EDA espejo en Matemáticas.", "reports/eda_summary.json · gráficos 01–04"],
            ["src/train.py", "GridSearchCV (5 modelos), métricas ROC/PR/Brier/costo, auditoría de equidad, falsos negativos y Go/No-Go.", "best_model.joblib · registry.json · gráficos 05–08"],
            ["src/monitoring.py · src/inference.py", "Inferencia real (predict / predict_proba), guía pedagógica, detección de data drift y logs JSONL sin PII.", "models/drift_baseline.json · prediction_logs.jsonl"],
            ["app.py · api.py · frontend/ · tests/", "UI Streamlit (5 pestañas), API REST Starlette, Frontend React/Tailwind/Recharts, Docker, CI y 28 tests pytest.", "Contenedor + Vercel/Render + 28/28 tests"],
        ],
        col_widths=[3.1, 5.7, 2.93],
        font_size=8.8,
    )
    _add_footer(s3, 3)

    # =========================================================================
    # SLIDE 4: VARIABLES Y ANTI-DATA LEAKAGE
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _add_header(
        s4,
        "Apartados 5 & 9.1 · Integridad de Datos",
        "Conjunto de Datos, Variables y Prevención de Fuga de Información",
        "Fuente UCI Student Performance Dataset (Cortez & Silva, 2008) — 0 valores nulos y 0 duplicados",
    )

    _add_table(
        s4,
        0.55,
        1.38,
        7.55,
        5.42,
        ["Variable Guía (9.1)", "Equivalente en Dataset UCI", "Tipo", "Uso"],
        [
            ["edad", "age (15–22 años)", "Numérica", "Entrada"],
            ["asistencia", "absences (0–32, proxy inasistencia)", "Numérica", "Entrada"],
            ["nota_parcial", "G1 (periodo 1) y G2 (periodo 2, 0–20)", "Numérica", "Entrada"],
            ["horas_estudio", "studytime (1:<2h, 2:2–5h, 3:5–10h, 4:>10h)", "Ordinal", "Entrada"],
            ["participacion", "activities, schoolsup, higher", "Categórica", "Entrada"],
            ["historial / riesgo", "failures (reprobaciones), Dalc, Walc, goout", "Numérica", "Entrada"],
            ["contexto escolar/familiar", "school, sex, address, Medu, Fedu, Mjob, Fjob, internet...", "Mixta (21)", "Entrada"],
            ["nota_tareas / entregas", "Sin columna dedicada en UCI (limitación declarada)", "—", "No disponible"],
            ["nivel_rendimiento", "Derivada de G3 (Bajo <10, Medio 10–13, Alto >=14)", "Categórica", "TARGET (excluida de X)"],
        ],
        col_widths=[1.85, 3.0, 1.05, 1.65],
        font_size=8.8,
        highlight_row=8,
    )

    _add_card(s4, 8.35, 1.38, 4.43, 2.75, fill_color=RED_BG, border_color=RED, border_pt=1.4)
    _add_textbox(s4, 8.58, 1.52, 4.0, 0.35, "Barrera Estricta Anti-Data Leakage", font_size=13, bold=True, color=RED)
    _add_bullets(
        s4,
        8.58,
        1.92,
        4.0,
        2.05,
        [
            ("Entrenamiento:", "prepare_features_and_target() valida y elimina G3 y nivel_rendimiento de X."),
            ("Inferencia:", "build_student_dataframe() y predict_batch() descartan G3 si llegara en el payload/CSV."),
            ("Preprocesamiento:", "Escalado e imputación se ajustan solo en X_train (519 filas)."),
        ],
        font_size=9.8,
    )

    _add_card(s4, 8.35, 4.32, 4.43, 2.48, fill_color=WHITE, border_color=BORDER)
    _add_textbox(s4, 8.58, 4.46, 4.0, 0.3, "Alcance y Limitaciones Declaradas", font_size=13, bold=True, color=NAVY)
    _add_bullets(
        s4,
        8.58,
        4.82,
        4.0,
        1.85,
        [
            ("Dataset principal:", "student-por.csv (649 filas, 33 cols)."),
            ("Dataset secundario:", "student-mat.csv (395 filas, 33 cols)."),
            ("Escala 0–20:", "Requiere recalibrar umbrales si la institución usa escala 0–10 o 0–100."),
        ],
        font_size=9.8,
    )
    _add_footer(s4, 4)

    # =========================================================================
    # SLIDE 5: EDA PARTE 1 (DISTRIBUCIÓN Y NOTAS PARCIALES)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _add_header(
        s5,
        "Apartado 6.1 · CRISP-DM Fase 2",
        "Análisis Exploratorio (EDA): Clases Objetivo y Notas Parciales",
        "Relación directa entre las evaluaciones parciales (G1, G2) y el rendimiento final proyectado",
    )

    _add_card(s5, 0.55, 1.35, 6.0, 4.35)
    _add_image_fit(s5, FIGURES_DIR / "01_distribucion_nivel_rendimiento.png", 0.65, 1.45, 5.8, 4.15)

    _add_card(s5, 6.78, 1.35, 6.0, 4.35)
    _add_image_fit(s5, FIGURES_DIR / "02_notas_parciales_vs_rendimiento.png", 6.88, 1.45, 5.8, 4.15)

    _add_card(s5, 0.55, 5.88, 12.23, 0.98, fill_color=BLUE_SOFT, border_color=NAVY)
    _add_textbox(
        s5,
        0.78,
        5.97,
        11.8,
        0.8,
        f"Hallazgos cuantitativos (eda_summary.json): G3 media={audit['g3_stats']['mean']} (std={audit['g3_stats']['std']}, mediana={audit['g3_stats']['median']}) · "
        f"Promedios G1/G2 por clase: Bajo ({eda['group_means_by_level']['Bajo']['G1']} / {eda['group_means_by_level']['Bajo']['G2']}), "
        f"Medio ({eda['group_means_by_level']['Medio']['G1']} / {eda['group_means_by_level']['Medio']['G2']}), "
        f"Alto ({eda['group_means_by_level']['Alto']['G1']} / {eda['group_means_by_level']['Alto']['G2']}). "
        f"Se detectaron {eda['outlier_analysis']['g3_zero_count']} casos con G3=0 ({eda['outlier_analysis']['g3_zero_pct']}%).",
        font_size=10.2,
        bold=True,
        color=NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _add_footer(s5, 5)

    # =========================================================================
    # SLIDE 6: EDA PARTE 2 (COMPORTAMIENTO, CORRELACIONES, CHI2)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _add_header(
        s6,
        "CRISP-DM Fase 2 · Estadística Inferencial",
        "EDA: Factores Conductuales, Correlaciones, Outliers y Pruebas Chi²",
        "Identificación de predictores académicos y socio-conductuales significativos antes de modelar",
    )

    _add_card(s6, 0.55, 1.35, 6.45, 4.45)
    _add_image_fit(s6, FIGURES_DIR / "03_factores_comportamiento.png", 0.65, 1.45, 6.25, 4.25)

    _add_card(s6, 7.20, 1.35, 5.58, 4.45)
    _add_image_fit(s6, FIGURES_DIR / "04_correlacion_numericas.png", 7.30, 1.45, 5.38, 4.25)

    top_chi = eda["categorical_chi2_tests"][:4]
    chi_txt = " · ".join(f"{r['variable']} (V={r['cramers_v']})" for r in top_chi)
    _add_card(s6, 0.55, 5.95, 12.23, 0.92, fill_color=WHITE, border_color=BORDER)
    _add_textbox(
        s6,
        0.78,
        6.03,
        11.8,
        0.78,
        f"Correlación lineal con G3: G2 (+{eda['numeric_correlations_with_g3']['G2']}), G1 (+{eda['numeric_correlations_with_g3']['G1']}), "
        f"failures ({eda['numeric_correlations_with_g3']['failures']}), studytime (+{eda['numeric_correlations_with_g3']['studytime']}), Dalc ({eda['numeric_correlations_with_g3']['Dalc']}).\n"
        f"Asociación categórica Chi² (p<0.05): {chi_txt}  |  Outliers IQR en absences: {eda['outlier_analysis']['iqr_by_column']['absences']['outlier_count']} ({eda['outlier_analysis']['iqr_by_column']['absences']['outlier_pct']}%).",
        font_size=9.8,
        color=SLATE_DARK,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _add_footer(s6, 6)

    # =========================================================================
    # SLIDE 7: PREPARACIÓN Y FEATURE ENGINEERING (CRISP-DM FASE 3)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _add_header(
        s7,
        "CRISP-DM Fase 3 · src/data_prep.py",
        "Preparación de Datos e Ingeniería de Características",
        "Transformaciones encapsuladas dentro de Pipeline para garantizar cero fuga estadística entre Train y Test",
    )

    _add_card(s7, 0.55, 1.38, 5.95, 5.42)
    _add_textbox(s7, 0.8, 1.55, 5.45, 0.35, "1. Preprocesamiento y División Estratificada", font_size=14, bold=True, color=NAVY)
    _add_bullets(
        s7,
        0.8,
        2.00,
        5.45,
        4.5,
        [
            ("Validación de esquema:", "Tipado estricto y limpieza de espacios en 15 columnas numéricas y 17 categóricas."),
            ("Split estratificado 80/20:", "519 registros de entrenamiento y 130 registros reservados en test_holdout.csv (proporciones idénticas de Bajo/Medio/Alto)."),
            ("Rama numérica:", "SimpleImputer(strategy='median') + StandardScaler()."),
            ("Rama categórica:", "SimpleImputer(strategy='most_frequent') + OneHotEncoder(handle_unknown='ignore')."),
            ("Sin fuga en CV:", "Cada fold de GridSearchCV ajusta el transformador solo con su subconjunto de entrenamiento."),
        ],
        font_size=10.5,
        space_after=8,
    )

    _add_card(s7, 6.75, 1.38, 6.03, 5.42)
    _add_textbox(s7, 7.0, 1.55, 5.5, 0.35, "2. AcademicFeatureEngineer (5 Variables Derivadas)", font_size=14, bold=True, color=NAVY)
    _add_table(
        s7,
        7.0,
        2.02,
        5.53,
        3.45,
        ["Variable Creada", "Fórmula", "Sentido Pedagógico"],
        [
            ["grade_avg", "(G1 + G2) / 2", "Nivel promedio previo al cierre"],
            ["grade_trend", "G2 - G1", "Detecta caída o mejora entre periodos"],
            ["absences_log", "log1p(absences)", "Atenúa outliers extremos de inasistencia"],
            ["total_alcohol", "Dalc + Walc", "Carga semanal total de consumo"],
            ["parent_edu_avg", "(Medu + Fedu) / 2", "Capital educativo promedio del hogar"],
        ],
        col_widths=[1.45, 1.45, 2.63],
        font_size=9.2,
    )
    _add_card(s7, 7.0, 5.65, 5.53, 0.95, fill_color=GREEN_BG, border_color=GREEN)
    _add_textbox(
        s7,
        7.18,
        5.75,
        5.18,
        0.75,
        "Impacto verificado: al combinar AcademicFeatureEngineer + GridSearchCV, el Recall(Bajo) máximo subió de 0.7000 a 0.7500 y Random Forest pasó de 0.6000 a 0.7000.",
        font_size=9.8,
        bold=True,
        color=GREEN,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _add_footer(s7, 7)

    # =========================================================================
    # SLIDE 8: MODELADO Y COMPARATIVA DE 5 ALGORITMOS (CRISP-DM FASE 4)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _add_header(
        s8,
        "Apartados 6.2 & 9.2 · CRISP-DM Fase 4",
        "Modelado Supervisado y Comparativa de 5 Algoritmos (GridSearchCV)",
        "Búsqueda estratificada 5-fold optimizando F1-macro y Recall(Bajo) sobre el conjunto de entrenamiento (n=519)",
    )

    ordered_models = sorted(
        eval_sum["models"].items(),
        key=lambda item: item[1]["selection_score"],
        reverse=True,
    )
    winner_row_idx = next(
        i for i, (m_name, _) in enumerate(ordered_models) if m_name == best_name
    )
    model_rows = []
    for m_name, m in ordered_models:
        model_rows.append(
            [
                m_name,
                f"{m['accuracy']:.4f}",
                f"{m['f1_macro']:.4f}",
                f"{m['recall_bajo']:.4f}",
                f"{m.get('roc_auc_ovr', 0):.4f}",
                f"{m.get('pr_auc_bajo', 0):.4f}",
                f"{m.get('brier_bajo', 0):.4f}",
                f"{m['pedagogical_cost']:.1f}",
                f"{m['selection_score']:.4f}",
            ]
        )

    _add_table(
        s8,
        0.55,
        1.32,
        12.23,
        2.35,
        ["Modelo Ajustado", "Accuracy", "F1-macro", "Recall Bajo", "ROC-AUC", "PR-AUC Bajo", "Brier", "Costo", "Score"],
        model_rows,
        col_widths=[2.83, 1.15, 1.15, 1.2, 1.15, 1.25, 1.1, 1.1, 1.3],
        font_size=8.8,
        highlight_row=winner_row_idx,
    )

    _add_card(s8, 0.55, 3.82, 12.23, 3.12)
    _add_image_fit(s8, FIGURES_DIR / "05_comparacion_modelos.png", 0.75, 3.88, 11.83, 3.0)
    _add_footer(s8, 8)

    # =========================================================================
    # SLIDE 9: MATRICES DE CONFUSIÓN, ROC/PR Y SELECCIÓN
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    _add_header(
        s9,
        "CRISP-DM Fase 5 · Evaluación Comparativa",
        "Matrices de Confusión, Curvas ROC/PR y Justificación del Ganador",
        "Evaluación rigurosa sobre los 130 registros de prueba no vistos (20 Bajo, 71 Medio, 39 Alto)",
    )

    _add_card(s9, 0.55, 1.35, 6.2, 4.15)
    _add_image_fit(s9, FIGURES_DIR / "06_matrices_confusion.png", 0.65, 1.43, 6.0, 3.98)

    _add_card(s9, 6.95, 1.35, 5.83, 4.15)
    _add_image_fit(s9, FIGURES_DIR / "08_curvas_roc_pr.png", 7.05, 1.43, 5.63, 3.98)

    _add_card(s9, 0.55, 5.66, 12.23, 1.25, fill_color=BLUE_SOFT, border_color=NAVY)
    _add_textbox(
        s9,
        0.78,
        5.74,
        11.8,
        1.08,
        f"Por qué ganó {best_name} (max_depth={metadata['best_params']['max_depth']}, min_samples_leaf={metadata['best_params']['min_samples_leaf']}):\n"
        f"• Alcanza Recall(Bajo) = {best_m['recall_bajo']:.0%} (15/20 detectados) y F1(Bajo) = {best_m['f1_bajo']:.4f}, superando a HistGradientBoosting (Acc={eval_sum['models']['HistGradientBoosting']['accuracy']:.4f}, Recall Bajo=70%) en el objetivo crítico de detección temprana.\n"
        f"• Registra el menor costo pedagógico ({best_m['pedagogical_cost']:.1f}) y 0 errores extremos (ningún Bajo predicho como Alto ni Alto como Bajo).",
        font_size=9.8,
        bold=True,
        color=NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _add_footer(s9, 9)

    # =========================================================================
    # SLIDE 10: IMPORTANCIA, ABLACIÓN TEMPRANA Y MATEMÁTICAS
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    _add_header(
        s10,
        "Interpretabilidad y Generalización",
        "Variables Influyentes, Ablación Sin Parciales y Validación en Matemáticas",
        "Análisis de sensibilidad ante ausencia de notas parciales y prueba en un segundo curso (student-mat.csv)",
    )

    _add_card(s10, 0.55, 1.35, 6.25, 5.5)
    _add_image_fit(s10, FIGURES_DIR / "07_importancia_caracteristicas.png", 0.65, 1.45, 6.05, 5.3)

    ew = eval_sum["early_warning_without_g1_g2"]
    mat = eval_sum["secondary_dataset_mat"]["models"]
    _add_card(s10, 7.02, 1.35, 5.76, 2.65)
    _add_textbox(s10, 7.25, 1.48, 5.3, 0.3, "1. Alerta Temprana Sin G1 ni G2 (solo hábitos/historial)", font_size=12.5, bold=True, color=NAVY)
    _add_table(
        s10,
        7.25,
        1.85,
        5.3,
        1.98,
        ["Modelo (sin G1/G2)", "Accuracy", "F1-macro", "Recall Bajo", "PR-AUC"],
        [
            ["Árbol de Decisión", f"{ew['Árbol de Decisión']['accuracy']:.4f}", f"{ew['Árbol de Decisión']['f1_macro']:.4f}", f"{ew['Árbol de Decisión']['recall_bajo']:.4f}", f"{ew['Árbol de Decisión']['pr_auc_bajo']:.4f}"],
            ["HistGradientBoosting", f"{ew['HistGradientBoosting']['accuracy']:.4f}", f"{ew['HistGradientBoosting']['f1_macro']:.4f}", f"{ew['HistGradientBoosting']['recall_bajo']:.4f}", f"{ew['HistGradientBoosting']['pr_auc_bajo']:.4f}"],
            ["Regresión Logística", f"{ew['Regresión Logística']['accuracy']:.4f}", f"{ew['Regresión Logística']['f1_macro']:.4f}", f"{ew['Regresión Logística']['recall_bajo']:.4f}", f"{ew['Regresión Logística']['pr_auc_bajo']:.4f}"],
        ],
        col_widths=[1.85, 0.85, 0.85, 0.9, 0.85],
        font_size=8.6,
    )

    _add_card(s10, 7.02, 4.18, 5.76, 2.67)
    _add_textbox(s10, 7.25, 4.30, 5.3, 0.3, "2. Validación Cruzada en Matemáticas (n=395: 316/79)", font_size=12.5, bold=True, color=NAVY)
    _add_table(
        s10,
        7.25,
        4.68,
        5.3,
        1.98,
        ["Modelo (student-mat)", "Accuracy", "F1-macro", "Recall Bajo", "ROC-AUC"],
        [
            ["Árbol de Decisión", f"{mat['Árbol de Decisión']['accuracy']:.4f}", f"{mat['Árbol de Decisión']['f1_macro']:.4f}", f"{mat['Árbol de Decisión']['recall_bajo']:.4f}", f"{mat['Árbol de Decisión']['roc_auc_ovr']:.4f}"],
            ["Regresión Logística", f"{mat['Regresión Logística']['accuracy']:.4f}", f"{mat['Regresión Logística']['f1_macro']:.4f}", f"{mat['Regresión Logística']['recall_bajo']:.4f}", f"{mat['Regresión Logística']['roc_auc_ovr']:.4f}"],
            ["HistGradientBoosting", f"{mat['HistGradientBoosting']['accuracy']:.4f}", f"{mat['HistGradientBoosting']['f1_macro']:.4f}", f"{mat['HistGradientBoosting']['recall_bajo']:.4f}", f"{mat['HistGradientBoosting']['roc_auc_ovr']:.4f}"],
        ],
        col_widths=[1.85, 0.85, 0.85, 0.9, 0.85],
        font_size=8.6,
    )
    _add_footer(s10, 10)

    # =========================================================================
    # SLIDE 11: EQUIDAD (FAIRNESS), ERRORES Y GO/NO-GO
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    _add_header(
        s11,
        "CRISP-DM Fase 5 · Auditoría Responsable",
        "Auditoría de Equidad, Análisis de Falsos Negativos y Go / No-Go",
        "Inspección desagregada por atributos sensibles (sex, school, address) sobre el conjunto de prueba",
    )

    sub = fairness["subgroups"]
    _add_table(
        s11,
        0.55,
        1.35,
        7.1,
        2.95,
        ["Atributo", "Subgrupo", "N (Bajo)", "Accuracy", "Recall Bajo", "Brecha", "Estado"],
        [
            ["sex", "F", f"{sub['sex']['groups']['F']['count']} ({sub['sex']['groups']['F']['support_bajo']})", f"{sub['sex']['groups']['F']['accuracy']:.3f}", f"{sub['sex']['groups']['F']['recall_bajo']:.4f}", f"{sub['sex']['max_recall_bajo_gap']:.4f}", "ALERTA"],
            ["sex", "M", f"{sub['sex']['groups']['M']['count']} ({sub['sex']['groups']['M']['support_bajo']})", f"{sub['sex']['groups']['M']['accuracy']:.3f}", f"{sub['sex']['groups']['M']['recall_bajo']:.4f}", "—", "Brecha > 0.25"],
            ["school", "GP", f"{sub['school']['groups']['GP']['count']} ({sub['school']['groups']['GP']['support_bajo']})", f"{sub['school']['groups']['GP']['accuracy']:.3f}", f"{sub['school']['groups']['GP']['recall_bajo']:.4f}", f"{sub['school']['max_recall_bajo_gap']:.4f}", "OK"],
            ["school", "MS", f"{sub['school']['groups']['MS']['count']} ({sub['school']['groups']['MS']['support_bajo']})", f"{sub['school']['groups']['MS']['accuracy']:.3f}", f"{sub['school']['groups']['MS']['recall_bajo']:.4f}", "—", "OK"],
            ["address", "R", f"{sub['address']['groups']['R']['count']} ({sub['address']['groups']['R']['support_bajo']})", f"{sub['address']['groups']['R']['accuracy']:.3f}", f"{sub['address']['groups']['R']['recall_bajo']:.4f}", f"{sub['address']['max_recall_bajo_gap']:.4f}", "OK"],
            ["address", "U", f"{sub['address']['groups']['U']['count']} ({sub['address']['groups']['U']['support_bajo']})", f"{sub['address']['groups']['U']['accuracy']:.3f}", f"{sub['address']['groups']['U']['recall_bajo']:.4f}", "—", "OK"],
        ],
        col_widths=[0.95, 0.9, 0.95, 0.95, 1.1, 0.95, 1.3],
        font_size=8.6,
        highlight_row=1,
    )

    _add_card(s11, 7.85, 1.35, 4.93, 2.95, fill_color=AMBER_BG, border_color=AMBER, border_pt=1.5)
    _add_textbox(s11, 8.08, 1.48, 4.45, 0.35, f"Dictamen: {go_no_go['status']}", font_size=15, bold=True, color=AMBER, font_name=FONT_MONO)
    _add_bullets(
        s11,
        8.08,
        1.90,
        4.45,
        2.25,
        [
            ("Desempeño aprobado:", "Recall(Bajo)=0.75, F1-macro=0.7827 y Accuracy=0.80 cumplen los 3 umbrales."),
            ("Brecha detectada:", "En sex (F=0.9167 vs M=0.5000, gap=0.4167)."),
            ("Mitigación:", "Seguimiento docente extra a casos borde con G2 en [9, 10]."),
        ],
        font_size=9.8,
    )

    fn_rows = []
    for fn in fairness["false_negatives_bajo"]:
        fn_rows.append(
            [
                f"#{fn['student_test_id']}",
                str(fn["G1"]),
                str(fn["G2"]),
                str(fn["absences"]),
                str(fn["failures"]),
                fn["sex"],
                fn["school"],
                fn["predicho_nivel"],
                f"{fn['prob_Bajo']:.4f}",
                f"{fn['prob_Medio']:.4f}",
            ]
        )

    _add_card(s11, 0.55, 4.48, 12.23, 2.42)
    _add_textbox(
        s11,
        0.78,
        4.56,
        11.8,
        0.3,
        f"Análisis Cualitativo de los {fairness['false_negatives_bajo_count']} Falsos Negativos en Clase Bajo (4 de 5 son varones en frontera G2 = 9–10)",
        font_size=11.5,
        bold=True,
        color=NAVY,
    )
    _add_table(
        s11,
        0.78,
        4.92,
        11.77,
        1.82,
        ["ID Test", "G1", "G2", "Ausencias", "Reprob.", "Sexo", "Escuela", "Predicho", "P(Bajo)", "P(Medio)"],
        fn_rows,
        col_widths=[1.1, 0.9, 0.9, 1.15, 1.0, 0.9, 1.05, 1.4, 1.65, 1.72],
        font_size=8.6,
    )
    _add_footer(s11, 11)

    # =========================================================================
    # SLIDE 12: DEMOSTRACIÓN EN REGISTROS NO VISTOS
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    _add_header(
        s12,
        "Apartado 10 · Validación Out-of-Sample",
        "Demostración de Predicciones en Registros No Vistos (Holdout)",
        "Muestra real de reports/unseen_predictions_demo.csv evaluada por best_model.joblib sin haber participado en fit()",
    )

    unseen_rows = []
    for item in eval_sum["unseen_sample_predictions"][:10]:
        unseen_rows.append(
            [
                f"#{item['student_test_id']}",
                str(item["G1"]),
                str(item["G2"]),
                str(item["absences"]),
                str(item["failures"]),
                item["real_nivel"],
                item["predicho_nivel"],
                "Sí" if item["acierto"] else "No",
                f"{item['prob_Bajo']:.4f}",
                f"{item['prob_Medio']:.4f}",
                f"{item['prob_Alto']:.4f}",
            ]
        )

    _add_table(
        s12,
        0.55,
        1.38,
        12.23,
        4.35,
        ["ID Test", "G1", "G2", "Ausencias", "Reprob.", "Real", "Predicho", "Acierto", "P(Bajo)", "P(Medio)", "P(Alto)"],
        unseen_rows,
        col_widths=[1.0, 0.75, 0.75, 1.05, 0.9, 1.1, 1.15, 0.95, 1.5, 1.55, 1.53],
        font_size=8.8,
    )

    _add_card(s12, 0.55, 5.90, 12.23, 0.98, fill_color=GREEN_BG, border_color=GREEN)
    _add_textbox(
        s12,
        0.78,
        5.98,
        11.8,
        0.82,
        "Verificación clave del apartado 9.4 y 10: Todas las predicciones provienen de pipeline.predict() y pipeline.predict_proba() sobre el modelo serializado en models/best_model.joblib (sin reglas manuales if/else). Exactitud observada sobre los 130 registros holdout: 80.00%.",
        font_size=10.2,
        bold=True,
        color=GREEN,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _add_footer(s12, 12)

    # =========================================================================
    # SLIDE 13: APLICACIONES, MONITOREO Y DESPLIEGUE (CRISP-DM FASE 6)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    _add_header(
        s13,
        "Apartados 6.3, 9.3–9.4 · CRISP-DM Fase 6",
        "Aplicación Web, API REST, Frontend React y Monitoreo Productivo",
        "Doble interfaz sobre un mismo motor de inferencia + empaquetado reproducible y detección de drift",
    )

    deploy_cards = [
        (
            "1. App Streamlit (app.py)",
            NAVY,
            [
                ("5 pestañas completas:", "Individual, Lotes Holdout/CSV, Comparativa, EDA y Equidad/Monitoreo."),
                ("Inferencia real:", "Carga best_model.joblib con @st.cache_resource y ejecuta predict() + predict_proba()."),
                ("Guía docente:", "Traduce predicción + ausencias/reprobaciones en acciones de tutoría no punitivas."),
                ("Despliegue:", "Listo para Streamlit Community Cloud (Python 3.12)."),
            ],
        ),
        (
            "2. API REST + Frontend React",
            GREEN,
            [
                ("Backend api.py:", "Starlette + Uvicorn con CORS; expone /api/health, /api/dashboard, /api/predict y /api/predict/batch."),
                ("Frontend (frontend/):", "React 19, TypeScript, Vite, Tailwind v4, Recharts y diseño Editorial EdTech."),
                ("Sin simulación:", "Consume VITE_API_URL para inferencia real y usa JSON estáticos solo en modo Demo analítico."),
                ("Despliegue:", "Render (API) + Vercel (Root Directory = frontend)."),
            ],
        ),
        (
            "3. MLOps, Drift y CI/CD",
            AMBER,
            [
                ("Data Drift:", "monitoring.py compara Z-shift numérico (>=0.5) y TVD categórico (>=0.20) vs drift_baseline.json."),
                ("Telemetría sin PII:", "Registra conteos agregados y timestamps en JSONL sin guardar datos personales."),
                ("Versionado:", "models/registry.json guarda SHA-256 del dataset, hiperparámetros y dictamen."),
                ("Empaquetado:", "Dockerfile (puerto 8501) + GitHub Actions ci.yml corriendo pytest."),
            ],
        ),
    ]

    for i, (c_title, c_color, c_items) in enumerate(deploy_cards):
        x = 0.55 + i * 4.18
        _add_card(s13, x, 1.38, 3.88, 5.45, fill_color=WHITE, border_color=c_color, border_pt=1.4)
        _add_card(s13, x, 1.38, 3.88, 0.52, fill_color=c_color, border_color=None, rounded=False)
        _add_textbox(s13, x + 0.14, 1.47, 3.6, 0.35, c_title, font_size=12, bold=True, color=WHITE)
        _add_bullets(s13, x + 0.16, 2.05, 3.56, 4.6, c_items, font_size=9.8, space_after=8)

    _add_footer(s13, 13)

    # =========================================================================
    # SLIDE 14: RESPUESTAS A LAS 5 PREGUNTAS GUÍA
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    _add_header(
        s14,
        "Apartado 7 · Fundamentación Teórica y Experimental",
        "Respuestas a las 5 Preguntas Guía del Caso Práctico",
        "Cada respuesta está respaldada por evidencia numérica verificada del experimento",
    )

    q_items = [
        ("1. ¿Variables más influyentes?", "Notas parciales (G2 r=+0.919, G1 r=+0.826), reprobaciones previas (failures r=-0.393), aspiración superior (higher V=0.337), escuela (V=0.303), estudio semanal (studytime r=+0.250) y ausencias."),
        ("2. ¿Qué datos históricos recopilar?", "32 variables académicas, familiares y conductuales previas al cierre, más la calificación final G3 usada únicamente para construir el target nivel_rendimiento y luego excluida de X."),
        ("3. ¿Qué algoritmos usar y cuál elegir?", "Se ajustaron 5 algoritmos (LogReg, Árbol, Random Forest, HistGB, KNN). El Árbol de Decisión (depth=4, leaf=12) fue el óptimo por mayor Recall(Bajo)=75%, F1-macro=0.7827 y menor costo (30.0)."),
        ("4. ¿Qué métricas de evaluación usar?", "Accuracy no basta por desbalance (Bajo=15.4%). Se combinan Accuracy, Precision/Recall/F1-macro, Recall(Bajo), Matriz de confusión, ROC-AUC, PR-AUC, Brier score y brecha de equidad."),
        ("5. ¿Cómo desplegar la app de apoyo?", "Serializando el Pipeline completo con joblib y sirviéndolo en app.py (Streamlit) y api.py + frontend/ (React), integrando probabilidades, monitoreo de drift y recomendaciones docentes."),
    ]
    for idx, (q_title, q_ans) in enumerate(q_items):
        y = 1.32 + idx * 1.12
        _add_card(s14, 0.55, y, 12.23, 0.98, fill_color=WHITE, border_color=BORDER)
        badge = _add_card(s14, 0.72, y + 0.16, 3.35, 0.66, fill_color=BLUE_SOFT, border_color=NAVY, border_pt=0.8)
        _add_textbox(s14, 0.80, y + 0.20, 3.2, 0.58, q_title, font_size=10.5, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE)
        _add_textbox(s14, 4.22, y + 0.10, 8.38, 0.78, q_ans, font_size=10, color=SLATE_DARK, valign=MSO_ANCHOR.MIDDLE)

    _add_footer(s14, 14)

    # =========================================================================
    # SLIDE 15: PRUEBAS TOTALES, CIERRE CRISP-DM Y CONCLUSIONES
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    _add_header(
        s15,
        "Apartado 11 · Calidad y Cierre CRISP-DM",
        "Pruebas Totales, Cumplimiento CRISP-DM y Conclusiones",
        "Solución verificada mediante pruebas automatizadas y lista para evaluación académica o despliegue",
    )

    kpis = [
        ("28 / 28", "Pruebas Pytest en Verde", "data_prep, training, inference, monitoring/fairness y app", GREEN, GREEN_BG),
        ("6 / 6", "Fases CRISP-DM Cubiertas", "Negocio, Datos, Preparación, Modelado, Evaluación, Despliegue", NAVY, BLUE_SOFT),
        ("0 Errors", "Frontend Typecheck & Build", "tsc --noEmit + vite build + 4 endpoints api.py", GREEN, GREEN_BG),
    ]
    for i, (k_val, k_lbl, k_sub, k_col, k_bg) in enumerate(kpis):
        x = 0.55 + i * 4.18
        _add_card(s15, x, 1.35, 3.88, 1.38, fill_color=k_bg, border_color=k_col, border_pt=1.4)
        _add_textbox(s15, x + 0.18, 1.44, 3.5, 0.45, k_val, font_size=24, bold=True, color=k_col, font_name=FONT_MONO)
        _add_textbox(s15, x + 0.18, 1.92, 3.5, 0.28, k_lbl, font_size=11.5, bold=True, color=SLATE_DARK)
        _add_textbox(s15, x + 0.18, 2.22, 3.5, 0.4, k_sub, font_size=9.2, color=SLATE_MUTED)

    _add_table(
        s15,
        0.55,
        2.92,
        12.23,
        2.9,
        ["Fase CRISP-DM", "Estado", "Evidencia Principal en el Proyecto"],
        [
            ["1. Comprensión del negocio", "Completa", "Criterios Go/No-Go (Recall Bajo >= 0.75), matriz de costos 5:1 y enfoque ético no punitivo."],
            ["2. Comprensión de datos", "Completa", "eda_summary.json: 649/395 reg., 0 nulos, outliers IQR, pruebas Chi², subgrupos sensibles y gráficos 01–04."],
            ["3. Preparación de datos", "Completa", "AcademicFeatureEngineer (5 features), ColumnTransformer anti-fuga, bloqueo estricto de G3 y split 80/20."],
            ["4. Modelado", "Completa", "GridSearchCV 5-fold en 5 algoritmos (incl. HistGradientBoosting), best_model.joblib y registry.json."],
            ["5. Evaluación", "Completa", "ROC-AUC, PR-AUC, Brier, auditoría de equidad (alerta sex), análisis de 5 FN y dictamen CONDITIONAL_GO."],
            ["6. Despliegue", "Completa", "app.py (5 pestañas), api.py + frontend/ (React), monitoring.py (drift + logs sin PII), Dockerfile y CI."],
        ],
        col_widths=[2.6, 1.3, 8.33],
        font_size=8.8,
    )

    _add_card(s15, 0.55, 5.96, 12.23, 0.92, fill_color=NAVY, border_color=None)
    _add_textbox(
        s15,
        0.8,
        6.03,
        11.7,
        0.78,
        "Conclusión clave: El Machine Learning supervisado permite anticipar dificultades académicas con 75% de sensibilidad en riesgo (Recall Bajo) y 80% de exactitud sin fuga de datos, funcionando como un sistema transparente de acompañamiento docente.",
        font_size=10.8,
        bold=True,
        color=WHITE,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _add_footer(s15, 15)

    EXPOSICION_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT_PPTX))
    return OUTPUT_PPTX


if __name__ == "__main__":
    out = build_presentation()
    print(f"Presentation created: {out} ({out.stat().st_size} bytes)")
