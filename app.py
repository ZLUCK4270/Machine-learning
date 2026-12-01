"""Streamlit application for academic performance classification and monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    BEST_MODEL_PATH,
    CATEGORICAL_OPTIONS,
    CLASS_LABELS,
    COMPARISON_CSV_PATH,
    DEFAULT_STUDENT_RECORD,
    EDA_JSON_PATH,
    EVALUATION_JSON_PATH,
    FAIRNESS_JSON_PATH,
    FIGURES_DIR,
    FINAL_GRADE_COL,
    MODEL_METADATA_PATH,
    MODEL_REGISTRY_PATH,
    NUMERIC_BOUNDS,
    TARGET_COL,
    TEST_HOLDOUT_CSV_PATH,
)
from src.inference import (
    load_model_metadata,
    load_trained_model,
    predict_batch,
    predict_student,
)
from src.monitoring import detect_batch_drift

st.set_page_config(
    page_title="Predictor de Rendimiento Académico (ML)",
    page_icon="🎓",
    layout="wide",
)

FIELD_LABELS_ES = {
    "school": "school (Institución educativa)",
    "sex": "sex (Sexo)",
    "age": "age (Edad del estudiante)",
    "address": "address (Zona de residencia)",
    "famsize": "famsize (Tamaño familiar)",
    "Pstatus": "Pstatus (Convivencia parental)",
    "Medu": "Medu (Educación de la madre, 0-4)",
    "Fedu": "Fedu (Educación del padre, 0-4)",
    "Mjob": "Mjob (Ocupación de la madre)",
    "Fjob": "Fjob (Ocupación del padre)",
    "reason": "reason (Motivo de elección escolar)",
    "guardian": "guardian (Tutor legal)",
    "traveltime": "traveltime (Tiempo de traslado, 1-4)",
    "studytime": "studytime (Horas de estudio semanal)",
    "failures": "failures (Reprobaciones previas, 0-4)",
    "schoolsup": "schoolsup (Apoyo educativo escolar)",
    "famsup": "famsup (Apoyo educativo familiar)",
    "paid": "paid (Clases particulares pagadas)",
    "activities": "activities (Actividades extracurriculares)",
    "nursery": "nursery (Asistió a educación inicial)",
    "higher": "higher (Aspira a educación superior)",
    "internet": "internet (Acceso a internet en casa)",
    "romantic": "romantic (Relación sentimental)",
    "famrel": "famrel (Calidad relación familiar, 1-5)",
    "freetime": "freetime (Tiempo libre tras clases, 1-5)",
    "goout": "goout (Salidas con amigos, 1-5)",
    "Dalc": "Dalc (Consumo alcohol entre semana, 1-5)",
    "Walc": "Walc (Consumo alcohol fin de semana, 1-5)",
    "health": "health (Estado de salud actual, 1-5)",
    "absences": "absences (Número de ausencias, 0-93)",
    "G1": "G1 (Nota primer periodo, 0-20)",
    "G2": "G2 (Nota segundo periodo, 0-20)",
}

OPTION_LABELS_ES: dict[str, dict[object, str]] = {
    "school": {"GP": "GP (Gabriel Pereira)", "MS": "MS (Mousinho da Silveira)"},
    "sex": {"F": "F (Femenino)", "M": "M (Masculino)"},
    "address": {"U": "U (Urbana)", "R": "R (Rural)"},
    "famsize": {"GT3": "GT3 (Más de 3 integrantes)", "LE3": "LE3 (3 o menos integrantes)"},
    "Pstatus": {"T": "T (Padres conviven)", "A": "A (Padres separados)"},
    "Mjob": {
        "at_home": "at_home (En casa)",
        "health": "health (Salud)",
        "other": "other (Otro)",
        "services": "services (Servicios públicos)",
        "teacher": "teacher (Docencia)",
    },
    "Fjob": {
        "at_home": "at_home (En casa)",
        "health": "health (Salud)",
        "other": "other (Otro)",
        "services": "services (Servicios públicos)",
        "teacher": "teacher (Docencia)",
    },
    "reason": {
        "course": "course (Preferencia de curso)",
        "home": "home (Cercanía al hogar)",
        "reputation": "reputation (Reputación)",
        "other": "other (Otro)",
    },
    "guardian": {
        "mother": "mother (Madre)",
        "father": "father (Padre)",
        "other": "other (Otro tutor)",
    },
    "yes_no": {"no": "no (No)", "yes": "yes (Sí)"},
    "studytime": {
        1: "1 (< 2 horas/sem)",
        2: "2 (2 a 5 horas/sem)",
        3: "3 (5 a 10 horas/sem)",
        4: "4 (> 10 horas/sem)",
    },
    "traveltime": {
        1: "1 (< 15 min)",
        2: "2 (15 a 30 min)",
        3: "3 (30 min a 1 h)",
        4: "4 (> 1 hora)",
    },
    "edu": {
        0: "0 (Sin estudios)",
        1: "1 (Primaria)",
        2: "2 (5.º a 9.º grado)",
        3: "3 (Secundaria)",
        4: "4 (Educación superior)",
    },
}

SENSITIVE_ATTR_LABELS_ES = {
    "sex": "sex (Sexo)",
    "school": "school (Institución)",
    "address": "address (Zona de residencia)",
}

SUBGROUP_VALUE_LABELS_ES = {
    "F": "F (Femenino)",
    "M": "M (Masculino)",
    "GP": "GP (Gabriel Pereira)",
    "MS": "MS (Mousinho da Silveira)",
    "R": "R (Rural)",
    "U": "U (Urbana)",
}

PRESET_PROFILES = {
    "Estudiante estándar (personalizado)": DEFAULT_STUDENT_RECORD,
    "Perfil de riesgo académico (ejemplo)": {
        **DEFAULT_STUDENT_RECORD,
        "G1": 7,
        "G2": 7,
        "failures": 2,
        "absences": 14,
        "studytime": 1,
        "higher": "no",
        "schoolsup": "no",
    },
    "Perfil regular con seguimiento (ejemplo)": {
        **DEFAULT_STUDENT_RECORD,
        "G1": 11,
        "G2": 11,
        "failures": 0,
        "absences": 4,
        "studytime": 2,
    },
    "Perfil satisfactorio / alto (ejemplo)": {
        **DEFAULT_STUDENT_RECORD,
        "G1": 16,
        "G2": 17,
        "failures": 0,
        "absences": 0,
        "studytime": 4,
        "higher": "yes",
    },
}


@st.cache_resource
def get_model():
    """Load the persisted Scikit-learn model once per app session."""
    return load_trained_model(BEST_MODEL_PATH)


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_registry(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else []


def _render_prediction_result(result: dict) -> None:
    level = result["predicted_level"]
    confidence = result["confidence"] * 100
    probs = result["probabilities"]

    if level == "Bajo":
        st.error(
            f"Nivel predicho: **BAJO** (confianza: {confidence:.1f}%) — Requiere acompañamiento temprano."
        )
    elif level == "Medio":
        st.warning(
            f"Nivel predicho: **MEDIO** (confianza: {confidence:.1f}%) — Desempeño regular; mantener seguimiento."
        )
    else:
        st.success(
            f"Nivel predicho: **ALTO** (confianza: {confidence:.1f}%) — Desempeño académico satisfactorio."
        )

    col_prob, col_rec = st.columns([1, 1.3])
    with col_prob:
        st.subheader("Probabilidades por clase")
        prob_df = pd.DataFrame(
            {
                "Nivel": list(probs.keys()),
                "Probabilidad (%)": [round(v * 100, 2) for v in probs.values()],
            }
        ).set_index("Nivel")
        st.bar_chart(prob_df)
        st.dataframe(prob_df, use_container_width=True)

    with col_rec:
        st.subheader("Recomendaciones de seguimiento pedagógico")
        for item in result["recommendations"]:
            st.markdown(f"- {item}")
        st.caption(
            "Nota: Estas sugerencias complementan la predicción generada por "
            "`pipeline.predict()` de Scikit-learn."
        )


def main() -> None:
    st.title("🎓 Sistema Predictivo de Rendimiento Académico")
    st.markdown(
        "Aplicación basada en **Machine Learning supervisado (Scikit-learn)** para "
        "identificar oportunamente el nivel de rendimiento académico (**Bajo**, **Medio**, **Alto**) "
        "y apoyar la toma de decisiones docentes."
    )
    st.info(
        "**Uso responsable y confidencialidad:** Esta herramienta apoya la intervención pedagógica temprana. "
        "Sus predicciones no constituyen un diagnóstico definitivo ni deben usarse como mecanismo automático de sanción o exclusión."
    )

    if not BEST_MODEL_PATH.exists():
        st.error(
            f"No se encontró el modelo entrenado en `{BEST_MODEL_PATH}`. "
            "Ejecute primero `python -m src.train`."
        )
        return

    model = get_model()
    metadata = load_model_metadata(MODEL_METADATA_PATH)
    eval_summary = _load_json(EVALUATION_JSON_PATH)
    eda_summary = _load_json(EDA_JSON_PATH)
    fairness_report = _load_json(FAIRNESS_JSON_PATH)
    registry_entries = _load_registry(MODEL_REGISTRY_PATH)

    if metadata:
        metrics = metadata.get("best_model_metrics", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Modelo activo", metadata.get("best_model_name", "N/A"))
        c2.metric("Accuracy (prueba)", f"{metrics.get('accuracy', 0) * 100:.1f}%")
        c3.metric("F1-score macro", f"{metrics.get('f1_macro', 0):.3f}")
        c4.metric("Recall clase Bajo", f"{metrics.get('recall_bajo', 0) * 100:.1f}%")

    tab_ind, tab_batch, tab_models, tab_eda, tab_fairness = st.tabs(
        [
            "🔍 Predicción Individual",
            "📋 Predicción por Lotes (No vistos)",
            "📊 Comparación de Modelos",
            "📈 Análisis Exploratorio (EDA)",
            "🛡️ Equidad, Errores y Monitoreo",
        ]
    )

    with tab_ind:
        st.subheader("Evaluar estudiante individual")
        preset_name = st.selectbox("Cargar valores base de ejemplo", list(PRESET_PROFILES.keys()))
        base = PRESET_PROFILES[preset_name]

        with st.form("student_prediction_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**1. Historial académico y estudio**")
                g1 = st.number_input(FIELD_LABELS_ES["G1"], 0, 20, int(base["G1"]))
                g2 = st.number_input(FIELD_LABELS_ES["G2"], 0, 20, int(base["G2"]))
                failures = st.number_input(FIELD_LABELS_ES["failures"], 0, 4, int(base["failures"]))
                absences = st.number_input(FIELD_LABELS_ES["absences"], 0, 93, int(base["absences"]))
                studytime = st.selectbox(
                    FIELD_LABELS_ES["studytime"],
                    [1, 2, 3, 4],
                    index=[1, 2, 3, 4].index(int(base["studytime"])),
                    format_func=lambda v: OPTION_LABELS_ES["studytime"].get(v, str(v)),
                )
                schoolsup = st.selectbox(
                    FIELD_LABELS_ES["schoolsup"],
                    CATEGORICAL_OPTIONS["schoolsup"],
                    index=CATEGORICAL_OPTIONS["schoolsup"].index(base["schoolsup"]),
                    format_func=lambda v: OPTION_LABELS_ES["yes_no"].get(v, str(v)),
                )
                paid = st.selectbox(
                    FIELD_LABELS_ES["paid"],
                    CATEGORICAL_OPTIONS["paid"],
                    index=CATEGORICAL_OPTIONS["paid"].index(base["paid"]),
                    format_func=lambda v: OPTION_LABELS_ES["yes_no"].get(v, str(v)),
                )
                higher = st.selectbox(
                    FIELD_LABELS_ES["higher"],
                    CATEGORICAL_OPTIONS["higher"],
                    index=CATEGORICAL_OPTIONS["higher"].index(base["higher"]),
                    format_func=lambda v: OPTION_LABELS_ES["yes_no"].get(v, str(v)),
                )
                activities = st.selectbox(
                    FIELD_LABELS_ES["activities"],
                    CATEGORICAL_OPTIONS["activities"],
                    index=CATEGORICAL_OPTIONS["activities"].index(base["activities"]),
                    format_func=lambda v: OPTION_LABELS_ES["yes_no"].get(v, str(v)),
                )

            with col2:
                st.markdown("**2. Contexto familiar y escolar**")
                age = st.number_input(
                    FIELD_LABELS_ES["age"],
                    NUMERIC_BOUNDS["age"][0],
                    NUMERIC_BOUNDS["age"][1],
                    int(base["age"]),
                )
                school = st.selectbox(
                    FIELD_LABELS_ES["school"],
                    CATEGORICAL_OPTIONS["school"],
                    index=CATEGORICAL_OPTIONS["school"].index(base["school"]),
                    format_func=lambda v: OPTION_LABELS_ES["school"].get(v, str(v)),
                )
                sex = st.selectbox(
                    FIELD_LABELS_ES["sex"],
                    CATEGORICAL_OPTIONS["sex"],
                    index=CATEGORICAL_OPTIONS["sex"].index(base["sex"]),
                    format_func=lambda v: OPTION_LABELS_ES["sex"].get(v, str(v)),
                )
                address = st.selectbox(
                    FIELD_LABELS_ES["address"],
                    CATEGORICAL_OPTIONS["address"],
                    index=CATEGORICAL_OPTIONS["address"].index(base["address"]),
                    format_func=lambda v: OPTION_LABELS_ES["address"].get(v, str(v)),
                )
                famsize = st.selectbox(
                    FIELD_LABELS_ES["famsize"],
                    CATEGORICAL_OPTIONS["famsize"],
                    index=CATEGORICAL_OPTIONS["famsize"].index(base["famsize"]),
                    format_func=lambda v: OPTION_LABELS_ES["famsize"].get(v, str(v)),
                )
                pstatus = st.selectbox(
                    FIELD_LABELS_ES["Pstatus"],
                    CATEGORICAL_OPTIONS["Pstatus"],
                    index=CATEGORICAL_OPTIONS["Pstatus"].index(base["Pstatus"]),
                    format_func=lambda v: OPTION_LABELS_ES["Pstatus"].get(v, str(v)),
                )
                guardian = st.selectbox(
                    FIELD_LABELS_ES["guardian"],
                    CATEGORICAL_OPTIONS["guardian"],
                    index=CATEGORICAL_OPTIONS["guardian"].index(base["guardian"]),
                    format_func=lambda v: OPTION_LABELS_ES["guardian"].get(v, str(v)),
                )
                reason = st.selectbox(
                    FIELD_LABELS_ES["reason"],
                    CATEGORICAL_OPTIONS["reason"],
                    index=CATEGORICAL_OPTIONS["reason"].index(base["reason"]),
                    format_func=lambda v: OPTION_LABELS_ES["reason"].get(v, str(v)),
                )
                medu = st.selectbox(
                    FIELD_LABELS_ES["Medu"],
                    [0, 1, 2, 3, 4],
                    index=int(base["Medu"]),
                    format_func=lambda v: OPTION_LABELS_ES["edu"].get(v, str(v)),
                )
                fedu = st.selectbox(
                    FIELD_LABELS_ES["Fedu"],
                    [0, 1, 2, 3, 4],
                    index=int(base["Fedu"]),
                    format_func=lambda v: OPTION_LABELS_ES["edu"].get(v, str(v)),
                )
                mjob = st.selectbox(
                    FIELD_LABELS_ES["Mjob"],
                    CATEGORICAL_OPTIONS["Mjob"],
                    index=CATEGORICAL_OPTIONS["Mjob"].index(base["Mjob"]),
                    format_func=lambda v: OPTION_LABELS_ES["Mjob"].get(v, str(v)),
                )
                fjob = st.selectbox(
                    FIELD_LABELS_ES["Fjob"],
                    CATEGORICAL_OPTIONS["Fjob"],
                    index=CATEGORICAL_OPTIONS["Fjob"].index(base["Fjob"]),
                    format_func=lambda v: OPTION_LABELS_ES["Fjob"].get(v, str(v)),
                )

            with col3:
                st.markdown("**3. Hábitos, apoyo y bienestar**")
                traveltime = st.selectbox(
                    FIELD_LABELS_ES["traveltime"],
                    [1, 2, 3, 4],
                    index=[1, 2, 3, 4].index(int(base["traveltime"])),
                    format_func=lambda v: OPTION_LABELS_ES["traveltime"].get(v, str(v)),
                )
                famsup = st.selectbox(
                    FIELD_LABELS_ES["famsup"],
                    CATEGORICAL_OPTIONS["famsup"],
                    index=CATEGORICAL_OPTIONS["famsup"].index(base["famsup"]),
                    format_func=lambda v: OPTION_LABELS_ES["yes_no"].get(v, str(v)),
                )
                nursery = st.selectbox(
                    FIELD_LABELS_ES["nursery"],
                    CATEGORICAL_OPTIONS["nursery"],
                    index=CATEGORICAL_OPTIONS["nursery"].index(base["nursery"]),
                    format_func=lambda v: OPTION_LABELS_ES["yes_no"].get(v, str(v)),
                )
                internet = st.selectbox(
                    FIELD_LABELS_ES["internet"],
                    CATEGORICAL_OPTIONS["internet"],
                    index=CATEGORICAL_OPTIONS["internet"].index(base["internet"]),
                    format_func=lambda v: OPTION_LABELS_ES["yes_no"].get(v, str(v)),
                )
                romantic = st.selectbox(
                    FIELD_LABELS_ES["romantic"],
                    CATEGORICAL_OPTIONS["romantic"],
                    index=CATEGORICAL_OPTIONS["romantic"].index(base["romantic"]),
                    format_func=lambda v: OPTION_LABELS_ES["yes_no"].get(v, str(v)),
                )
                famrel = st.slider(FIELD_LABELS_ES["famrel"], 1, 5, int(base["famrel"]))
                freetime = st.slider(FIELD_LABELS_ES["freetime"], 1, 5, int(base["freetime"]))
                goout = st.slider(FIELD_LABELS_ES["goout"], 1, 5, int(base["goout"]))
                dalc = st.slider(FIELD_LABELS_ES["Dalc"], 1, 5, int(base["Dalc"]))
                walc = st.slider(FIELD_LABELS_ES["Walc"], 1, 5, int(base["Walc"]))
                health = st.slider(FIELD_LABELS_ES["health"], 1, 5, int(base["health"]))

            submitted = st.form_submit_button("Predecir nivel de rendimiento", type="primary")

        if submitted:
            payload = {
                "school": school,
                "sex": sex,
                "age": age,
                "address": address,
                "famsize": famsize,
                "Pstatus": pstatus,
                "Medu": medu,
                "Fedu": fedu,
                "Mjob": mjob,
                "Fjob": fjob,
                "reason": reason,
                "guardian": guardian,
                "traveltime": traveltime,
                "studytime": studytime,
                "failures": failures,
                "schoolsup": schoolsup,
                "famsup": famsup,
                "paid": paid,
                "activities": activities,
                "nursery": nursery,
                "higher": higher,
                "internet": internet,
                "romantic": romantic,
                "famrel": famrel,
                "freetime": freetime,
                "goout": goout,
                "Dalc": dalc,
                "Walc": walc,
                "health": health,
                "absences": absences,
                "G1": g1,
                "G2": g2,
            }
            prediction = predict_student(payload, model=model, log_event=True)
            _render_prediction_result(prediction)

    with tab_batch:
        st.subheader("Predicción sobre registros no vistos en entrenamiento")
        source_mode = st.radio(
            "Fuente de datos",
            ["Conjunto de prueba reservado (holdout)", "Subir archivo CSV"],
            horizontal=True,
        )

        batch_df = None
        if source_mode == "Conjunto de prueba reservado (holdout)":
            if TEST_HOLDOUT_CSV_PATH.exists():
                batch_df = pd.read_csv(TEST_HOLDOUT_CSV_PATH)
                st.caption(
                    f"Cargados {len(batch_df)} registros de `{TEST_HOLDOUT_CSV_PATH.name}` "
                    "(excluidos del entrenamiento)."
                )
            else:
                st.warning("No se encontró `test_holdout.csv`. Ejecute `python -m src.train`.")
        else:
            uploaded = st.file_uploader("Suba un archivo CSV (separador ',' o ';')", type=["csv"])
            if uploaded is not None:
                sep = st.selectbox("Separador CSV", [",", ";"], index=0)
                batch_df = pd.read_csv(uploaded, sep=sep)

        if batch_df is not None:
            scored_df = predict_batch(batch_df, model=model, log_event=True)
            drift_report = detect_batch_drift(batch_df)
            drifted_labels = [
                FIELD_LABELS_ES.get(f, f) for f in drift_report.get("drifted_features", [])
            ]
            if drift_report["status"] == "DRIFT_DETECTED":
                st.error(
                    f"**Alerta de Data Drift ({drift_report['status']}):** {drift_report['recommendation']} "
                    f"Variables afectadas: {', '.join(drifted_labels)}"
                )
            elif drift_report["status"] == "WARNING":
                st.warning(
                    f"**Advertencia de Data Drift:** {drift_report['recommendation']} "
                    f"Variables afectadas: {', '.join(drifted_labels)}"
                )
            elif drift_report["status"] == "OK":
                st.success(f"**Monitoreo de Data Drift (OK):** {drift_report['recommendation']}")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total evaluados", len(scored_df))
            k2.metric("Predicción Bajo", int((scored_df["predicho_nivel"] == "Bajo").sum()))
            k3.metric("Predicción Medio", int((scored_df["predicho_nivel"] == "Medio").sum()))
            k4.metric("Predicción Alto", int((scored_df["predicho_nivel"] == "Alto").sum()))

            if TARGET_COL in scored_df.columns:
                acc = float((scored_df["predicho_nivel"] == scored_df[TARGET_COL]).mean())
                st.caption(f"Exactitud verificada sobre este lote no visto: **{acc * 100:.2f}%**")

            filter_levels = st.multiselect(
                "Filtrar por nivel predicho",
                CLASS_LABELS,
                default=CLASS_LABELS,
            )
            filtered = scored_df[scored_df["predicho_nivel"].isin(filter_levels)]
            display_cols = [
                c
                for c in [
                    "G1",
                    "G2",
                    "absences",
                    "failures",
                    "studytime",
                    TARGET_COL,
                    "predicho_nivel",
                    "prob_Bajo",
                    "prob_Medio",
                    "prob_Alto",
                    "confianza",
                ]
                if c in filtered.columns and c != FINAL_GRADE_COL
            ]
            st.dataframe(filtered[display_cols], use_container_width=True)
            st.download_button(
                "Descargar reporte de predicciones (CSV)",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="reporte_predicciones_rendimiento.csv",
                mime="text/csv",
            )

    with tab_models:
        st.subheader("Comparación experimental de algoritmos supervisados")
        if COMPARISON_CSV_PATH.exists():
            comp_df = pd.read_csv(COMPARISON_CSV_PATH)
            st.dataframe(comp_df, use_container_width=True)

        if metadata:
            st.markdown(
                f"**Criterio de selección:** `{metadata.get('selection_criterion')}` — "
                f"prioriza equilibrar desempeño global (`F1-macro`) y sensibilidad para detectar estudiantes en riesgo (`Recall clase Bajo`)."
            )

        for fig_name, caption in [
            ("05_comparacion_modelos.png", "Comparación de métricas en el conjunto de prueba"),
            ("06_matrices_confusion.png", "Matrices de confusión por algoritmo"),
            ("07_importancia_caracteristicas.png", "Variables más influyentes (Permutation Importance)"),
            ("08_curvas_roc_pr.png", "Curvas ROC y Precision-Recall (detección clase Bajo)"),
        ]:
            fig_path = FIGURES_DIR / fig_name
            if fig_path.exists():
                st.image(str(fig_path), caption=caption, use_container_width=True)

        if eval_summary.get("early_warning_without_g1_g2"):
            st.subheader("Experimento complementario: alerta temprana sin notas parciales (sin G1 ni G2)")
            ew_rows = [
                {
                    "modelo": name,
                    "accuracy": m["accuracy"],
                    "f1_macro": m["f1_macro"],
                    "recall_bajo": m["recall_bajo"],
                }
                for name, m in eval_summary["early_warning_without_g1_g2"].items()
            ]
            st.dataframe(pd.DataFrame(ew_rows), use_container_width=True)

    with tab_eda:
        st.subheader("Análisis exploratorio y prevención de fuga de información (Data Leakage)")
        if eda_summary:
            audit = eda_summary.get("audit", {})
            e1, e2, e3 = st.columns(3)
            e1.metric("Registros analizados", audit.get("rows", 0))
            e2.metric("Valores nulos", audit.get("total_nulls", 0))
            e3.metric("Duplicados", audit.get("duplicate_rows", 0))
            st.markdown(
                "La variable objetivo `nivel_rendimiento` se construye a partir de `G3` (`Bajo < 10`, `Medio 10-13`, `Alto >= 14`) "
                "y **`G3` es eliminada estrictamente de las variables de entrada** para evitar fuga de información."
            )

        for fig_name, caption in [
            ("01_distribucion_nivel_rendimiento.png", "Distribución de clases objetivo y nota final G3"),
            ("02_notas_parciales_vs_rendimiento.png", "Relación entre notas parciales G1/G2 y nivel final"),
            ("03_factores_comportamiento.png", "Ausencias, reprobaciones, estudio e intención superior"),
            ("04_correlacion_numericas.png", "Correlaciones entre variables numéricas"),
        ]:
            fig_path = FIGURES_DIR / fig_name
            if fig_path.exists():
                st.image(str(fig_path), caption=caption, use_container_width=True)

    with tab_fairness:
        st.subheader("Auditoría de Equidad, Análisis de Errores y Monitoreo CRISP-DM")
        if fairness_report:
            go_no_go = fairness_report.get("go_no_go", {})
            status = go_no_go.get("status", "N/A")
            if status == "GO":
                st.success(f"**Dictamen Go/No-Go: {status}** — {go_no_go.get('rationale', '')}")
            elif status == "CONDITIONAL_GO":
                st.warning(f"**Dictamen Go/No-Go: {status}** — {go_no_go.get('rationale', '')}")
            else:
                st.error(f"**Dictamen Go/No-Go: {status}** — {go_no_go.get('rationale', '')}")

            checks = go_no_go.get("checks", {})
            if checks:
                checks_df = pd.DataFrame(
                    [{"Criterio": k, "Aprobado": "Sí" if v else "No"} for k, v in checks.items()]
                )
                st.dataframe(checks_df, use_container_width=True)

            st.markdown("### Desempeño desagregado por atributos sensibles (Fairness)")
            for attr, info in fairness_report.get("subgroups", {}).items():
                attr_label = SENSITIVE_ATTR_LABELS_ES.get(attr, attr)
                st.markdown(
                    f"**Atributo `{attr_label}`** — Brecha máxima en Recall(Bajo): "
                    f"`{info.get('max_recall_bajo_gap', 0):.4f}` "
                    f"({'Alerta' if info.get('fairness_alert') else 'Dentro de umbral'})"
                )
                grp_rows = [
                    {"subgrupo": SUBGROUP_VALUE_LABELS_ES.get(grp, grp), **vals}
                    for grp, vals in info.get("groups", {}).items()
                ]
                st.dataframe(pd.DataFrame(grp_rows), use_container_width=True)

            st.markdown(
                f"### Análisis cualitativo de falsos negativos en clase Bajo "
                f"({fairness_report.get('false_negatives_bajo_count', 0)} casos)"
            )
            fn_list = fairness_report.get("false_negatives_bajo", [])
            if fn_list:
                fn_df = pd.DataFrame(fn_list)
                if "sex" in fn_df.columns:
                    fn_df["sex"] = fn_df["sex"].map(
                        lambda v: SUBGROUP_VALUE_LABELS_ES.get(v, v)
                    )
                if "school" in fn_df.columns:
                    fn_df["school"] = fn_df["school"].map(
                        lambda v: SUBGROUP_VALUE_LABELS_ES.get(v, v)
                    )
                st.dataframe(fn_df, use_container_width=True)
        else:
            st.info("Ejecute `python -m src.train` para generar la auditoría de equidad y errores.")

        if registry_entries:
            st.markdown("### Historial de experimentos registrados (`models/registry.json`)")
            st.dataframe(pd.DataFrame(registry_entries), use_container_width=True)

        st.markdown(
            "**Protocolo operativo de mantenimiento:** Reentrenar el modelo al cierre de cada periodo académico "
            "con las nuevas notas `G3` consolidadas, o inmediatamente si el monitoreo detecta `DRIFT_DETECTED`."
        )


if __name__ == "__main__":
    main()
