"""Exploratory Data Analysis (EDA) and chart generation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency

from src.config import (
    CLASS_LABELS,
    EDA_JSON_PATH,
    FIGURES_DIR,
    FINAL_GRADE_COL,
    RAW_DATA_MAT,
    RAW_DATA_POR,
    REPORTS_DIR,
    SENSITIVE_ATTRIBUTES,
    TARGET_COL,
)
from src.data_prep import add_performance_target, audit_dataset, load_raw_dataset

PALETTE = {"Bajo": "#d9534f", "Medio": "#f0ad4e", "Alto": "#2e8b57"}


def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.bbox"] = "tight"


def generate_eda_figures(labeled_df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> list[str]:
    """Create labeled EDA figures and return generated file paths."""
    _configure_plot_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Target class distribution and G3 histogram
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    counts = labeled_df[TARGET_COL].value_counts().reindex(CLASS_LABELS, fill_value=0)
    bars = axes[0].bar(
        counts.index,
        counts.values,
        color=[PALETTE[label] for label in counts.index],
        edgecolor="#222222",
    )
    axes[0].set_title("Distribución de nivel_rendimiento")
    axes[0].set_xlabel("Nivel de rendimiento")
    axes[0].set_ylabel("Cantidad de estudiantes")
    for bar, count in zip(bars, counts.values):
        pct = (count / len(labeled_df)) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 4,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(counts.values) * 1.18)

    sns.histplot(labeled_df[FINAL_GRADE_COL], bins=20, kde=True, ax=axes[1], color="#3b7ddd")
    axes[1].axvline(9.5, color=PALETTE["Bajo"], linestyle="--", linewidth=1.8, label="Corte Bajo (<10)")
    axes[1].axvline(13.5, color=PALETTE["Alto"], linestyle="--", linewidth=1.8, label="Corte Alto (>=14)")
    axes[1].set_title("Distribución de nota final (G3, escala 0-20)")
    axes[1].set_xlabel("G3 (usada solo para definir target)")
    axes[1].set_ylabel("Frecuencia")
    axes[1].legend()

    path_1 = output_dir / "01_distribucion_nivel_rendimiento.png"
    fig.savefig(path_1)
    plt.close(fig)
    generated.append(str(path_1))

    # 2. Partial grades (G1, G2) vs performance level
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, grade_col, title in [
        (axes[0], "G1", "Nota del primer periodo (G1) por nivel"),
        (axes[1], "G2", "Nota del segundo periodo (G2) por nivel"),
    ]:
        sns.boxplot(
            data=labeled_df,
            x=TARGET_COL,
            y=grade_col,
            order=CLASS_LABELS,
            hue=TARGET_COL,
            palette=PALETTE,
            legend=False,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Nivel de rendimiento")
        ax.set_ylabel(f"Calificación {grade_col} (0-20)")

    path_2 = output_dir / "02_notas_parciales_vs_rendimiento.png"
    fig.savefig(path_2)
    plt.close(fig)
    generated.append(str(path_2))

    # 3. Behavioral and academic history factors
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    sns.boxplot(
        data=labeled_df,
        x=TARGET_COL,
        y="absences",
        order=CLASS_LABELS,
        hue=TARGET_COL,
        palette=PALETTE,
        legend=False,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Ausencias escolares por nivel")
    axes[0, 0].set_xlabel("Nivel de rendimiento")
    axes[0, 0].set_ylabel("Número de ausencias")

    sns.barplot(
        data=labeled_df,
        x=TARGET_COL,
        y="failures",
        order=CLASS_LABELS,
        hue=TARGET_COL,
        palette=PALETTE,
        legend=False,
        errorbar="ci",
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Promedio de reprobaciones previas (failures)")
    axes[0, 1].set_xlabel("Nivel de rendimiento")
    axes[0, 1].set_ylabel("Reprobaciones previas (media)")

    sns.barplot(
        data=labeled_df,
        x=TARGET_COL,
        y="studytime",
        order=CLASS_LABELS,
        hue=TARGET_COL,
        palette=PALETTE,
        legend=False,
        errorbar="ci",
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Tiempo semanal de estudio (escala 1-4)")
    axes[1, 0].set_xlabel("Nivel de rendimiento")
    axes[1, 0].set_ylabel("Nivel studytime (media)")

    higher_pct = (
        pd.crosstab(labeled_df["higher"], labeled_df[TARGET_COL], normalize="index")
        .reindex(columns=CLASS_LABELS, fill_value=0)
        * 100
    )
    higher_pct.plot(
        kind="bar",
        stacked=True,
        color=[PALETTE[c] for c in CLASS_LABELS],
        ax=axes[1, 1],
        edgecolor="#222222",
    )
    axes[1, 1].set_title("Rendimiento según intención de educación superior (higher)")
    axes[1, 1].set_xlabel("Desea educación superior (higher)")
    axes[1, 1].set_ylabel("Porcentaje (%)")
    axes[1, 1].tick_params(axis="x", rotation=0)
    axes[1, 1].legend(title="Nivel")

    fig.tight_layout()
    path_3 = output_dir / "03_factores_comportamiento.png"
    fig.savefig(path_3)
    plt.close(fig)
    generated.append(str(path_3))

    # 4. Numeric correlation heatmap
    corr_cols = [
        "G3",
        "G2",
        "G1",
        "failures",
        "studytime",
        "absences",
        "age",
        "Medu",
        "Fedu",
        "Dalc",
        "Walc",
        "goout",
        "freetime",
    ]
    corr_matrix = labeled_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Matriz de correlación de variables numéricas clave")
    path_4 = output_dir / "04_correlacion_numericas.png"
    fig.savefig(path_4)
    plt.close(fig)
    generated.append(str(path_4))

    return generated


def _compute_outlier_analysis(labeled_df: pd.DataFrame) -> dict:
    """Quantify IQR outliers for key numeric columns and G3 == 0 cases."""
    cols = ["absences", "G1", "G2", "G3", "age"]
    outliers: dict[str, dict] = {}
    n_rows = len(labeled_df)
    for col in cols:
        series = pd.to_numeric(labeled_df[col], errors="coerce").dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (series < lower) | (series > upper)
        count = int(mask.sum())
        outliers[col] = {
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "lower_bound": round(lower, 2),
            "upper_bound": round(upper, 2),
            "outlier_count": count,
            "outlier_pct": round((count / n_rows) * 100, 2) if n_rows else 0.0,
        }

    g3_zero_count = int((labeled_df[FINAL_GRADE_COL] == 0).sum())
    return {
        "iqr_by_column": outliers,
        "g3_zero_count": g3_zero_count,
        "g3_zero_pct": round((g3_zero_count / n_rows) * 100, 2) if n_rows else 0.0,
    }


def _compute_categorical_chi2(labeled_df: pd.DataFrame) -> list[dict]:
    """Run Chi-square independence tests and Cramer's V against target."""
    candidate_cols = [
        "higher",
        "schoolsup",
        "famsup",
        "school",
        "sex",
        "address",
        "internet",
        "Mjob",
        "Fjob",
        "paid",
        "activities",
    ]
    rows: list[dict] = []
    n_total = len(labeled_df)
    for col in candidate_cols:
        if col not in labeled_df.columns:
            continue
        ct = pd.crosstab(labeled_df[col], labeled_df[TARGET_COL])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        chi2, p_value, dof, _ = chi2_contingency(ct)
        min_dim = min(ct.shape) - 1
        cramers_v = float(np.sqrt(chi2 / (n_total * min_dim))) if min_dim > 0 and n_total > 0 else 0.0
        rows.append(
            {
                "variable": col,
                "chi2": round(float(chi2), 3),
                "p_value": round(float(p_value), 6),
                "dof": int(dof),
                "cramers_v": round(cramers_v, 4),
                "significant_005": bool(p_value < 0.05),
            }
        )
    rows.sort(key=lambda r: r["cramers_v"], reverse=True)
    return rows


def _compute_sensitive_distributions(labeled_df: pd.DataFrame) -> dict:
    """Compute target percentage distribution across sensitive attributes."""
    dists: dict[str, dict] = {}
    for col in SENSITIVE_ATTRIBUTES:
        if col not in labeled_df.columns:
            continue
        ct = (
            pd.crosstab(labeled_df[col], labeled_df[TARGET_COL], normalize="index")
            .reindex(columns=CLASS_LABELS, fill_value=0.0)
            * 100.0
        )
        dists[col] = {
            str(idx): {label: round(float(row[label]), 2) for label in CLASS_LABELS}
            for idx, row in ct.iterrows()
        }
    return dists


def compute_eda_summary(labeled_df: pd.DataFrame) -> dict:
    """Compute structured EDA findings for reporting."""
    audit = audit_dataset(labeled_df)
    grouped = (
        labeled_df.groupby(TARGET_COL)[["G1", "G2", "G3", "absences", "failures", "studytime", "Dalc", "Walc"]]
        .mean()
        .reindex(CLASS_LABELS)
        .round(2)
        .to_dict(orient="index")
    )
    corr_with_g3 = (
        labeled_df.select_dtypes(include=[np.number])
        .corr()[FINAL_GRADE_COL]
        .drop(labels=[FINAL_GRADE_COL])
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .round(3)
        .to_dict()
    )
    return {
        "audit": audit,
        "group_means_by_level": grouped,
        "numeric_correlations_with_g3": corr_with_g3,
        "outlier_analysis": _compute_outlier_analysis(labeled_df),
        "categorical_chi2_tests": _compute_categorical_chi2(labeled_df),
        "sensitive_group_distributions": _compute_sensitive_distributions(labeled_df),
    }


def run_eda(dataset_path: Path = RAW_DATA_POR) -> dict:
    """Execute full EDA pipeline and persist summary JSON and figures."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_dataset(dataset_path)
    labeled_df = add_performance_target(raw_df)
    summary = compute_eda_summary(labeled_df)
    summary["figures"] = generate_eda_figures(labeled_df, FIGURES_DIR)

    if RAW_DATA_MAT.exists() and Path(dataset_path).resolve() == RAW_DATA_POR.resolve():
        mat_labeled = add_performance_target(load_raw_dataset(RAW_DATA_MAT))
        summary["secondary_dataset_mat_eda"] = compute_eda_summary(mat_labeled)

    with open(EDA_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return summary


if __name__ == "__main__":
    result = run_eda()
    print(f"EDA completed. Rows={result['audit']['rows']}, Nulls={result['audit']['total_nulls']}")
    print(f"Class counts={result['audit']['target_counts']}")
