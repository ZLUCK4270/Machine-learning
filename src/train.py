"""Model training, GridSearchCV tuning, evaluation, fairness audit, and persistence."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    CLASS_LABELS,
    COMPARISON_CSV_PATH,
    CV_FOLDS,
    DRIFT_BASELINE_PATH,
    EARLY_WARNING_EXCLUDED_FEATURES,
    EVALUATION_JSON_PATH,
    FAIRNESS_JSON_PATH,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    MODEL_REGISTRY_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_DATA_MAT,
    RAW_DATA_POR,
    REPORTS_DIR,
    SENSITIVE_ATTRIBUTES,
    SUCCESS_CRITERIA,
    TARGET_COL,
    UNSEEN_DEMO_CSV_PATH,
)
from src.data_prep import (
    AcademicFeatureEngineer,
    audit_dataset,
    build_preprocessor,
    get_engineered_numeric_columns,
    load_raw_dataset,
    prepare_features_and_target,
    split_dataset,
)
from src.monitoring import save_drift_baseline


def build_candidate_specs(random_state: int = RANDOM_STATE) -> dict[str, tuple[object, dict]]:
    """Return estimator instances and hyperparameter search grids for 5 classifiers."""
    return {
        "Regresión Logística": (
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                random_state=random_state,
            ),
            {"classifier__C": [0.1, 0.5, 1.0, 2.0]},
        ),
        "Árbol de Decisión": (
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=random_state,
            ),
            {"classifier__max_depth": [4, 5, 7], "classifier__min_samples_leaf": [5, 8, 12]},
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=1,
            ),
            {"classifier__max_depth": [6, 10, None], "classifier__min_samples_leaf": [2, 4]},
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                class_weight="balanced",
                random_state=random_state,
            ),
            {"classifier__max_depth": [3, 5], "classifier__learning_rate": [0.05, 0.1]},
        ),
        "K-Nearest Neighbors (KNN)": (
            KNeighborsClassifier(),
            {"classifier__n_neighbors": [5, 9, 15], "classifier__weights": ["uniform", "distance"]},
        ),
    }


def _educational_score_func(y_true: pd.Series, y_pred: np.ndarray) -> float:
    """Risk-aware GridSearchCV score balancing F1-macro and Recall(Bajo)."""
    f1_mac = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    rec_bajo = float(recall_score(y_true, y_pred, labels=["Bajo"], average="macro", zero_division=0))
    return 0.5 * f1_mac + 0.5 * rec_bajo


def _compute_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    classes: list[str] | None = None,
) -> dict:
    """Compute overall, per-class, calibration, ROC/PR-AUC, and pedagogical cost metrics."""
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)

    accuracy = float(accuracy_score(y_true, y_pred))
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    recall_bajo = float(report["Bajo"]["recall"])
    f1_bajo = float(report["Bajo"]["f1-score"])

    # Educational risk-aware selection score: balances macro F1, Recall(Bajo), and Accuracy.
    selection_score = float(0.45 * f1_macro + 0.35 * recall_bajo + 0.20 * accuracy)

    fn_bajo = int(cm[0, 1] + cm[0, 2])
    fp_bajo = int(cm[1, 0] + cm[2, 0])
    pedagogical_cost = float(
        SUCCESS_CRITERIA["cost_fn_bajo"] * fn_bajo
        + SUCCESS_CRITERIA["cost_fp_bajo"] * fp_bajo
    )

    per_class = {
        label: {
            "precision": round(float(report[label]["precision"]), 4),
            "recall": round(float(report[label]["recall"]), 4),
            "f1_score": round(float(report[label]["f1-score"]), 4),
            "support": int(report[label]["support"]),
        }
        for label in CLASS_LABELS
    }

    metrics = {
        "accuracy": round(accuracy, 4),
        "precision_macro": round(precision_macro, 4),
        "recall_macro": round(recall_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "recall_bajo": round(recall_bajo, 4),
        "f1_bajo": round(f1_bajo, 4),
        "selection_score": round(selection_score, 4),
        "fn_bajo": fn_bajo,
        "fp_bajo": fp_bajo,
        "pedagogical_cost": round(pedagogical_cost, 2),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }

    if y_proba is not None and classes is not None:
        class_to_idx = {str(cls): idx for idx, cls in enumerate(classes)}
        ordered_proba = np.column_stack([y_proba[:, class_to_idx[lbl]] for lbl in CLASS_LABELS])
        y_true_bin = label_binarize(y_true, classes=CLASS_LABELS)
        y_is_bajo = (np.asarray(y_true) == "Bajo").astype(int)
        p_bajo = ordered_proba[:, 0]

        metrics["roc_auc_ovr"] = round(
            float(roc_auc_score(y_true_bin, ordered_proba, multi_class="ovr", average="macro")),
            4,
        )
        metrics["pr_auc_bajo"] = round(float(average_precision_score(y_is_bajo, p_bajo)), 4)
        metrics["brier_bajo"] = round(float(brier_score_loss(y_is_bajo, p_bajo)), 4)

    return metrics


def _evaluate_candidate_suite(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numeric_cols: list[str],
    categorical_cols: list[str],
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, dict], dict[str, Pipeline]]:
    """Tune, cross-validate, and evaluate all candidate models on the test holdout."""
    specs = build_candidate_specs(random_state=random_state)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)
    tuning_scorer = make_scorer(_educational_score_func)
    engineered_num_cols = get_engineered_numeric_columns(numeric_cols)

    results: dict[str, dict] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, (estimator, param_grid) in specs.items():
        base_pipeline = Pipeline(
            steps=[
                ("feature_engineer", AcademicFeatureEngineer()),
                ("preprocessor", build_preprocessor(engineered_num_cols, categorical_cols)),
                ("classifier", estimator),
            ]
        )

        search = GridSearchCV(
            estimator=base_pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring=tuning_scorer,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_

        cv_scores = cross_validate(
            best_pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            n_jobs=1,
        )

        y_pred = best_pipe.predict(X_test)
        y_proba = best_pipe.predict_proba(X_test)
        metrics = _compute_metrics(
            y_test,
            y_pred,
            y_proba=y_proba,
            classes=[str(c) for c in best_pipe.classes_],
        )
        metrics["best_params"] = {
            k.replace("classifier__", ""): v for k, v in search.best_params_.items()
        }
        metrics["cv_accuracy_mean"] = round(float(np.mean(cv_scores["test_accuracy"])), 4)
        metrics["cv_accuracy_std"] = round(float(np.std(cv_scores["test_accuracy"])), 4)
        metrics["cv_f1_macro_mean"] = round(float(np.mean(cv_scores["test_f1_macro"])), 4)
        metrics["cv_f1_macro_std"] = round(float(np.std(cv_scores["test_f1_macro"])), 4)

        results[name] = metrics
        fitted_pipelines[name] = best_pipe

    return results, fitted_pipelines


def evaluate_fairness_and_errors(
    best_model_name: str,
    best_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_metrics: dict,
    output_path: Path = FAIRNESS_JSON_PATH,
) -> dict:
    """Audit subgroup fairness, extract Bajo false negatives, and evaluate Go/No-Go."""
    y_pred = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test)
    classes = [str(c) for c in best_pipeline.classes_]
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

    subgroups: dict[str, dict] = {}
    any_fairness_alert = False

    for attr in SENSITIVE_ATTRIBUTES:
        if attr not in X_test.columns:
            continue
        group_metrics: dict[str, dict] = {}
        bajo_recalls: list[float] = []

        for val in sorted(X_test[attr].astype(str).unique()):
            mask = X_test[attr].astype(str) == val
            y_sub = y_test[mask]
            pred_sub = y_pred[mask.values]
            support_bajo = int((y_sub == "Bajo").sum())
            acc_sub = round(float(accuracy_score(y_sub, pred_sub)), 4)
            f1_sub = round(float(f1_score(y_sub, pred_sub, average="macro", zero_division=0)), 4)

            if support_bajo > 0:
                rec_bajo = round(
                    float(
                        recall_score(
                            y_sub,
                            pred_sub,
                            labels=["Bajo"],
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    4,
                )
                bajo_recalls.append(rec_bajo)
            else:
                rec_bajo = None

            group_metrics[val] = {
                "count": int(mask.sum()),
                "support_bajo": support_bajo,
                "accuracy": acc_sub,
                "recall_bajo": rec_bajo,
                "f1_macro": f1_sub,
            }

        gap = round(max(bajo_recalls) - min(bajo_recalls), 4) if len(bajo_recalls) >= 2 else 0.0
        alert = bool(gap > SUCCESS_CRITERIA["max_subgroup_recall_gap"])
        if alert:
            any_fairness_alert = True

        subgroups[attr] = {
            "groups": group_metrics,
            "max_recall_bajo_gap": gap,
            "fairness_alert": alert,
        }

    # Qualitative error analysis for missed at-risk students (real == Bajo, pred != Bajo)
    false_negatives: list[dict] = []
    p_bajo_arr = y_proba[:, class_to_idx["Bajo"]]
    p_medio_arr = y_proba[:, class_to_idx["Medio"]]
    for pos, (idx, row) in enumerate(X_test.iterrows()):
        real_val = str(y_test.iloc[pos])
        pred_val = str(y_pred[pos])
        if real_val == "Bajo" and pred_val != "Bajo":
            false_negatives.append(
                {
                    "student_test_id": int(idx),
                    "G1": int(row["G1"]),
                    "G2": int(row["G2"]),
                    "absences": int(row["absences"]),
                    "failures": int(row["failures"]),
                    "studytime": int(row["studytime"]),
                    "sex": str(row["sex"]),
                    "school": str(row["school"]),
                    "predicho_nivel": pred_val,
                    "prob_Bajo": round(float(p_bajo_arr[pos]), 4),
                    "prob_Medio": round(float(p_medio_arr[pos]), 4),
                }
            )

    checks = {
        "recall_bajo": bool(best_metrics["recall_bajo"] >= SUCCESS_CRITERIA["min_recall_bajo"]),
        "f1_macro": bool(best_metrics["f1_macro"] >= SUCCESS_CRITERIA["min_f1_macro"]),
        "accuracy": bool(best_metrics["accuracy"] >= SUCCESS_CRITERIA["min_accuracy"]),
        "fairness_gap": not any_fairness_alert,
    }
    passed_count = sum(1 for v in checks.values() if v)
    if all(checks.values()):
        status = "GO"
        rationale = "Cumple todos los umbrales técnicos de desempeño y equidad definidos para despliegue."
    elif checks["f1_macro"] and checks["accuracy"] and passed_count >= 2:
        failed_names = [k for k, v in checks.items() if not v]
        status = "CONDITIONAL_GO"
        rationale = (
            f"Desempeño global aprobado, pero presenta brechas en: {', '.join(failed_names)}. "
            "Apto como apoyo docente con monitoreo activo y revisión de casos límite."
        )
    else:
        status = "NO_GO"
        rationale = "No alcanza los umbrales mínimos de calidad requeridos."

    report = {
        "model_name": best_model_name,
        "success_criteria": SUCCESS_CRITERIA,
        "subgroups": subgroups,
        "false_negatives_bajo_count": len(false_negatives),
        "false_negatives_bajo": false_negatives,
        "go_no_go": {
            "status": status,
            "checks": checks,
            "rationale": rationale,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    return report


def _generate_evaluation_figures(
    results: dict[str, dict],
    best_model_name: str,
    best_pipeline: Pipeline,
    fitted_pipelines: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path = FIGURES_DIR,
) -> tuple[list[str], list[dict]]:
    """Generate model comparison, confusion matrices, permutation importance, and ROC/PR charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.bbox"] = "tight"
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 5. Model comparison bar chart (5 models)
    rows = []
    for model_name, m in results.items():
        rows.append({"Modelo": model_name, "Métrica": "Accuracy", "Valor": m["accuracy"]})
        rows.append({"Modelo": model_name, "Métrica": "F1-score (macro)", "Valor": m["f1_macro"]})
        rows.append({"Modelo": model_name, "Métrica": "Recall (macro)", "Valor": m["recall_macro"]})
        rows.append({"Modelo": model_name, "Métrica": "Recall (clase Bajo)", "Valor": m["recall_bajo"]})
    comp_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    sns.barplot(data=comp_df, x="Modelo", y="Valor", hue="Métrica", ax=ax, palette="viridis")
    ax.set_ylim(0, 1.08)
    ax.set_title("Comparación de desempeño de modelos ajustados (conjunto de prueba)")
    ax.set_xlabel("")
    ax.set_ylabel("Puntaje (0 - 1)")
    ax.tick_params(axis="x", rotation=12)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=True)

    path_5 = output_dir / "05_comparacion_modelos.png"
    fig.savefig(path_5)
    plt.close(fig)
    generated.append(str(path_5))

    # 6. Confusion matrices (2x3 grid for 5 models)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for ax, (model_name, m) in zip(axes.flat, results.items()):
        cm = np.array(m["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_LABELS,
            yticklabels=CLASS_LABELS,
            cbar=False,
            ax=ax,
        )
        title_suffix = " (Seleccionado)" if model_name == best_model_name else ""
        ax.set_title(
            f"{model_name}{title_suffix}\nAcc={m['accuracy']:.3f} | Recall(Bajo)={m['recall_bajo']:.3f}"
        )
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Valor real")
    for extra_ax in axes.flat[len(results):]:
        extra_ax.axis("off")
    fig.tight_layout()

    path_6 = output_dir / "06_matrices_confusion.png"
    fig.savefig(path_6)
    plt.close(fig)
    generated.append(str(path_6))

    # 7. Permutation importance on unseen test set for the selected model
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=15,
        random_state=RANDOM_STATE,
        scoring="f1_macro",
        n_jobs=1,
    )
    imp_df = (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .head(15)
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(
        data=imp_df,
        x="importance_mean",
        y="feature",
        color="#2e8b57",
        ax=ax,
    )
    ax.set_title(f"Top 15 variables más influyentes ({best_model_name}, Permutation Importance)")
    ax.set_xlabel("Disminución media en F1-macro al permutar")
    ax.set_ylabel("Variable de entrada")

    path_7 = output_dir / "07_importancia_caracteristicas.png"
    fig.savefig(path_7)
    plt.close(fig)
    generated.append(str(path_7))

    # 8. ROC and Precision-Recall curves for class Bajo (at-risk detection)
    y_is_bajo = (np.asarray(y_test) == "Bajo").astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for model_name, pipe in fitted_pipelines.items():
        classes = [str(c) for c in pipe.classes_]
        bajo_idx = classes.index("Bajo")
        p_bajo = pipe.predict_proba(X_test)[:, bajo_idx]

        fpr, tpr, _ = roc_curve(y_is_bajo, p_bajo)
        roc_val = roc_auc_score(y_is_bajo, p_bajo)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC={roc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_is_bajo, p_bajo)
        ap_val = average_precision_score(y_is_bajo, p_bajo)
        axes[1].plot(rec, prec, linewidth=2, label=f"{model_name} (AP={ap_val:.3f})")

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    axes[0].set_title("Curva ROC (clase Bajo vs Resto)")
    axes[0].set_xlabel("Tasa de Falsos Positivos (FPR)")
    axes[0].set_ylabel("Tasa de Verdaderos Positivos (Recall Bajo)")
    axes[0].legend(fontsize=8, loc="lower right")

    axes[1].set_title("Curva Precision-Recall (detección clase Bajo)")
    axes[1].set_xlabel("Recall (clase Bajo)")
    axes[1].set_ylabel("Precision (clase Bajo)")
    axes[1].legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    path_8 = output_dir / "08_curvas_roc_pr.png"
    fig.savefig(path_8)
    plt.close(fig)
    generated.append(str(path_8))

    return generated, imp_df.round(4).to_dict(orient="records")


def _export_unseen_demo(
    best_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_path: Path = UNSEEN_DEMO_CSV_PATH,
) -> list[dict]:
    """Run inference on unseen holdout records and persist a sample table."""
    preds = best_pipeline.predict(X_test)
    probs = best_pipeline.predict_proba(X_test)
    classes = list(best_pipeline.classes_)

    demo_df = pd.DataFrame(
        {
            "student_test_id": X_test.index,
            "G1": X_test["G1"].values,
            "G2": X_test["G2"].values,
            "absences": X_test["absences"].values,
            "failures": X_test["failures"].values,
            "studytime": X_test["studytime"].values,
            "real_nivel": y_test.values,
            "predicho_nivel": preds,
            "acierto": (preds == y_test.values),
        }
    )
    for idx, cls in enumerate(classes):
        demo_df[f"prob_{cls}"] = np.round(probs[:, idx], 4)

    demo_df.to_csv(output_path, index=False)

    sample_rows = []
    for label in CLASS_LABELS:
        subset = demo_df[demo_df["real_nivel"] == label].head(4)
        sample_rows.extend(subset.to_dict(orient="records"))
    return sample_rows


def _append_model_registry(
    dataset_path: Path,
    best_model_name: str,
    best_metrics: dict,
    go_no_go: dict,
    registry_path: Path = MODEL_REGISTRY_PATH,
) -> list[dict]:
    """Append an immutable experiment record to the model registry JSON."""
    sha256 = hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest()[:16]
    entry = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": Path(dataset_path).name,
        "dataset_sha256_prefix": sha256,
        "best_model_name": best_model_name,
        "best_params": best_metrics.get("best_params", {}),
        "accuracy": best_metrics["accuracy"],
        "f1_macro": best_metrics["f1_macro"],
        "recall_bajo": best_metrics["recall_bajo"],
        "roc_auc_ovr": best_metrics.get("roc_auc_ovr"),
        "pr_auc_bajo": best_metrics.get("pr_auc_bajo"),
        "brier_bajo": best_metrics.get("brier_bajo"),
        "pedagogical_cost": best_metrics.get("pedagogical_cost"),
        "go_no_go_status": go_no_go["status"],
    }

    existing: list[dict] = []
    if Path(registry_path).exists():
        try:
            loaded = json.loads(Path(registry_path).read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
        except json.JSONDecodeError:
            existing = []

    existing.append(entry)
    Path(registry_path).parent.mkdir(parents=True, exist_ok=True)
    Path(registry_path).write_text(
        json.dumps(existing, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return existing


def train_and_evaluate(
    primary_dataset_path: Path = RAW_DATA_POR,
    secondary_dataset_path: Path = RAW_DATA_MAT,
) -> dict:
    """Execute full tuning, comparison, fairness audit, drift baseline, and artifact saving."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Primary dataset (student-por.csv)
    raw_df = load_raw_dataset(primary_dataset_path)
    X, y = prepare_features_and_target(raw_df)
    X_train, X_test, y_train, y_test = split_dataset(X, y, save_holdout=True)

    # Persist drift baseline from training split only
    save_drift_baseline(X_train, DRIFT_BASELINE_PATH)

    results, fitted_pipelines = _evaluate_candidate_suite(
        X_train,
        X_test,
        y_train,
        y_test,
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
    )

    best_model_name = max(
        results.keys(),
        key=lambda name: (results[name]["selection_score"], results[name]["f1_macro"]),
    )
    best_pipeline = fitted_pipelines[best_model_name]

    # Persist selected model
    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    # Persist comparison CSV
    comp_rows = []
    for name, m in results.items():
        comp_rows.append(
            {
                "modelo": name,
                "accuracy": m["accuracy"],
                "precision_macro": m["precision_macro"],
                "recall_macro": m["recall_macro"],
                "f1_macro": m["f1_macro"],
                "f1_weighted": m["f1_weighted"],
                "recall_bajo": m["recall_bajo"],
                "f1_bajo": m["f1_bajo"],
                "roc_auc_ovr": m.get("roc_auc_ovr"),
                "pr_auc_bajo": m.get("pr_auc_bajo"),
                "brier_bajo": m.get("brier_bajo"),
                "pedagogical_cost": m.get("pedagogical_cost"),
                "cv_accuracy_mean": m["cv_accuracy_mean"],
                "cv_f1_macro_mean": m["cv_f1_macro_mean"],
                "selection_score": m["selection_score"],
                "seleccionado": name == best_model_name,
            }
        )
    comp_df = pd.DataFrame(comp_rows).sort_values("selection_score", ascending=False)
    comp_df.to_csv(COMPARISON_CSV_PATH, index=False)

    # Generate evaluation figures & top features
    fig_paths, top_features = _generate_evaluation_figures(
        results,
        best_model_name,
        best_pipeline,
        fitted_pipelines,
        X_test,
        y_test,
        FIGURES_DIR,
    )

    # Fairness audit, false-negative analysis, and Go/No-Go gate
    fairness_report = evaluate_fairness_and_errors(
        best_model_name,
        best_pipeline,
        X_test,
        y_test,
        results[best_model_name],
        FAIRNESS_JSON_PATH,
    )

    # Append experiment run to registry
    _append_model_registry(
        primary_dataset_path,
        best_model_name,
        results[best_model_name],
        fairness_report["go_no_go"],
        MODEL_REGISTRY_PATH,
    )

    # Export unseen test predictions demonstration
    unseen_samples = _export_unseen_demo(best_pipeline, X_test, y_test, UNSEEN_DEMO_CSV_PATH)

    # 2. Early-warning ablation (without G1, G2) on primary dataset
    X_ew, y_ew = prepare_features_and_target(
        raw_df, excluded_features=EARLY_WARNING_EXCLUDED_FEATURES
    )
    X_ew_train, X_ew_test, y_ew_train, y_ew_test = split_dataset(
        X_ew, y_ew, save_holdout=False
    )
    ew_num_cols = [c for c in NUMERIC_FEATURES if c not in EARLY_WARNING_EXCLUDED_FEATURES]
    early_warning_results, _ = _evaluate_candidate_suite(
        X_ew_train,
        X_ew_test,
        y_ew_train,
        y_ew_test,
        ew_num_cols,
        CATEGORICAL_FEATURES,
    )

    # 3. Secondary dataset check (student-mat.csv)
    secondary_summary = None
    if Path(secondary_dataset_path).exists():
        mat_df = load_raw_dataset(secondary_dataset_path)
        X_mat, y_mat = prepare_features_and_target(mat_df)
        X_mat_train, X_mat_test, y_mat_train, y_mat_test = split_dataset(
            X_mat, y_mat, save_holdout=False
        )
        mat_results, _ = _evaluate_candidate_suite(
            X_mat_train,
            X_mat_test,
            y_mat_train,
            y_mat_test,
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
        )
        secondary_summary = {
            "dataset": str(secondary_dataset_path),
            "audit": audit_dataset(mat_df),
            "train_rows": len(X_mat_train),
            "test_rows": len(X_mat_test),
            "models": mat_results,
        }

    metadata = {
        "best_model_name": best_model_name,
        "best_params": results[best_model_name].get("best_params", {}),
        "best_model_metrics": results[best_model_name],
        "selection_criterion": "0.45 * f1_macro + 0.35 * recall_bajo + 0.20 * accuracy",
        "go_no_go": fairness_report["go_no_go"],
        "primary_dataset": str(primary_dataset_path),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_columns": list(X.columns),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "engineered_features": [
            "total_alcohol",
            "parent_edu_avg",
            "absences_log",
            "grade_avg",
            "grade_trend",
        ],
        "class_labels": list(best_pipeline.classes_),
        "target_col": TARGET_COL,
        "excluded_for_anti_leakage": ["G3"],
        "top_permutation_features": top_features,
    }
    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    evaluation_summary = {
        "primary_dataset": str(primary_dataset_path),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "best_model_name": best_model_name,
        "models": results,
        "top_permutation_features": top_features,
        "fairness_and_errors": fairness_report,
        "go_no_go": fairness_report["go_no_go"],
        "early_warning_without_g1_g2": early_warning_results,
        "secondary_dataset_mat": secondary_summary,
        "unseen_sample_predictions": unseen_samples,
        "figures": fig_paths,
    }
    with open(EVALUATION_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(evaluation_summary, fh, indent=2, ensure_ascii=False)

    return evaluation_summary


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Best model selected: {summary['best_model_name']} | Go/No-Go: {summary['go_no_go']['status']}")
    for model_name, metrics in summary["models"].items():
        print(
            f"  - {model_name}: Acc={metrics['accuracy']:.4f}, "
            f"F1_macro={metrics['f1_macro']:.4f}, Recall_Bajo={metrics['recall_bajo']:.4f}, "
            f"PR_AUC_Bajo={metrics.get('pr_auc_bajo', 0):.4f}"
        )
