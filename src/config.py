"""Central configuration, schema definitions, and domain constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STUDENT_DIR = PROJECT_ROOT / "student"
RAW_DATA_POR = STUDENT_DIR / "student-por.csv"
RAW_DATA_MAT = STUDENT_DIR / "student-mat.csv"

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
EVALUATION_JSON_PATH = REPORTS_DIR / "evaluation_summary.json"
EDA_JSON_PATH = REPORTS_DIR / "eda_summary.json"
UNSEEN_DEMO_CSV_PATH = REPORTS_DIR / "unseen_predictions_demo.csv"
TEST_HOLDOUT_CSV_PATH = PROCESSED_DIR / "test_holdout.csv"
FAIRNESS_JSON_PATH = REPORTS_DIR / "fairness_and_errors.json"
MODEL_REGISTRY_PATH = MODELS_DIR / "registry.json"
DRIFT_BASELINE_PATH = MODELS_DIR / "drift_baseline.json"
PREDICTION_LOG_PATH = REPORTS_DIR / "prediction_logs.jsonl"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

FINAL_GRADE_COL = "G3"
TARGET_COL = "nivel_rendimiento"
CLASS_LABELS = ["Bajo", "Medio", "Alto"]
SENSITIVE_ATTRIBUTES = ["sex", "school", "address"]

SUCCESS_CRITERIA = {
    "min_recall_bajo": 0.75,
    "min_f1_macro": 0.75,
    "min_accuracy": 0.75,
    "max_subgroup_recall_gap": 0.25,
    "cost_fn_bajo": 5.0,
    "cost_fp_bajo": 1.0,
}

# Grade thresholds on the 0-20 Portuguese grading scale
LOW_GRADE_UPPER_BOUND = 9    # G3 < 10 -> Bajo (failing / at-risk)
MID_GRADE_UPPER_BOUND = 13   # 10 <= G3 <= 13 -> Medio (regular)
# G3 >= 14 -> Alto (satisfactory / high)

NUMERIC_FEATURES = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
    "G1",
    "G2",
]

CATEGORICAL_FEATURES = [
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
EARLY_WARNING_EXCLUDED_FEATURES = ["G1", "G2"]

CATEGORICAL_OPTIONS = {
    "school": ["GP", "MS"],
    "sex": ["F", "M"],
    "address": ["U", "R"],
    "famsize": ["GT3", "LE3"],
    "Pstatus": ["T", "A"],
    "Mjob": ["at_home", "health", "other", "services", "teacher"],
    "Fjob": ["at_home", "health", "other", "services", "teacher"],
    "reason": ["course", "home", "other", "reputation"],
    "guardian": ["mother", "father", "other"],
    "schoolsup": ["no", "yes"],
    "famsup": ["no", "yes"],
    "paid": ["no", "yes"],
    "activities": ["no", "yes"],
    "nursery": ["no", "yes"],
    "higher": ["yes", "no"],
    "internet": ["yes", "no"],
    "romantic": ["no", "yes"],
}

NUMERIC_BOUNDS = {
    "age": (15, 22, 17),
    "Medu": (0, 4, 2),
    "Fedu": (0, 4, 2),
    "traveltime": (1, 4, 1),
    "studytime": (1, 4, 2),
    "failures": (0, 4, 0),
    "famrel": (1, 5, 4),
    "freetime": (1, 5, 3),
    "goout": (1, 5, 3),
    "Dalc": (1, 5, 1),
    "Walc": (1, 5, 2),
    "health": (1, 5, 4),
    "absences": (0, 93, 2),
    "G1": (0, 20, 11),
    "G2": (0, 20, 11),
}

DEFAULT_STUDENT_RECORD = {
    "school": "GP",
    "sex": "F",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 2,
    "Fedu": 2,
    "Mjob": "other",
    "Fjob": "other",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 1,
    "studytime": 2,
    "failures": 0,
    "schoolsup": "no",
    "famsup": "yes",
    "paid": "no",
    "activities": "no",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 3,
    "Dalc": 1,
    "Walc": 2,
    "health": 4,
    "absences": 2,
    "G1": 11,
    "G2": 11,
}
