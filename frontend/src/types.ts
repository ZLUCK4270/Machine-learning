export type PerformanceLevel = "Bajo" | "Medio" | "Alto";

export type ViewId =
  | "overview"
  | "individual"
  | "batch"
  | "models"
  | "fairness";

export interface StudentPayload {
  school: string;
  sex: string;
  age: number;
  address: string;
  famsize: string;
  Pstatus: string;
  Medu: number;
  Fedu: number;
  Mjob: string;
  Fjob: string;
  reason: string;
  guardian: string;
  traveltime: number;
  studytime: number;
  failures: number;
  schoolsup: string;
  famsup: string;
  paid: string;
  activities: string;
  nursery: string;
  higher: string;
  internet: string;
  romantic: string;
  famrel: number;
  freetime: number;
  goout: number;
  Dalc: number;
  Walc: number;
  health: number;
  absences: number;
  G1: number;
  G2: number;
}

export interface PredictionResponse {
  predicted_level: PerformanceLevel;
  probabilities: Record<PerformanceLevel, number>;
  confidence: number;
  recommendations: string[];
}

export interface DriftReport {
  status: "OK" | "WARNING" | "DRIFT_DETECTED" | "UNAVAILABLE";
  n_records: number;
  drifted_features: string[];
  numeric_shifts: Record<string, number>;
  categorical_tvd: Record<string, number>;
  recommendation: string;
}

export interface BatchScoredRecord extends Record<string, unknown> {
  G1: number;
  G2: number;
  absences: number;
  failures: number;
  studytime: number;
  nivel_rendimiento?: PerformanceLevel;
  predicho_nivel: PerformanceLevel;
  prob_Bajo: number;
  prob_Medio: number;
  prob_Alto: number;
  confianza: number;
}

export interface BatchPredictionResponse {
  total: number;
  counts: Record<PerformanceLevel, number>;
  accuracy_if_labeled: number | null;
  drift: DriftReport;
  records: BatchScoredRecord[];
}

export interface ClassMetrics {
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface ModelEvaluation {
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
  f1_weighted: number;
  recall_bajo: number;
  f1_bajo: number;
  selection_score: number;
  fn_bajo: number;
  fp_bajo: number;
  pedagogical_cost: number;
  roc_auc_ovr?: number;
  pr_auc_bajo?: number;
  brier_bajo?: number;
  best_params?: Record<string, unknown>;
  cv_accuracy_mean: number;
  cv_accuracy_std: number;
  cv_f1_macro_mean: number;
  cv_f1_macro_std: number;
  per_class: Record<PerformanceLevel, ClassMetrics>;
  confusion_matrix: number[][];
}

export interface GoNoGoResult {
  status: "GO" | "CONDITIONAL_GO" | "NO_GO";
  checks: Record<string, boolean>;
  rationale: string;
}

export interface SubgroupMetrics {
  count: number;
  support_bajo: number;
  accuracy: number;
  recall_bajo: number | null;
  f1_macro: number;
}

export interface FairnessReport {
  model_name: string;
  success_criteria: Record<string, number>;
  subgroups: Record<
    string,
    {
      groups: Record<string, SubgroupMetrics>;
      max_recall_bajo_gap: number;
      fairness_alert: boolean;
    }
  >;
  false_negatives_bajo_count: number;
  false_negatives_bajo: Array<{
    student_test_id: number;
    G1: number;
    G2: number;
    absences: number;
    failures: number;
    studytime: number;
    sex: string;
    school: string;
    predicho_nivel: PerformanceLevel;
    prob_Bajo: number;
    prob_Medio: number;
  }>;
  go_no_go: GoNoGoResult;
}

export interface RegistryEntry {
  run_id: string;
  timestamp_utc: string;
  dataset: string;
  dataset_sha256_prefix: string;
  best_model_name: string;
  best_params: Record<string, unknown>;
  accuracy: number;
  f1_macro: number;
  recall_bajo: number;
  roc_auc_ovr: number | null;
  pr_auc_bajo: number | null;
  brier_bajo: number | null;
  pedagogical_cost: number | null;
  go_no_go_status: string;
}

export interface DashboardData {
  metadata: {
    best_model_name: string;
    best_params: Record<string, unknown>;
    best_model_metrics: ModelEvaluation;
    selection_criterion: string;
    go_no_go: GoNoGoResult;
    train_rows: number;
    test_rows: number;
    engineered_features: string[];
    excluded_for_anti_leakage: string[];
    top_permutation_features: Array<{
      feature: string;
      importance_mean: number;
      importance_std: number;
    }>;
  };
  evaluation: {
    train_rows: number;
    test_rows: number;
    best_model_name: string;
    models: Record<string, ModelEvaluation>;
    top_permutation_features: Array<{
      feature: string;
      importance_mean: number;
      importance_std: number;
    }>;
    early_warning_without_g1_g2?: Record<string, ModelEvaluation>;
  };
  fairness: FairnessReport;
  eda: {
    audit: {
      rows: number;
      columns: number;
      total_nulls: number;
      duplicate_rows: number;
      target_counts: Record<PerformanceLevel, number>;
      target_percentages: Record<PerformanceLevel, number>;
      g3_stats: {
        min: number;
        max: number;
        mean: number;
        median: number;
        std: number;
      };
    };
    group_means_by_level: Record<PerformanceLevel, Record<string, number>>;
    numeric_correlations_with_g3: Record<string, number>;
    outlier_analysis?: {
      iqr_by_column: Record<
        string,
        {
          q1: number;
          q3: number;
          iqr: number;
          lower_bound: number;
          upper_bound: number;
          outlier_count: number;
          outlier_pct: number;
        }
      >;
      g3_zero_count: number;
      g3_zero_pct: number;
    };
    categorical_chi2_tests?: Array<{
      variable: string;
      chi2: number;
      p_value: number;
      dof: number;
      cramers_v: number;
      significant_005: boolean;
    }>;
  };
  registry: RegistryEntry[];
}
