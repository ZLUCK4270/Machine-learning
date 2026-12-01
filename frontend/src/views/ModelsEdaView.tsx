import { useMemo, useState } from "react";
import { ArrowUpDown } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CLASS_ORDER, formatFeature } from "../constants";
import type { DashboardData, ModelEvaluation } from "../types";

interface ModelsEdaViewProps {
  data: DashboardData;
}

type SortKey =
  | "accuracy"
  | "f1_macro"
  | "recall_bajo"
  | "roc_auc_ovr"
  | "pr_auc_bajo"
  | "brier_bajo"
  | "pedagogical_cost"
  | "selection_score";

export function ModelsEdaView({ data }: ModelsEdaViewProps) {
  const { evaluation, eda } = data;
  const modelEntries = Object.entries(evaluation.models);

  const [sortKey, setSortKey] = useState<SortKey>("selection_score");
  const [sortAsc, setSortAsc] = useState(false);
  const [selectedModel, setSelectedModel] = useState<string>(
    evaluation.best_model_name
  );

  const sortedModels = useMemo(() => {
    return [...modelEntries].sort(([, a], [, b]) => {
      const valA = Number(a[sortKey] ?? 0);
      const valB = Number(b[sortKey] ?? 0);
      return sortAsc ? valA - valB : valB - valA;
    });
  }, [modelEntries, sortKey, sortAsc]);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc((prev) => !prev);
    } else {
      setSortKey(key);
      setSortAsc(key === "brier_bajo" || key === "pedagogical_cost");
    }
  };

  const chartData = modelEntries.map(([name, m]) => ({
    modelo: name.replace("K-Nearest Neighbors (KNN)", "KNN"),
    Accuracy: Number((m.accuracy * 100).toFixed(1)),
    "F1-macro": Number((m.f1_macro * 100).toFixed(1)),
    "Recall Bajo": Number((m.recall_bajo * 100).toFixed(1)),
    "PR-AUC Bajo": Number(((m.pr_auc_bajo ?? 0) * 100).toFixed(1)),
  }));

  const activeMatrix: ModelEvaluation | undefined =
    evaluation.models[selectedModel] ??
    evaluation.models[evaluation.best_model_name];
  const maxMatrixCell = activeMatrix
    ? Math.max(...activeMatrix.confusion_matrix.flat(), 1)
    : 1;

  const permTop = (evaluation.top_permutation_features ?? []).slice(0, 8).map((item) => ({
    ...item,
    featureLabel: formatFeature(item.feature),
  }));
  const outliers = eda.outlier_analysis;
  const chi2Rows = eda.categorical_chi2_tests ?? [];

  return (
    <div className="space-y-6">
      {/* Sortable 5-model table */}
      <div className="rounded-xl border border-[#E2E8F0] bg-white p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-[#0F172A]">
              Comparativa Experimental de 5 Modelos (GridSearchCV 5-fold)
            </h2>
            <p className="text-xs text-slate-500">
              Evaluados en el conjunto de prueba reservado (n={evaluation.test_rows}
              ). Hacé clic en una columna para ordenar.
            </p>
          </div>
        </div>

        <div className="overflow-x-auto rounded-lg border border-slate-200">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="px-3 py-2.5 font-semibold">Modelo</th>
                {(
                  [
                    ["accuracy", "Accuracy"],
                    ["f1_macro", "F1-macro"],
                    ["recall_bajo", "Recall Bajo"],
                    ["roc_auc_ovr", "ROC-AUC"],
                    ["pr_auc_bajo", "PR-AUC Bajo"],
                    ["brier_bajo", "Brier"],
                    ["pedagogical_cost", "Costo"],
                    ["selection_score", "Puntaje"],
                  ] as Array<[SortKey, string]>
                ).map(([key, label]) => (
                  <th key={key} className="px-3 py-2.5 font-semibold">
                    <button
                      type="button"
                      onClick={() => handleSort(key)}
                      className="inline-flex items-center gap-1 hover:text-[#1E3A5F]"
                    >
                      {label}
                      <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {sortedModels.map(([name, m]) => {
                const isWinner = name === evaluation.best_model_name;
                return (
                  <tr
                    key={name}
                    className={isWinner ? "bg-blue-50/50" : "hover:bg-slate-50"}
                  >
                    <td className="px-3 py-2.5 font-semibold text-[#0F172A]">
                      {name}
                      {isWinner && (
                        <span className="ml-2 rounded-full bg-[#1E3A5F] px-2 py-0.5 text-[10px] font-bold text-white">
                          Seleccionado
                        </span>
                      )}
                    </td>
                    <td className="font-mono-num px-3 py-2.5">
                      {m.accuracy.toFixed(4)}
                    </td>
                    <td className="font-mono-num px-3 py-2.5">
                      {m.f1_macro.toFixed(4)}
                    </td>
                    <td className="font-mono-num px-3 py-2.5 font-bold text-[#DC2626]">
                      {m.recall_bajo.toFixed(4)}
                    </td>
                    <td className="font-mono-num px-3 py-2.5">
                      {m.roc_auc_ovr?.toFixed(4) ?? "—"}
                    </td>
                    <td className="font-mono-num px-3 py-2.5">
                      {m.pr_auc_bajo?.toFixed(4) ?? "—"}
                    </td>
                    <td className="font-mono-num px-3 py-2.5">
                      {m.brier_bajo?.toFixed(4) ?? "—"}
                    </td>
                    <td className="font-mono-num px-3 py-2.5">
                      {m.pedagogical_cost.toFixed(1)}
                    </td>
                    <td className="font-mono-num px-3 py-2.5 font-bold text-[#1E3A5F]">
                      {m.selection_score.toFixed(4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Grouped Bar Chart + Interactive Confusion Matrix */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-[#E2E8F0] bg-white p-6 lg:col-span-7">
          <h3 className="mb-3 text-base font-bold text-[#0F172A]">
            Comparación Visual (%)
          </h3>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="modelo" tick={{ fill: "#334155", fontSize: 11 }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="Accuracy" fill="#1E3A5F" radius={[4, 4, 0, 0]} />
                <Bar dataKey="F1-macro" fill="#059669" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Recall Bajo" fill="#DC2626" radius={[4, 4, 0, 0]} />
                <Bar dataKey="PR-AUC Bajo" fill="#D97706" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-[#E2E8F0] bg-white p-6 lg:col-span-5">
          <div className="mb-4 flex items-center justify-between gap-2">
            <h3 className="text-base font-bold text-[#0F172A]">
              Matriz de Confusión
            </h3>
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium"
            >
              {modelEntries.map(([name]) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </div>

          {activeMatrix && (
            <div className="space-y-3">
              <div className="grid grid-cols-4 gap-2 text-center text-xs">
                <div />
                {CLASS_ORDER.map((predLbl) => (
                  <div key={predLbl} className="font-semibold text-slate-500">
                    Pred: {predLbl}
                  </div>
                ))}

                {CLASS_ORDER.map((trueLbl, rIdx) => (
                  <div key={trueLbl} className="contents">
                    <div className="flex items-center justify-end pr-2 font-semibold text-slate-600">
                      Real: {trueLbl}
                    </div>
                    {CLASS_ORDER.map((predLbl, cIdx) => {
                      const val = activeMatrix.confusion_matrix[rIdx][cIdx];
                      const alpha = Math.max(0.12, val / maxMatrixCell);
                      const isDiag = rIdx === cIdx;
                      return (
                        <div
                          key={`${trueLbl}-${predLbl}`}
                          className="font-mono-num flex h-16 items-center justify-center rounded-lg border border-slate-200 text-base font-bold"
                          style={{
                            backgroundColor: isDiag
                              ? `rgba(30, 58, 95, ${alpha})`
                              : val > 0
                              ? `rgba(217, 119, 6, ${Math.min(0.45, alpha)})`
                              : "#F8FAFC",
                            color: isDiag && alpha > 0.5 ? "#FFFFFF" : "#0F172A",
                          }}
                        >
                          {val}
                        </div>
                      );
                    })}
                  </div>
                ))}
              </div>
              <p className="font-mono-num text-xs text-slate-500">
                CV 5-fold F1-macro: {activeMatrix.cv_f1_macro_mean.toFixed(4)} ±{" "}
                {activeMatrix.cv_f1_macro_std.toFixed(4)}
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Permutation Importance & EDA Outliers / Chi2 */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-[#E2E8F0] bg-white p-6 lg:col-span-5">
          <h3 className="mb-3 text-base font-bold text-[#0F172A]">
            Importancia por Permutación (Test)
          </h3>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={permTop} layout="vertical" margin={{ left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis
                  dataKey="featureLabel"
                  type="category"
                  width={150}
                  tick={{ fontSize: 10 }}
                />
                <Tooltip />
                <Bar dataKey="importance_mean" fill="#059669" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="space-y-6 lg:col-span-7">
          {outliers && (
            <div className="rounded-xl border border-[#E2E8F0] bg-white p-6">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-base font-bold text-[#0F172A]">
                  Diagnóstico de Valores Atípicos (IQR)
                </h3>
                <span className="font-mono-num rounded-md bg-red-50 px-2.5 py-1 text-xs font-semibold text-red-700">
                  Casos G3 = 0: {outliers.g3_zero_count} ({outliers.g3_zero_pct}%)
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-3 py-2">Variable</th>
                      <th className="px-3 py-2">Q1–Q3</th>
                      <th className="px-3 py-2">Límites IQR</th>
                      <th className="px-3 py-2">Outliers</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {Object.entries(outliers.iqr_by_column).map(([col, stats]) => (
                      <tr key={col}>
                        <td className="font-mono-num px-3 py-2 font-semibold">
                          {formatFeature(col)}
                        </td>
                        <td className="font-mono-num px-3 py-2">
                          {stats.q1} – {stats.q3}
                        </td>
                        <td className="font-mono-num px-3 py-2">
                          [{stats.lower_bound}, {stats.upper_bound}]
                        </td>
                        <td className="font-mono-num px-3 py-2">
                          {stats.outlier_count} ({stats.outlier_pct}%)
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {chi2Rows.length > 0 && (
            <div className="rounded-xl border border-[#E2E8F0] bg-white p-6">
              <h3 className="mb-3 text-base font-bold text-[#0F172A]">
                Asociación Categórica (Chi² y V de Cramér)
              </h3>
              <div className="max-h-56 overflow-y-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-3 py-2">Variable</th>
                      <th className="px-3 py-2">Chi²</th>
                      <th className="px-3 py-2">p-valor</th>
                      <th className="px-3 py-2">V de Cramér</th>
                      <th className="px-3 py-2">Signif. (&lt;0.05)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {chi2Rows.map((row) => (
                      <tr key={row.variable}>
                        <td className="font-mono-num px-3 py-2 font-semibold">
                          {formatFeature(row.variable)}
                        </td>
                        <td className="font-mono-num px-3 py-2">{row.chi2}</td>
                        <td className="font-mono-num px-3 py-2">{row.p_value}</td>
                        <td className="font-mono-num px-3 py-2 font-semibold">
                          {row.cramers_v}
                        </td>
                        <td className="px-3 py-2">
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                              row.significant_005
                                ? "bg-emerald-50 text-emerald-700"
                                : "bg-slate-100 text-slate-500"
                            }`}
                          >
                            {row.significant_005 ? "Sí" : "No"}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
