import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CLASS_ORDER, LEVEL_STYLES, formatFeature } from "../constants";
import type { DashboardData } from "../types";

interface OverviewViewProps {
  data: DashboardData;
}

const CHECK_LABELS: Record<string, string> = {
  recall_bajo: "Recall clase Bajo >= 0.75",
  f1_macro: "F1-macro >= 0.75",
  accuracy: "Accuracy >= 0.75",
  fairness_gap: "Brecha subgrupos <= 0.25",
};

export function OverviewView({ data }: OverviewViewProps) {
  const { metadata, eda, fairness } = data;
  const metrics = metadata.best_model_metrics;
  const goNoGo = fairness.go_no_go ?? metadata.go_no_go;

  const distributionData = CLASS_ORDER.map((label) => ({
    nivel: label,
    cantidad: eda.audit.target_counts[label] ?? 0,
    porcentaje: eda.audit.target_percentages[label] ?? 0,
    color: LEVEL_STYLES[label].color,
  }));

  const verdictBadge =
    goNoGo.status === "GO"
      ? {
          bg: "bg-emerald-50 border-emerald-200 text-emerald-800",
          icon: CheckCircle2,
          label: "GO — Aprobado",
        }
      : goNoGo.status === "CONDITIONAL_GO"
      ? {
          bg: "bg-amber-50 border-amber-200 text-amber-800",
          icon: AlertTriangle,
          label: "CONDITIONAL_GO",
        }
      : {
          bg: "bg-red-50 border-red-200 text-red-800",
          icon: XCircle,
          label: "NO_GO",
        };

  const VerdictIcon = verdictBadge.icon;

  return (
    <div className="space-y-6">
      <div className="flex items-start gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <ShieldCheck className="mt-0.5 h-5 w-5 shrink-0 text-[#1E3A5F]" />
        <div className="text-sm text-slate-700">
          <span className="font-semibold text-[#0F172A]">
            Uso ético y confidencialidad:
          </span>{" "}
          Herramienta de apoyo pedagógico temprano bajo metodología{" "}
          <strong>CRISP-DM</strong>. Sus predicciones orientan tutorías y
          acompañamiento docente; nunca constituyen sanciones ni exclusiones
          automáticas. La nota final <code>G3</code> se excluye estrictamente de
          las entradas para evitar <em>data leakage</em>.
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-[#E2E8F0] bg-white p-5">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Accuracy (Test Holdout)
          </p>
          <p className="font-mono-num mt-2 text-3xl font-bold text-[#0F172A]">
            {(metrics.accuracy * 100).toFixed(1)}%
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Evaluado en {metadata.test_rows} registros no vistos
          </p>
        </div>

        <div className="rounded-xl border border-[#E2E8F0] bg-white p-5">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            F1-Score Macro
          </p>
          <p className="font-mono-num mt-2 text-3xl font-bold text-[#1E3A5F]">
            {metrics.f1_macro.toFixed(4)}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            ROC-AUC OvR:{" "}
            <span className="font-mono-num font-semibold">
              {metrics.roc_auc_ovr?.toFixed(4) ?? "N/A"}
            </span>
          </p>
        </div>

        <div className="rounded-xl border border-red-200 bg-red-50/40 p-5">
          <p className="text-xs font-semibold uppercase tracking-wider text-red-700">
            Recall Clase Bajo (Riesgo)
          </p>
          <p className="font-mono-num mt-2 text-3xl font-bold text-[#DC2626]">
            {(metrics.recall_bajo * 100).toFixed(1)}%
          </p>
          <p className="mt-1 text-xs text-red-700/80">
            Detecta {metrics.per_class.Bajo.support - metrics.fn_bajo} de{" "}
            {metrics.per_class.Bajo.support} casos en riesgo
          </p>
        </div>

        <div className="rounded-xl border border-[#E2E8F0] bg-white p-5">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Costo Pedagógico Total
          </p>
          <p className="font-mono-num mt-2 text-3xl font-bold text-[#0F172A]">
            {metrics.pedagogical_cost.toFixed(1)}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            FN(Bajo)×5 ({metrics.fn_bajo}) + FP(Bajo)×1 ({metrics.fp_bajo})
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-[#E2E8F0] bg-white p-6 lg:col-span-5">
          <div className="flex items-center justify-between gap-3">
            <h2 className="text-base font-bold text-[#0F172A]">
              Dictamen CRISP-DM (Go / No-Go)
            </h2>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-bold ${verdictBadge.bg}`}
            >
              <VerdictIcon className="h-3.5 w-3.5" />
              {verdictBadge.label}
            </span>
          </div>

          <p className="mt-3 text-sm leading-relaxed text-slate-600">
            {goNoGo.rationale}
          </p>

          <div className="mt-4 space-y-2">
            {Object.entries(goNoGo.checks).map(([key, passed]) => (
              <div
                key={key}
                className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50 px-3 py-2 text-sm"
              >
                <span className="text-slate-700">
                  {CHECK_LABELS[key] ?? key}
                </span>
                <span
                  className={`font-mono-num text-xs font-bold ${
                    passed ? "text-[#059669]" : "text-[#DC2626]"
                  }`}
                >
                  {passed ? "APROBADO" : "OBSERVACIÓN"}
                </span>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-[#E2E8F0] bg-white p-6 lg:col-span-7">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-[#0F172A]">
                Distribución Histórica del Nivel Académico
              </h2>
              <p className="text-xs text-slate-500">
                Dataset principal (`student-por.csv`, {eda.audit.rows}{" "}
                registros, {eda.audit.total_nulls} nulos)
              </p>
            </div>
            <span className="font-mono-num rounded-md bg-slate-100 px-2.5 py-1 text-xs text-slate-700">
              Media G3: {eda.audit.g3_stats.mean} / 20
            </span>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={distributionData}
                margin={{ top: 10, right: 16, left: 0, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="nivel" tick={{ fill: "#334155", fontSize: 12 }} />
                <YAxis tick={{ fill: "#334155", fontSize: 12 }} />
                <Tooltip
                  formatter={(value: number) => [`${value} estudiantes`, "Cantidad"]}
                />
                <Bar dataKey="cantidad" radius={[6, 6, 0, 0]}>
                  {distributionData.map((entry) => (
                    <Cell key={entry.nivel} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-[#E2E8F0] bg-white p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-[#1E3A5F]/10 text-[#1E3A5F]">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-[#0F172A]">
                Modelo Activo Seleccionado: {metadata.best_model_name}
              </h3>
              <p className="text-xs text-slate-500">
                Criterio: <code>{metadata.selection_criterion}</code>
              </p>
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            {Object.entries(metadata.best_params ?? {}).map(([k, v]) => (
              <span
                key={k}
                className="font-mono-num rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs text-slate-700"
              >
                {k}={String(v)}
              </span>
            ))}
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-4 text-xs text-slate-600">
          <span className="font-semibold text-slate-800">
            Variables derivadas (AcademicFeatureEngineer):
          </span>
          {(metadata.engineered_features ?? []).map((feat) => (
            <span
              key={feat}
              className="font-mono-num rounded bg-blue-50 px-2 py-0.5 text-[#1E3A5F]"
            >
              {formatFeature(feat)}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
