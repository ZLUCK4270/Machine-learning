import { AlertTriangle, CheckCircle2, History, RefreshCw } from "lucide-react";
import { formatFeature, formatGroupValue } from "../constants";
import type { DashboardData } from "../types";

interface FairnessAuditViewProps {
  data: DashboardData;
}

export function FairnessAuditView({ data }: FairnessAuditViewProps) {
  const { fairness, registry } = data;

  return (
    <div className="space-y-6">
      {/* Subgroup Fairness Cards */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {Object.entries(fairness.subgroups).map(([attr, info]) => (
          <div
            key={attr}
            className={`rounded-xl border bg-white p-5 ${
              info.fairness_alert ? "border-red-300" : "border-[#E2E8F0]"
            }`}
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <h2 className="text-sm font-bold text-[#0F172A]">
                  {formatFeature(attr)}
                </h2>
                <p className="font-mono-num mt-0.5 text-xs text-slate-500">
                  Brecha máx. Recall(Bajo): {info.max_recall_bajo_gap.toFixed(4)}
                </p>
              </div>
              {info.fairness_alert ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-red-50 px-2.5 py-1 text-[11px] font-bold text-[#DC2626]">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  Alerta (&gt; 0.25)
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-1 text-[11px] font-bold text-[#059669]">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  En umbral
                </span>
              )}
            </div>

            <div className="mt-4 overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-2.5 py-2">Grupo</th>
                    <th className="px-2.5 py-2">N (Bajo)</th>
                    <th className="px-2.5 py-2">Acc</th>
                    <th className="px-2.5 py-2">Recall Bajo</th>
                    <th className="px-2.5 py-2">F1</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {Object.entries(info.groups).map(([grp, vals]) => (
                    <tr key={grp}>
                      <td className="font-mono-num px-2.5 py-2 font-bold">
                        {formatGroupValue(grp)}
                      </td>
                      <td className="font-mono-num px-2.5 py-2">
                        {vals.count} ({vals.support_bajo})
                      </td>
                      <td className="font-mono-num px-2.5 py-2">
                        {vals.accuracy.toFixed(3)}
                      </td>
                      <td
                        className={`font-mono-num px-2.5 py-2 font-bold ${
                          vals.recall_bajo !== null && vals.recall_bajo < 0.65
                            ? "text-[#DC2626]"
                            : "text-[#0F172A]"
                        }`}
                      >
                        {vals.recall_bajo !== null
                          ? vals.recall_bajo.toFixed(4)
                          : "—"}
                      </td>
                      <td className="font-mono-num px-2.5 py-2">
                        {vals.f1_macro.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ))}
      </div>

      {/* Qualitative Error Analysis: False Negatives */}
      <div className="rounded-xl border border-[#E2E8F0] bg-white p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-base font-bold text-[#0F172A]">
              Análisis Cualitativo de Falsos Negativos en Clase Bajo (
              {fairness.false_negatives_bajo_count} casos)
            </h3>
            <p className="text-xs text-slate-500">
              Estudiantes reales en nivel <code>Bajo</code> que fueron
              clasificados como <code>Medio</code> (casos límite cercanos a G2=9–10).
            </p>
          </div>
        </div>

        <div className="overflow-x-auto rounded-lg border border-slate-200">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="px-3 py-2.5">ID Test</th>
                <th className="px-3 py-2.5">G1 (1.º)</th>
                <th className="px-3 py-2.5">G2 (2.º)</th>
                <th className="px-3 py-2.5">absences (Aus.)</th>
                <th className="px-3 py-2.5">failures (Repr.)</th>
                <th className="px-3 py-2.5">studytime (Est.)</th>
                <th className="px-3 py-2.5">sex (Sexo)</th>
                <th className="px-3 py-2.5">school (Esc.)</th>
                <th className="px-3 py-2.5">Predicción</th>
                <th className="px-3 py-2.5">P(Bajo)</th>
                <th className="px-3 py-2.5">P(Medio)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {fairness.false_negatives_bajo.map((fn) => (
                <tr key={fn.student_test_id} className="hover:bg-slate-50">
                  <td className="font-mono-num px-3 py-2 font-bold">
                    #{fn.student_test_id}
                  </td>
                  <td className="font-mono-num px-3 py-2">{fn.G1}</td>
                  <td className="font-mono-num px-3 py-2 font-semibold">
                    {fn.G2}
                  </td>
                  <td className="font-mono-num px-3 py-2">{fn.absences}</td>
                  <td className="font-mono-num px-3 py-2">{fn.failures}</td>
                  <td className="font-mono-num px-3 py-2">{fn.studytime}</td>
                  <td className="font-mono-num px-3 py-2 font-semibold">
                    {formatGroupValue(fn.sex)}
                  </td>
                  <td className="font-mono-num px-3 py-2">
                    {formatGroupValue(fn.school)}
                  </td>
                  <td className="px-3 py-2">
                    <span className="rounded-full bg-amber-50 px-2 py-0.5 font-semibold text-amber-700">
                      {fn.predicho_nivel}
                    </span>
                  </td>
                  <td className="font-mono-num px-3 py-2">
                    {fn.prob_Bajo.toFixed(4)}
                  </td>
                  <td className="font-mono-num px-3 py-2">
                    {fn.prob_Medio.toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Registry & Retraining Policy */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-[#E2E8F0] bg-white p-6 lg:col-span-8">
          <div className="mb-3 flex items-center gap-2">
            <History className="h-4 w-4 text-[#1E3A5F]" />
            <h3 className="text-base font-bold text-[#0F172A]">
              Registro de Experimentos (<code>models/registry.json</code>)
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-3 py-2">Run ID</th>
                  <th className="px-3 py-2">Modelo</th>
                  <th className="px-3 py-2">Accuracy</th>
                  <th className="px-3 py-2">F1-macro</th>
                  <th className="px-3 py-2">Recall Bajo</th>
                  <th className="px-3 py-2">Dictamen</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {registry.map((entry, idx) => (
                  <tr key={`${entry.run_id}-${idx}`}>
                    <td className="font-mono-num px-3 py-2">{entry.run_id}</td>
                    <td className="px-3 py-2 font-semibold">
                      {entry.best_model_name}
                    </td>
                    <td className="font-mono-num px-3 py-2">
                      {entry.accuracy.toFixed(4)}
                    </td>
                    <td className="font-mono-num px-3 py-2">
                      {entry.f1_macro.toFixed(4)}
                    </td>
                    <td className="font-mono-num px-3 py-2">
                      {entry.recall_bajo.toFixed(4)}
                    </td>
                    <td className="font-mono-num px-3 py-2 font-bold">
                      {entry.go_no_go_status}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl border border-[#E2E8F0] bg-white p-6 lg:col-span-4">
          <div className="flex items-center gap-2">
            <RefreshCw className="h-4 w-4 text-[#1E3A5F]" />
            <h3 className="text-base font-bold text-[#0F172A]">
              Política Operativa de Mantenimiento
            </h3>
          </div>
          <ul className="mt-3 space-y-2.5 text-xs leading-relaxed text-slate-600">
            <li>
              <strong>Reentrenamiento programado:</strong> al cierre de cada
              semestre cuando se consoliden nuevas calificaciones <code>G3</code>.
            </li>
            <li>
              <strong>Disparador por drift:</strong> si <code>detect_batch_drift()</code>{" "}
              emite <code>DRIFT_DETECTED</code> o desplaza variables clave (
              <code>G1</code>, <code>G2</code>, <code>absences</code>,{" "}
              <code>failures</code>).
            </li>
            <li>
              <strong>Mitigación de sesgo:</strong> revisar manualmente casos en
              borde (<code>G2</code> entre 9 y 10) en subgrupo masculino mientras
              se recolectan más registros.
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}
