import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Loader2,
  Play,
  UploadCloud,
} from "lucide-react";
import { CLASS_ORDER, LEVEL_STYLES, formatFeature } from "../constants";
import {
  isLiveApiConfigured,
  predictBatchCsvLive,
  predictBatchHoldoutLive,
} from "../services/api";
import type { BatchPredictionResponse, PerformanceLevel } from "../types";

export function BatchDriftView() {
  const [sep, setSep] = useState<"," | ";">(",");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [filterLevels, setFilterLevels] = useState<PerformanceLevel[]>(CLASS_ORDER);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(
    null
  );

  const liveAvailable = isLiveApiConfigured();

  const toggleLevel = (lvl: PerformanceLevel) => {
    setFilterLevels((prev) =>
      prev.includes(lvl) ? prev.filter((item) => item !== lvl) : [...prev, lvl]
    );
  };

  const runHoldout = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await predictBatchHoldoutLive();
      setBatchResult(res);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Error evaluando cohorte holdout."
      );
    } finally {
      setLoading(false);
    }
  };

  const runCsv = async (file: File) => {
    setLoading(true);
    setError(null);
    try {
      const res = await predictBatchCsvLive(file, sep);
      setBatchResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error procesando archivo CSV.");
    } finally {
      setLoading(false);
    }
  };

  const filteredRecords = batchResult
    ? batchResult.records.filter((row) =>
        filterLevels.includes(row.predicho_nivel)
      )
    : [];

  const exportCsv = () => {
    if (!filteredRecords.length) return;
    const headers = Object.keys(filteredRecords[0]);
    const escapeCell = (val: unknown) => {
      const text = val === null || val === undefined ? "" : String(val);
      return `"${text.replace(/"/g, '""')}"`;
    };
    const lines = [
      headers.join(","),
      ...filteredRecords.map((row) =>
        headers.map((h) => escapeCell(row[h])).join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "reporte_predicciones_rendimiento.csv";
    link.click();
    URL.revokeObjectURL(url);
  };

  const driftBanner = batchResult
    ? batchResult.drift.status === "DRIFT_DETECTED"
      ? {
          style: "border-red-200 bg-red-50 text-red-900",
          icon: AlertTriangle,
          title: "Alerta de Data Drift (DRIFT_DETECTED)",
        }
      : batchResult.drift.status === "WARNING"
      ? {
          style: "border-amber-200 bg-amber-50 text-amber-900",
          icon: AlertTriangle,
          title: "Advertencia de Data Drift (WARNING)",
        }
      : {
          style: "border-emerald-200 bg-emerald-50 text-emerald-900",
          icon: CheckCircle2,
          title: "Monitoreo de Data Drift (OK)",
        }
    : null;

  return (
    <div className="space-y-6">
      {!liveAvailable && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900">
          Conectá <code>VITE_API_URL</code> a tu servidor <code>api.py</code>{" "}
          para puntuar CSVs o la cohorte reservada (130 registros no vistos) en
          vivo.
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-[#E2E8F0] bg-white p-6 lg:col-span-5">
          <h2 className="text-base font-bold text-[#0F172A]">
            Evaluar Cohorte Holdout (130 No Vistos)
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-slate-600">
            Ejecuta <code>predict_batch()</code> y <code>detect_batch_drift()</code>{" "}
            sobre los registros de prueba excluidos del entrenamiento.
          </p>
          <button
            type="button"
            onClick={runHoldout}
            disabled={loading}
            className="mt-4 inline-flex items-center gap-2 rounded-xl bg-[#1E3A5F] px-4 py-2.5 text-sm font-semibold text-white hover:bg-[#162C49] disabled:opacity-60"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            Evaluar Holdout Real
          </button>
        </div>

        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const file = e.dataTransfer.files?.[0];
            if (file) {
              setSelectedFile(file);
              void runCsv(file);
            }
          }}
          className="rounded-xl border-2 border-dashed border-slate-300 bg-white p-6 lg:col-span-7"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <UploadCloud className="h-8 w-8 text-[#1E3A5F]" />
              <div>
                <h2 className="text-base font-bold text-[#0F172A]">
                  Subir Archivo CSV de Estudiantes
                </h2>
                <p className="text-xs text-slate-500">
                  Arrastrá un CSV o seleccionalo desde tu equipo (32 columnas sin{" "}
                  <code>G3</code>).
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 text-xs">
              <span className="font-medium text-slate-600">Separador:</span>
              <select
                value={sep}
                onChange={(e) => setSep(e.target.value as "," | ";")}
                className="rounded-lg border border-slate-200 px-2 py-1 text-xs"
              >
                <option value=",">Coma (,)</option>
                <option value=";">Punto y coma (;)</option>
              </select>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-3">
            <input
              type="file"
              accept=".csv"
              onChange={(e) => {
                const file = e.target.files?.[0] ?? null;
                setSelectedFile(file);
              }}
              className="text-xs text-slate-600 file:mr-3 file:rounded-lg file:border-0 file:bg-slate-100 file:px-3 file:py-2 file:text-xs file:font-semibold file:text-slate-700 hover:file:bg-slate-200"
            />
            {selectedFile && (
              <button
                type="button"
                disabled={loading}
                onClick={() => void runCsv(selectedFile)}
                className="rounded-lg bg-[#1E3A5F] px-3 py-2 text-xs font-semibold text-white hover:bg-[#162C49]"
              >
                Puntuar CSV
              </button>
            )}
          </div>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          {error}
        </div>
      )}

      {batchResult && (
        <>
          {driftBanner && (
            <div className={`rounded-xl border p-4 ${driftBanner.style}`}>
              <div className="flex items-start gap-3">
                <driftBanner.icon className="mt-0.5 h-5 w-5 shrink-0" />
                <div className="text-sm">
                  <p className="font-bold">{driftBanner.title}</p>
                  <p className="mt-0.5 text-xs">{batchResult.drift.recommendation}</p>
                  {batchResult.drift.drifted_features.length > 0 && (
                    <p className="font-mono-num mt-1.5 text-xs font-semibold">
                      Variables con desplazamiento:{" "}
                      {batchResult.drift.drifted_features
                        .map((f) => formatFeature(f))
                        .join(", ")}
                    </p>
                  )}
                </div>
              </div>
            </div>
          )}

          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <div className="rounded-xl border border-[#E2E8F0] bg-white p-4">
              <p className="text-xs text-slate-500">Total Evaluados</p>
              <p className="font-mono-num mt-1 text-2xl font-bold">
                {batchResult.total}
              </p>
              {batchResult.accuracy_if_labeled !== null && (
                <p className="mt-1 text-xs text-slate-500">
                  Exactitud real:{" "}
                  <span className="font-mono-num font-bold">
                    {(batchResult.accuracy_if_labeled * 100).toFixed(2)}%
                  </span>
                </p>
              )}
            </div>

            {CLASS_ORDER.map((lvl) => (
              <div
                key={lvl}
                className={`rounded-xl border p-4 ${LEVEL_STYLES[lvl].bg} ${LEVEL_STYLES[lvl].border}`}
              >
                <p className={`text-xs font-semibold ${LEVEL_STYLES[lvl].text}`}>
                  Predicción {lvl}
                </p>
                <p
                  className={`font-mono-num mt-1 text-2xl font-bold ${LEVEL_STYLES[lvl].text}`}
                >
                  {batchResult.counts[lvl] ?? 0}
                </p>
              </div>
            ))}
          </div>

          <div className="rounded-xl border border-[#E2E8F0] bg-white p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-slate-600">
                  Filtrar por nivel:
                </span>
                {CLASS_ORDER.map((lvl) => {
                  const active = filterLevels.includes(lvl);
                  return (
                    <button
                      key={lvl}
                      type="button"
                      onClick={() => toggleLevel(lvl)}
                      className={`rounded-full border px-3 py-1 text-xs font-semibold transition-colors ${
                        active
                          ? "border-[#1E3A5F] bg-[#1E3A5F] text-white"
                          : "border-slate-200 bg-slate-50 text-slate-600"
                      }`}
                    >
                      {lvl}
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={exportCsv}
                className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
              >
                <Download className="h-4 w-4" />
                Exportar CSV ({filteredRecords.length})
              </button>
            </div>

            <div className="max-h-96 overflow-auto rounded-lg border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="sticky top-0 bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-3 py-2.5 font-semibold">G1 (1.º per.)</th>
                    <th className="px-3 py-2.5 font-semibold">G2 (2.º per.)</th>
                    <th className="px-3 py-2.5 font-semibold">absences (Ausencias)</th>
                    <th className="px-3 py-2.5 font-semibold">failures (Reprobaciones)</th>
                    <th className="px-3 py-2.5 font-semibold">Predicho</th>
                    <th className="px-3 py-2.5 font-semibold">P(Bajo)</th>
                    <th className="px-3 py-2.5 font-semibold">P(Medio)</th>
                    <th className="px-3 py-2.5 font-semibold">P(Alto)</th>
                    <th className="px-3 py-2.5 font-semibold">Confianza</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {filteredRecords.slice(0, 100).map((row, idx) => (
                    <tr key={idx} className="hover:bg-slate-50">
                      <td className="font-mono-num px-3 py-2">{row.G1}</td>
                      <td className="font-mono-num px-3 py-2">{row.G2}</td>
                      <td className="font-mono-num px-3 py-2">{row.absences}</td>
                      <td className="font-mono-num px-3 py-2">{row.failures}</td>
                      <td className="px-3 py-2">
                        <span
                          className={`inline-block rounded-full px-2 py-0.5 font-semibold ${
                            LEVEL_STYLES[row.predicho_nivel].bg
                          } ${LEVEL_STYLES[row.predicho_nivel].text}`}
                        >
                          {row.predicho_nivel}
                        </span>
                      </td>
                      <td className="font-mono-num px-3 py-2">
                        {row.prob_Bajo.toFixed(3)}
                      </td>
                      <td className="font-mono-num px-3 py-2">
                        {row.prob_Medio.toFixed(3)}
                      </td>
                      <td className="font-mono-num px-3 py-2">
                        {row.prob_Alto.toFixed(3)}
                      </td>
                      <td className="font-mono-num px-3 py-2 font-semibold">
                        {(row.confianza * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
