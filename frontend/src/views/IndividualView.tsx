import { useState } from "react";
import { AlertCircle, CheckCircle2, Loader2, Sparkles } from "lucide-react";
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
import {
  CATEGORICAL_OPTIONS,
  CLASS_ORDER,
  DEFAULT_STUDENT_PAYLOAD,
  LEVEL_STYLES,
  STUDENT_PRESETS,
} from "../constants";
import { isLiveApiConfigured, predictStudentLive } from "../services/api";
import type { PredictionResponse, StudentPayload } from "../types";

export function IndividualView() {
  const [form, setForm] = useState<StudentPayload>(DEFAULT_STUDENT_PAYLOAD);
  const [activePreset, setActivePreset] = useState<string>("standard");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  const liveAvailable = isLiveApiConfigured();

  const updateField = <K extends keyof StudentPayload>(
    key: K,
    value: StudentPayload[K]
  ) => {
    setForm((prev) => ({ ...prev, [key]: value }));
  };

  const applyPreset = (id: string, payload: StudentPayload) => {
    setActivePreset(id);
    setForm(payload);
    setError(null);
  };

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const prediction = await predictStudentLive(form);
      setResult(prediction);
    } catch (err) {
      setResult(null);
      setError(
        err instanceof Error
          ? err.message
          : "No se pudo obtener la predicción desde la API."
      );
    } finally {
      setLoading(false);
    }
  };

  const probChartData = result
    ? CLASS_ORDER.map((level) => ({
        nivel: level,
        probabilidad: Number(((result.probabilities[level] ?? 0) * 100).toFixed(2)),
        color: LEVEL_STYLES[level].color,
      }))
    : [];

  return (
    <div className="space-y-6">
      {!liveAvailable && (
        <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
          <div>
            <p className="font-semibold">
              API de inferencia en vivo no conectada (<code>VITE_API_URL</code>{" "}
              sin configurar)
            </p>
            <p className="mt-1 text-xs leading-relaxed text-amber-800">
              Para ejecutar predicciones reales de{" "}
              <code>pipeline.predict()</code> sin simulaciones{" "}
              <code>if/else</code>, levantá <code>api.py</code> (por ejemplo{" "}
              <code>uvicorn api:app --port 8000</code>) y configurá{" "}
              <code>VITE_API_URL</code> en <code>frontend/.env</code> o en
              Vercel.
            </p>
          </div>
        </div>
      )}

      <div className="rounded-xl border border-[#E2E8F0] bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-[#0F172A]">
              Perfiles Rápidos de Estudiante
            </h2>
            <p className="text-xs text-slate-500">
              Cargá valores base representativos (32 variables, sin{" "}
              <code>G3</code>) y ajustalos en el formulario.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            {STUDENT_PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                onClick={() => applyPreset(preset.id, preset.payload)}
                className={`rounded-lg border px-3 py-1.5 text-xs font-semibold transition-colors ${
                  activePreset === preset.id
                    ? "border-[#1E3A5F] bg-[#1E3A5F] text-white"
                    : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
                }`}
              >
                {preset.name}{" "}
                <span className="ml-1 opacity-75">({preset.badge})</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="space-y-6">
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
          {/* Section 1: Academic */}
          <section className="rounded-xl border border-[#E2E8F0] bg-white p-5">
            <h3 className="border-b border-slate-100 pb-3 text-sm font-bold text-[#1E3A5F]">
              1. Historial Académico y Estudio
            </h3>
            <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="font-medium text-slate-700">G1 (Nota 1.º periodo, 0-20)</span>
                <input
                  type="number"
                  min={0}
                  max={20}
                  value={form.G1}
                  onChange={(e) => updateField("G1", Number(e.target.value))}
                  className="font-mono-num w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                />
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">G2 (Nota 2.º periodo, 0-20)</span>
                <input
                  type="number"
                  min={0}
                  max={20}
                  value={form.G2}
                  onChange={(e) => updateField("G2", Number(e.target.value))}
                  className="font-mono-num w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                />
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">failures (Reprobaciones, 0-4)</span>
                <input
                  type="number"
                  min={0}
                  max={4}
                  value={form.failures}
                  onChange={(e) => updateField("failures", Number(e.target.value))}
                  className="font-mono-num w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                />
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">absences (Ausencias, 0-93)</span>
                <input
                  type="number"
                  min={0}
                  max={93}
                  value={form.absences}
                  onChange={(e) => updateField("absences", Number(e.target.value))}
                  className="font-mono-num w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                />
              </label>

              <label className="col-span-2 space-y-1">
                <span className="font-medium text-slate-700">
                  studytime (Horas de estudio semanal)
                </span>
                <select
                  value={form.studytime}
                  onChange={(e) => updateField("studytime", Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {[
                    [1, "1 (< 2 horas/sem)"],
                    [2, "2 (2 a 5 horas/sem)"],
                    [3, "3 (5 a 10 horas/sem)"],
                    [4, "4 (> 10 horas/sem)"],
                  ].map(([v, txt]) => (
                    <option key={v} value={v}>
                      {txt}
                    </option>
                  ))}
                </select>
              </label>

              {(
                [
                  ["schoolsup", "schoolsup (Apoyo escolar)"],
                  ["paid", "paid (Clases pagadas)"],
                  ["higher", "higher (Educ. superior)"],
                  ["activities", "activities (Extracurriculares)"],
                ] as const
              ).map(([field, label]) => (
                <label key={field} className="space-y-1">
                  <span className="font-medium text-slate-700">{label}</span>
                  <select
                    value={form[field]}
                    onChange={(e) => updateField(field, e.target.value)}
                    className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                  >
                    {CATEGORICAL_OPTIONS.yesNo.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </label>
              ))}
            </div>
          </section>

          {/* Section 2: Context */}
          <section className="rounded-xl border border-[#E2E8F0] bg-white p-5">
            <h3 className="border-b border-slate-100 pb-3 text-sm font-bold text-[#1E3A5F]">
              2. Contexto Familiar y Escolar
            </h3>
            <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="font-medium text-slate-700">age (Edad, 15-22)</span>
                <input
                  type="number"
                  min={15}
                  max={22}
                  value={form.age}
                  onChange={(e) => updateField("age", Number(e.target.value))}
                  className="font-mono-num w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                />
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">school (Escuela)</span>
                <select
                  value={form.school}
                  onChange={(e) => updateField("school", e.target.value)}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {CATEGORICAL_OPTIONS.school.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">sex (Sexo)</span>
                <select
                  value={form.sex}
                  onChange={(e) => updateField("sex", e.target.value)}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {CATEGORICAL_OPTIONS.sex.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">address (Zona)</span>
                <select
                  value={form.address}
                  onChange={(e) => updateField("address", e.target.value)}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {CATEGORICAL_OPTIONS.address.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">famsize (Tamaño hogar)</span>
                <select
                  value={form.famsize}
                  onChange={(e) => updateField("famsize", e.target.value)}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {CATEGORICAL_OPTIONS.famsize.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">Pstatus (Convivencia)</span>
                <select
                  value={form.Pstatus}
                  onChange={(e) => updateField("Pstatus", e.target.value)}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {CATEGORICAL_OPTIONS.Pstatus.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">Medu (Educ. madre)</span>
                <select
                  value={form.Medu}
                  onChange={(e) => updateField("Medu", Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {[
                    [0, "0 (Sin estudios)"],
                    [1, "1 (Primaria)"],
                    [2, "2 (5.º a 9.º grado)"],
                    [3, "3 (Secundaria)"],
                    [4, "4 (Superior)"],
                  ].map(([v, txt]) => (
                    <option key={v} value={v}>
                      {txt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">Fedu (Educ. padre)</span>
                <select
                  value={form.Fedu}
                  onChange={(e) => updateField("Fedu", Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {[
                    [0, "0 (Sin estudios)"],
                    [1, "1 (Primaria)"],
                    [2, "2 (5.º a 9.º grado)"],
                    [3, "3 (Secundaria)"],
                    [4, "4 (Superior)"],
                  ].map(([v, txt]) => (
                    <option key={v} value={v}>
                      {txt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">Mjob (Ocup. madre)</span>
                <select
                  value={form.Mjob}
                  onChange={(e) => updateField("Mjob", e.target.value)}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {CATEGORICAL_OPTIONS.Mjob.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">Fjob (Ocup. padre)</span>
                <select
                  value={form.Fjob}
                  onChange={(e) => updateField("Fjob", e.target.value)}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {CATEGORICAL_OPTIONS.Fjob.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">guardian (Tutor legal)</span>
                <select
                  value={form.guardian}
                  onChange={(e) => updateField("guardian", e.target.value)}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {CATEGORICAL_OPTIONS.guardian.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slate-700">reason (Motivo)</span>
                <select
                  value={form.reason}
                  onChange={(e) => updateField("reason", e.target.value)}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {CATEGORICAL_OPTIONS.reason.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </section>

          {/* Section 3: Habits and Support */}
          <section className="rounded-xl border border-[#E2E8F0] bg-white p-5">
            <h3 className="border-b border-slate-100 pb-3 text-sm font-bold text-[#1E3A5F]">
              3. Hábitos, Apoyo y Bienestar
            </h3>
            <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="font-medium text-slate-700">traveltime (Traslado)</span>
                <select
                  value={form.traveltime}
                  onChange={(e) => updateField("traveltime", Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                >
                  {[
                    [1, "1 (< 15 min)"],
                    [2, "2 (15 a 30 min)"],
                    [3, "3 (30 min a 1 h)"],
                    [4, "4 (> 1 hora)"],
                  ].map(([v, txt]) => (
                    <option key={v} value={v}>
                      {txt}
                    </option>
                  ))}
                </select>
              </label>

              {(
                [
                  ["famsup", "famsup (Apoyo familiar)"],
                  ["nursery", "nursery (Educ. inicial)"],
                  ["internet", "internet (Internet en casa)"],
                  ["romantic", "romantic (Relación pareja)"],
                ] as const
              ).map(([field, label]) => (
                <label key={field} className="space-y-1">
                  <span className="font-medium text-slate-700">{label}</span>
                  <select
                    value={form[field]}
                    onChange={(e) => updateField(field, e.target.value)}
                    className="w-full rounded-lg border border-slate-200 px-2.5 py-2 text-sm"
                  >
                    {CATEGORICAL_OPTIONS.yesNo.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </label>
              ))}

              {(
                [
                  ["famrel", "famrel (Relación familiar)"],
                  ["freetime", "freetime (Tiempo libre)"],
                  ["goout", "goout (Salidas)"],
                  ["Dalc", "Dalc (Alcohol semana)"],
                  ["Walc", "Walc (Alcohol fin sem.)"],
                  ["health", "health (Salud actual)"],
                ] as const
              ).map(([field, label]) => (
                <label key={field} className="space-y-1">
                  <span className="flex justify-between font-medium text-slate-700">
                    <span>{label}</span>
                    <span className="font-mono-num font-bold">{form[field]}/5</span>
                  </span>
                  <input
                    type="range"
                    min={1}
                    max={5}
                    value={form[field]}
                    onChange={(e) => updateField(field, Number(e.target.value))}
                    className="w-full accent-[#1E3A5F]"
                  />
                </label>
              ))}
            </div>
          </section>
        </div>

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl bg-[#1E3A5F] px-6 py-3 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-[#162C49] disabled:opacity-60"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            Predecir nivel con Scikit-learn
          </button>
        </div>
      </form>

      {error && (
        <div className="flex items-start gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-600" />
          <div>
            <p className="font-semibold">No se pudo completar la inferencia</p>
            <p className="mt-0.5 text-xs">{error}</p>
          </div>
        </div>
      )}

      {result && (
        <div className="grid grid-cols-1 gap-6 rounded-xl border border-[#E2E8F0] bg-white p-6 lg:grid-cols-12">
          <div className="space-y-4 lg:col-span-6">
            <div
              className={`rounded-xl border p-4 ${
                LEVEL_STYLES[result.predicted_level].bg
              } ${LEVEL_STYLES[result.predicted_level].border}`}
            >
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                Resultado real de <code>pipeline.predict()</code>
              </p>
              <div className="mt-1 flex items-baseline justify-between">
                <p
                  className={`text-2xl font-extrabold ${
                    LEVEL_STYLES[result.predicted_level].text
                  }`}
                >
                  {LEVEL_STYLES[result.predicted_level].label}
                </p>
                <span className="font-mono-num text-sm font-bold text-slate-700">
                  Confianza: {(result.confidence * 100).toFixed(1)}%
                </span>
              </div>
              <p className="mt-1 text-xs text-slate-600">
                {LEVEL_STYLES[result.predicted_level].summary}
              </p>
            </div>

            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={probChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="nivel" tick={{ fill: "#334155", fontSize: 12 }} />
                  <YAxis
                    domain={[0, 100]}
                    tick={{ fill: "#334155", fontSize: 12 }}
                    unit="%"
                  />
                  <Tooltip formatter={(val: number) => [`${val}%`, "Probabilidad"]} />
                  <Bar dataKey="probabilidad" radius={[6, 6, 0, 0]}>
                    {probChartData.map((entry) => (
                      <Cell key={entry.nivel} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="lg:col-span-6">
            <h3 className="text-base font-bold text-[#0F172A]">
              Recomendaciones de Seguimiento Pedagógico
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Guía constructiva asociada a la predicción del modelo entrenado.
            </p>
            <ul className="mt-4 space-y-2.5">
              {result.recommendations.map((rec, idx) => (
                <li
                  key={idx}
                  className="flex items-start gap-2.5 rounded-lg border border-slate-100 bg-slate-50 p-3 text-sm text-slate-700"
                >
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#1E3A5F]" />
                  <span>{rec}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </div>
  );
}
