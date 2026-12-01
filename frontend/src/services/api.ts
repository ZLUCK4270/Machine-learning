import type {
  BatchPredictionResponse,
  DashboardData,
  PredictionResponse,
  StudentPayload,
} from "../types";

export const API_BASE_URL = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

export function isLiveApiConfigured(): boolean {
  return API_BASE_URL.length > 0;
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    let message = `Error HTTP ${response.status}`;
    try {
      const errBody = await response.json();
      if (errBody?.detail) {
        message = String(errBody.detail);
      }
    } catch {
      // Keep default HTTP message
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

async function loadStaticDemoDashboard(): Promise<DashboardData> {
  const [metadata, evaluation, fairness, eda, registry] = await Promise.all([
    fetchJson<DashboardData["metadata"]>("/demo/model_metadata.json"),
    fetchJson<DashboardData["evaluation"]>("/demo/evaluation_summary.json"),
    fetchJson<DashboardData["fairness"]>("/demo/fairness_and_errors.json"),
    fetchJson<DashboardData["eda"]>("/demo/eda_summary.json"),
    fetchJson<DashboardData["registry"]>("/demo/registry.json"),
  ]);
  return { metadata, evaluation, fairness, eda, registry };
}

export async function fetchDashboardData(): Promise<{
  data: DashboardData;
  mode: "live" | "demo";
  reason?: string;
}> {
  if (isLiveApiConfigured()) {
    try {
      const data = await fetchJson<DashboardData>(`${API_BASE_URL}/api/dashboard`);
      return { data, mode: "live" };
    } catch (err) {
      const demo = await loadStaticDemoDashboard();
      return {
        data: demo,
        mode: "demo",
        reason:
          err instanceof Error
            ? `API no disponible (${err.message}); mostrando reportes reales estáticos del repositorio.`
            : "API no disponible; mostrando reportes reales estáticos del repositorio.",
      };
    }
  }

  const demo = await loadStaticDemoDashboard();
  return {
    data: demo,
    mode: "demo",
    reason:
      "VITE_API_URL no configurada: las vistas analíticas muestran los JSON reales generados en reports/ y models/.",
  };
}

export async function predictStudentLive(
  payload: StudentPayload
): Promise<PredictionResponse> {
  if (!isLiveApiConfigured()) {
    throw new Error(
      "La API de inferencia en vivo no está conectada (VITE_API_URL no configurada). Nunca se simulan predicciones con reglas if/else."
    );
  }
  return fetchJson<PredictionResponse>(`${API_BASE_URL}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function predictBatchHoldoutLive(): Promise<BatchPredictionResponse> {
  if (!isLiveApiConfigured()) {
    throw new Error(
      "La API de inferencia en vivo no está conectada (VITE_API_URL no configurada)."
    );
  }
  return fetchJson<BatchPredictionResponse>(`${API_BASE_URL}/api/predict/batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ use_holdout: true }),
  });
}

export async function predictBatchCsvLive(
  file: File,
  sep: "," | ";"
): Promise<BatchPredictionResponse> {
  if (!isLiveApiConfigured()) {
    throw new Error(
      "La API de inferencia en vivo no está conectada (VITE_API_URL no configurada)."
    );
  }
  const formData = new FormData();
  formData.append("file", file);
  formData.append("sep", sep);

  return fetchJson<BatchPredictionResponse>(`${API_BASE_URL}/api/predict/batch`, {
    method: "POST",
    body: formData,
  });
}
