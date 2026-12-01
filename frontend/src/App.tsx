import { useEffect, useState } from "react";
import { Loader2, Menu, RefreshCw } from "lucide-react";
import { Sidebar } from "./components/Sidebar";
import { fetchDashboardData } from "./services/api";
import type { DashboardData, ViewId } from "./types";
import { BatchDriftView } from "./views/BatchDriftView";
import { FairnessAuditView } from "./views/FairnessAuditView";
import { IndividualView } from "./views/IndividualView";
import { ModelsEdaView } from "./views/ModelsEdaView";
import { OverviewView } from "./views/OverviewView";

const VIEW_TITLES: Record<ViewId, { title: string; subtitle: string }> = {
  overview: {
    title: "Panel Ejecutivo",
    subtitle: "KPIs del modelo seleccionado, dictamen CRISP-DM y distribución histórica",
  },
  individual: {
    title: "Evaluador Individual",
    subtitle: "Predicción supervisada en tiempo real mediante pipeline Scikit-learn",
  },
  batch: {
    title: "Lotes y Monitor de Data Drift",
    subtitle: "Puntuación masiva de CSV o cohorte reservada sin fuga de datos",
  },
  models: {
    title: "Laboratorio de Modelos y EDA",
    subtitle: "Comparativa de 5 algoritmos con GridSearchCV, matriz de confusión y Chi²",
  },
  fairness: {
    title: "Auditoría de Equidad y Registro",
    subtitle: "Métricas por subgrupos sensibles, análisis de falsos negativos e historial",
  },
};

export default function App() {
  const [activeView, setActiveView] = useState<ViewId>("overview");
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [dashboard, setDashboard] = useState<DashboardData | null>(null);
  const [apiMode, setApiMode] = useState<"live" | "demo">("demo");
  const [modeNote, setModeNote] = useState<string | undefined>(undefined);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const loadData = async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const res = await fetchDashboardData();
      setDashboard(res.data);
      setApiMode(res.mode);
      setModeNote(res.reason);
    } catch (err) {
      setLoadError(
        err instanceof Error ? err.message : "Error cargando datos del dashboard."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadData();
  }, []);

  const currentHeader = VIEW_TITLES[activeView];

  return (
    <div className="flex min-h-screen bg-[#F8FAFC] text-[#0F172A]">
      <Sidebar
        activeView={activeView}
        onSelectView={setActiveView}
        collapsed={collapsed}
        onToggleCollapse={() => setCollapsed((c) => !c)}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
        apiMode={apiMode}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 border-b border-[#E2E8F0] bg-white/95 px-4 py-3.5 backdrop-blur sm:px-6">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => setMobileOpen(true)}
                className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-50 lg:hidden"
                aria-label="Abrir menú"
              >
                <Menu className="h-5 w-5" />
              </button>
              <div>
                <h1 className="text-lg font-extrabold tracking-tight text-[#0F172A]">
                  {currentHeader.title}
                </h1>
                <p className="text-xs text-slate-500">{currentHeader.subtitle}</p>
              </div>
            </div>

            <div className="flex items-center gap-2.5">
              <span
                className={`hidden rounded-full border px-3 py-1 text-xs font-semibold sm:inline-flex ${
                  apiMode === "live"
                    ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                    : "border-amber-200 bg-amber-50 text-amber-800"
                }`}
              >
                {apiMode === "live" ? "En vivo (FastAPI/Starlette)" : "Demo (JSON reales)"}
              </span>

              <button
                type="button"
                onClick={() => void loadData()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Actualizar
              </button>
            </div>
          </div>

          {modeNote && (
            <p className="mt-2 rounded-md bg-slate-50 px-3 py-1.5 text-[11px] text-slate-600">
              {modeNote}
            </p>
          )}
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6">
          {loading && !dashboard ? (
            <div className="flex h-64 items-center justify-center gap-2 text-sm text-slate-600">
              <Loader2 className="h-5 w-5 animate-spin text-[#1E3A5F]" />
              Cargando métricas y artefactos del modelo...
            </div>
          ) : loadError ? (
            <div className="rounded-xl border border-red-200 bg-red-50 p-6 text-sm text-red-800">
              {loadError}
            </div>
          ) : dashboard ? (
            <>
              {activeView === "overview" && <OverviewView data={dashboard} />}
              {activeView === "individual" && <IndividualView />}
              {activeView === "batch" && <BatchDriftView />}
              {activeView === "models" && <ModelsEdaView data={dashboard} />}
              {activeView === "fairness" && <FairnessAuditView data={dashboard} />}
            </>
          ) : null}
        </main>
      </div>
    </div>
  );
}
