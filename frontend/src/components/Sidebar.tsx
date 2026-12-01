import {
  BarChart3,
  ChevronLeft,
  ChevronRight,
  FileSpreadsheet,
  GraduationCap,
  LayoutDashboard,
  ShieldAlert,
  UserCheck,
  X,
} from "lucide-react";
import type { ViewId } from "../types";

interface SidebarProps {
  activeView: ViewId;
  onSelectView: (view: ViewId) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  apiMode: "live" | "demo";
}

const NAV_ITEMS: Array<{
  id: ViewId;
  label: string;
  subtitle: string;
  icon: typeof LayoutDashboard;
}> = [
  {
    id: "overview",
    label: "Panel Ejecutivo",
    subtitle: "KPIs y Go/No-Go",
    icon: LayoutDashboard,
  },
  {
    id: "individual",
    label: "Evaluador Individual",
    subtitle: "Inferencia en vivo",
    icon: UserCheck,
  },
  {
    id: "batch",
    label: "Lotes y Data Drift",
    subtitle: "CSV y cohorte Holdout",
    icon: FileSpreadsheet,
  },
  {
    id: "models",
    label: "Modelos y EDA",
    subtitle: "5 algoritmos y Chi²",
    icon: BarChart3,
  },
  {
    id: "fairness",
    label: "Equidad y Auditoría",
    subtitle: "Subgrupos y registro",
    icon: ShieldAlert,
  },
];

export function Sidebar({
  activeView,
  onSelectView,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
  apiMode,
}: SidebarProps) {
  const content = (
    <div className="flex h-full flex-col bg-[#1E3A5F] text-white">
      <div className="flex items-center justify-between border-b border-white/10 px-4 py-4">
        <div className="flex items-center gap-3 overflow-hidden">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-white/15">
            <GraduationCap className="h-5 w-5 text-white" />
          </div>
          {!collapsed && (
            <div className="min-w-0">
              <p className="truncate text-sm font-bold tracking-tight">
                Observatorio ML
              </p>
              <p className="truncate text-[11px] text-slate-300">
                Rendimiento Académico
              </p>
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onToggleCollapse}
          className="hidden rounded-md p-1.5 text-slate-300 hover:bg-white/10 hover:text-white lg:inline-flex"
          aria-label="Colapsar barra lateral"
        >
          {collapsed ? (
            <ChevronRight className="h-4 w-4" />
          ) : (
            <ChevronLeft className="h-4 w-4" />
          )}
        </button>

        <button
          type="button"
          onClick={onCloseMobile}
          className="rounded-md p-1.5 text-slate-300 hover:bg-white/10 hover:text-white lg:hidden"
          aria-label="Cerrar menú"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 space-y-1.5 p-3">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onSelectView(item.id);
                onCloseMobile();
              }}
              className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left transition-colors ${
                isActive
                  ? "bg-white text-[#1E3A5F] shadow-sm"
                  : "text-slate-200 hover:bg-white/10 hover:text-white"
              }`}
              title={collapsed ? item.label : undefined}
            >
              <Icon className="h-5 w-5 shrink-0" />
              {!collapsed && (
                <div className="min-w-0">
                  <div className="truncate text-sm font-semibold">
                    {item.label}
                  </div>
                  <div
                    className={`truncate text-[11px] ${
                      isActive ? "text-slate-500" : "text-slate-300"
                    }`}
                  >
                    {item.subtitle}
                  </div>
                </div>
              )}
            </button>
          );
        })}
      </nav>

      <div className="border-t border-white/10 p-3">
        <div
          className={`flex items-center gap-2 rounded-lg bg-white/10 px-3 py-2 text-xs ${
            collapsed ? "justify-center" : ""
          }`}
        >
          <span
            className={`h-2.5 w-2.5 shrink-0 rounded-full ${
              apiMode === "live" ? "bg-emerald-400" : "bg-amber-400"
            }`}
          />
          {!collapsed && (
            <span className="truncate text-slate-200">
              {apiMode === "live" ? "API ML Conectada" : "Modo Demo Estático"}
            </span>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-slate-900/50 lg:hidden"
          onClick={onCloseMobile}
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-50 w-64 transform transition-transform duration-200 lg:hidden ${
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        {content}
      </aside>

      <aside
        className={`hidden shrink-0 transition-all duration-200 lg:block ${
          collapsed ? "w-20" : "w-64"
        }`}
      >
        <div className="sticky top-0 h-screen">{content}</div>
      </aside>
    </>
  );
}
