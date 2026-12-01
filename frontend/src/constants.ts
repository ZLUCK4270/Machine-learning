import type { PerformanceLevel, StudentPayload } from "./types";

export const CLASS_ORDER: PerformanceLevel[] = ["Bajo", "Medio", "Alto"];

export const LEVEL_STYLES: Record<
  PerformanceLevel,
  {
    color: string;
    bg: string;
    border: string;
    text: string;
    label: string;
    summary: string;
  }
> = {
  Bajo: {
    color: "#DC2626",
    bg: "bg-red-50",
    border: "border-red-200",
    text: "text-red-700",
    label: "Bajo (Riesgo)",
    summary: "Requiere acompañamiento temprano y plan de refuerzo.",
  },
  Medio: {
    color: "#D97706",
    bg: "bg-amber-50",
    border: "border-amber-200",
    text: "text-amber-700",
    label: "Medio (Regular)",
    summary: "Desempeño regular; mantener seguimiento quincenal.",
  },
  Alto: {
    color: "#059669",
    bg: "bg-emerald-50",
    border: "border-emerald-200",
    text: "text-emerald-700",
    label: "Alto (Satisfactorio)",
    summary: "Desempeño satisfactorio; fomentar participación activa.",
  },
};

export const DEFAULT_STUDENT_PAYLOAD: StudentPayload = {
  school: "GP",
  sex: "F",
  age: 17,
  address: "U",
  famsize: "GT3",
  Pstatus: "T",
  Medu: 2,
  Fedu: 2,
  Mjob: "other",
  Fjob: "other",
  reason: "course",
  guardian: "mother",
  traveltime: 1,
  studytime: 2,
  failures: 0,
  schoolsup: "no",
  famsup: "yes",
  paid: "no",
  activities: "no",
  nursery: "yes",
  higher: "yes",
  internet: "yes",
  romantic: "no",
  famrel: 4,
  freetime: 3,
  goout: 3,
  Dalc: 1,
  Walc: 2,
  health: 4,
  absences: 2,
  G1: 11,
  G2: 11,
};

export const STUDENT_PRESETS: Array<{
  id: string;
  name: string;
  badge: string;
  payload: StudentPayload;
}> = [
  {
    id: "standard",
    name: "Estándar",
    badge: "Base",
    payload: DEFAULT_STUDENT_PAYLOAD,
  },
  {
    id: "risk",
    name: "Perfil Riesgo",
    badge: "Bajo",
    payload: {
      ...DEFAULT_STUDENT_PAYLOAD,
      G1: 7,
      G2: 7,
      failures: 2,
      absences: 14,
      studytime: 1,
      higher: "no",
      schoolsup: "no",
    },
  },
  {
    id: "regular",
    name: "Perfil Regular",
    badge: "Medio",
    payload: {
      ...DEFAULT_STUDENT_PAYLOAD,
      G1: 11,
      G2: 11,
      failures: 0,
      absences: 4,
      studytime: 2,
    },
  },
  {
    id: "high",
    name: "Perfil Satisfactorio",
    badge: "Alto",
    payload: {
      ...DEFAULT_STUDENT_PAYLOAD,
      G1: 16,
      G2: 17,
      failures: 0,
      absences: 0,
      studytime: 4,
      higher: "yes",
    },
  },
];

export const CATEGORICAL_OPTIONS: Record<string, Array<{ value: string; label: string }>> = {
  school: [
    { value: "GP", label: "GP (Gabriel Pereira)" },
    { value: "MS", label: "MS (Mousinho da Silveira)" },
  ],
  sex: [
    { value: "F", label: "F (Femenino)" },
    { value: "M", label: "M (Masculino)" },
  ],
  address: [
    { value: "U", label: "U (Urbana)" },
    { value: "R", label: "R (Rural)" },
  ],
  famsize: [
    { value: "GT3", label: "GT3 (> 3 integrantes)" },
    { value: "LE3", label: "LE3 (<= 3 integrantes)" },
  ],
  Pstatus: [
    { value: "T", label: "T (Padres conviven)" },
    { value: "A", label: "A (Separados)" },
  ],
  Mjob: [
    { value: "at_home", label: "Hogar (at_home)" },
    { value: "health", label: "Salud (health)" },
    { value: "other", label: "Otro (other)" },
    { value: "services", label: "Servicios (services)" },
    { value: "teacher", label: "Docencia (teacher)" },
  ],
  Fjob: [
    { value: "at_home", label: "Hogar (at_home)" },
    { value: "health", label: "Salud (health)" },
    { value: "other", label: "Otro (other)" },
    { value: "services", label: "Servicios (services)" },
    { value: "teacher", label: "Docencia (teacher)" },
  ],
  reason: [
    { value: "course", label: "Preferencia curricular (course)" },
    { value: "home", label: "Cercanía al hogar (home)" },
    { value: "reputation", label: "Reputación escolar (reputation)" },
    { value: "other", label: "Otro (other)" },
  ],
  guardian: [
    { value: "mother", label: "Madre" },
    { value: "father", label: "Padre" },
    { value: "other", label: "Otro tutor" },
  ],
  yesNo: [
    { value: "no", label: "No" },
    { value: "yes", label: "Sí" },
  ],
};
