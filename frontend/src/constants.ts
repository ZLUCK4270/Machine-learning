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

export const VARIABLE_ES: Record<string, string> = {
  school: "Institución educativa",
  sex: "Sexo",
  age: "Edad del estudiante",
  address: "Zona de residencia",
  famsize: "Tamaño familiar",
  Pstatus: "Convivencia parental",
  Medu: "Educación de la madre",
  Fedu: "Educación del padre",
  Mjob: "Ocupación de la madre",
  Fjob: "Ocupación del padre",
  reason: "Motivo de elección escolar",
  guardian: "Tutor legal",
  traveltime: "Tiempo de traslado",
  studytime: "Horas de estudio semanal",
  failures: "Reprobaciones previas",
  schoolsup: "Apoyo educativo escolar",
  famsup: "Apoyo educativo familiar",
  paid: "Clases particulares pagadas",
  activities: "Actividades extracurriculares",
  nursery: "Asistió a educación inicial",
  higher: "Aspira a educación superior",
  internet: "Acceso a internet en casa",
  romantic: "Relación sentimental",
  famrel: "Calidad relación familiar",
  freetime: "Tiempo libre tras clases",
  goout: "Salidas con amigos",
  Dalc: "Consumo alcohol entre semana",
  Walc: "Consumo alcohol fin de semana",
  health: "Estado de salud actual",
  absences: "Número de ausencias",
  G1: "Nota 1.º periodo",
  G2: "Nota 2.º periodo",
  G3: "Nota final",
  grade_avg: "Promedio parcial (G1 y G2)",
  grade_trend: "Tendencia entre parciales (G2 - G1)",
  total_alcohol: "Consumo total de alcohol",
  parent_edu_avg: "Promedio educativo parental",
  absences_log: "Logaritmo de ausencias",
};

export const VALUE_ES: Record<string, string> = {
  F: "Femenino",
  M: "Masculino",
  GP: "Gabriel Pereira",
  MS: "Mousinho da Silveira",
  R: "Rural",
  U: "Urbana",
  yes: "Sí",
  no: "No",
};

export function formatFeature(name: string): string {
  const desc = VARIABLE_ES[name];
  return desc ? `${name} (${desc})` : name;
}

export function formatGroupValue(val: string): string {
  const desc = VALUE_ES[val];
  return desc ? `${val} (${desc})` : val;
}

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
    { value: "GT3", label: "GT3 (Más de 3 integrantes)" },
    { value: "LE3", label: "LE3 (3 o menos integrantes)" },
  ],
  Pstatus: [
    { value: "T", label: "T (Padres conviven)" },
    { value: "A", label: "A (Padres separados)" },
  ],
  Mjob: [
    { value: "at_home", label: "at_home (En casa)" },
    { value: "health", label: "health (Salud)" },
    { value: "other", label: "other (Otro)" },
    { value: "services", label: "services (Servicios públicos)" },
    { value: "teacher", label: "teacher (Docencia)" },
  ],
  Fjob: [
    { value: "at_home", label: "at_home (En casa)" },
    { value: "health", label: "health (Salud)" },
    { value: "other", label: "other (Otro)" },
    { value: "services", label: "services (Servicios públicos)" },
    { value: "teacher", label: "teacher (Docencia)" },
  ],
  reason: [
    { value: "course", label: "course (Preferencia de curso)" },
    { value: "home", label: "home (Cercanía al hogar)" },
    { value: "reputation", label: "reputation (Reputación escolar)" },
    { value: "other", label: "other (Otro)" },
  ],
  guardian: [
    { value: "mother", label: "mother (Madre)" },
    { value: "father", label: "father (Padre)" },
    { value: "other", label: "other (Otro tutor)" },
  ],
  yesNo: [
    { value: "no", label: "no (No)" },
    { value: "yes", label: "yes (Sí)" },
  ],
};
