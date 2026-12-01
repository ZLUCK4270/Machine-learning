# Trabajo Final: Modelo de Clasificación de Machine Learning para Predecir el Rendimiento Académico

Documento técnico integral que explica el funcionamiento general de la solución, desarrolla cada uno de los 11 apartados del curso **Taller de Desarrollo de Aplicaciones con Machine Learning** y documenta el cumplimiento completo de las 6 fases **CRISP-DM**.

---

## Tabla de contenido

1. [Tema](#1-tema)
2. [Objetivo](#2-objetivo)
3. [Consideraciones y uso responsable](#3-consideraciones-y-uso-responsable)
4. [Caso práctico y criterios de negocio (CRISP-DM Fase 1)](#4-caso-práctico-y-criterios-de-negocio-crisp-dm-fase-1)
5. [Condiciones para el desarrollo del caso](#5-condiciones-para-el-desarrollo-del-caso)
6. [Propuesta de solución: EDA, Ingeniería, Modelado y Equidad](#6-propuesta-de-solución-eda-ingeniería-modelado-y-equidad)
7. [Respuestas a las preguntas guía](#7-respuestas-a-las-preguntas-guía)
8. [Esquemas, diagramas y evidencias de la arquitectura](#8-esquemas-diagramas-y-evidencias-de-la-arquitectura)
9. [Orientación técnica implementada](#9-orientación-técnica-implementada)
10. [Cumplimiento de recomendaciones y demostración en no vistos](#10-cumplimiento-de-recomendaciones-y-demostración-en-no-vistos)
11. [Etapas, despliegue, monitoreo, pruebas totales y retrospectiva CRISP-DM](#11-etapas-despliegue-monitoreo-pruebas-totales-y-retrospectiva-crisp-dm)

---

## 1. Tema

Creación de un modelo de clasificación supervisada de Machine Learning para predecir el nivel (**Bajo**, **Medio**, **Alto**) de rendimiento académico de los estudiantes en una institución educativa, integrado en una aplicación web funcional desarrollada en Streamlit con auditoría de equidad y monitoreo de *data drift*.

---

## 2. Objetivo

Construir una aplicación práctica y verificable de principio a fin que procese datos académicos y conductuales históricos, genere variables derivadas sin fuga de información (*data leakage*), entrene y ajuste mediante `GridSearchCV` cinco algoritmos de clasificación supervisada, seleccione el modelo óptimo bajo criterios pedagógicos y evalúe su equidad, calibración y estabilidad operativa en despliegue.

---

## 3. Consideraciones y uso responsable

- **Apoyo al docente, no sanción:** Los resultados (`Bajo`, `Medio`, `Alto`, probabilidades por clase y sugerencias) son alertas preventivas para tutorías o refuerzo académico; nunca un mecanismo automático de exclusión ni sanción.
- **Confidencialidad y telemetría sin PII:** La aplicación opera localmente con datos anonimizados. El registro de inferencias ([src/monitoring.py](src/monitoring.py)) guarda únicamente conteos agregados y marcas de tiempo en JSONL, sin registrar datos individuales ni atributos sensibles.
- **Origen y limitaciones de los datos:** Datasets públicos UCI (*Student Performance Dataset*, Cortez & Silva, 2008: [student/student-por.csv](student/student-por.csv) con 649 registros y [student/student-mat.csv](student/student-mat.csv) con 395 registros) bajo escala portuguesa 0–20. Su aplicación en otra institución requiere recalibrar umbrales y reentrenar con datos propios.

---

## 4. Caso práctico y criterios de negocio (CRISP-DM Fase 1)

### Problemática y matriz de decisión

La revisión manual de notas y asistencias impide anticipar el riesgo de reprobación. Para alinear el modelo con las necesidades docentes se definieron criterios cuantitativos *a priori* en [src/config.py](src/config.py):

| Criterio CRISP-DM (`SUCCESS_CRITERIA`) | Umbral / Valor definido | Justificación institucional |
|---|---|---|
| `min_recall_bajo` | `>= 0.75` | Detectar al menos 3 de cada 4 estudiantes que terminarán en nivel `Bajo`. |
| `min_f1_macro` | `>= 0.75` | Evitar sesgo hacia la clase mayoritaria (`Medio`). |
| `min_accuracy` | `>= 0.75` | Mantener exactitud global confiable para uso docente. |
| `max_subgroup_recall_gap` | `<= 0.25` | Limitar brechas de sensibilidad entre subgrupos (`sex`, `school`, `address`). |
| Matriz de costo (`cost_fn_bajo` / `cost_fp_bajo`) | `5.0` / `1.0` | No atender a un estudiante en riesgo (`FN`) cuesta 5 veces más que dar seguimiento preventivo a uno `Medio` (`FP`). |

### Definición de la variable objetivo (`nivel_rendimiento`)

| Nivel | Regla sobre `G3` (0–20) | Cantidad (`student-por.csv`) | Porcentaje | Acción pedagógica |
|---|---|---:|---:|---|
| **Bajo** | `G3 < 10` (0 a 9) | 100 | 15.41% | Tutoría temprana, entrevista de orientación y refuerzo académico. |
| **Medio** | `10 <= G3 <= 13` | 355 | 54.70% | Seguimiento quincenal y fortalecimiento de hábitos de estudio. |
| **Alto** | `G3 >= 14` (14 a 20) | 194 | 29.89% | Desempeño satisfactorio: fomentar participación y retos académicos. |

---

## 5. Condiciones para el desarrollo del caso

1. **Datos históricos:** 649 registros (Portugués) + 395 registros (Matemáticas), 33 columnas, 0 nulos, 0 duplicados.
2. **Limpieza y transformación sin fuga:** `AcademicFeatureEngineer` + `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`) ajustados únicamente sobre `X_train` (`519` filas). `G3` se elimina estrictamente antes de entrenar o predecir.
3. **Comparación de algoritmos:** 5 clasificadores supervisados ajustados con `GridSearchCV` estratificado de 5 pliegues.
4. **Interfaz funcional real:** [app.py](app.py) ejecuta `pipeline.predict()` y `pipeline.predict_proba()` de Scikit-learn sobre el modelo guardado en [models/best_model.joblib](models/best_model.joblib).

---

## 6. Propuesta de solución: EDA, Ingeniería, Modelado y Equidad

### 6.1 Comprensión de datos (CRISP-DM Fase 2)

Resultados verificados en [reports/eda_summary.json](reports/eda_summary.json):

- **Estadísticos de `G3` en `student-por.csv`:** mínimo `0.0`, máximo `19.0`, media `11.91`, mediana `12.0`, desviación estándar `3.23`.
- **Promedios por clase:**
  - `Bajo`: `G1=7.78`, `G2=7.53`, `G3=6.89`, `absences=4.61`, `failures=0.75`, `studytime=1.61`.
  - `Medio`: `G1=10.86`, `G2=10.97`, `G3=11.39`, `absences=3.72`, `failures=0.19`, `studytime=1.89`.
  - `Alto`: `G1=14.24`, `G2=14.75`, `G3=15.43`, `absences=3.05`, `failures=0.02`, `studytime=2.18`.
- **Análisis de valores atípicos (IQR) y ceros en `G3`:**
  - `absences`: `21` outliers (`3.24%`, límite superior `15.0`).
  - `G2`: `25` outliers (`3.85%`); `G1`: `16` (`2.47%`); `G3`: `16` (`2.47%`).
  - Registros con `G3 = 0`: `15` estudiantes (`2.31%`) en Portugués y `38` (`9.62%`) en Matemáticas.
- **Pruebas de asociación categórica ($\chi^2$ y V de Cramér, $p < 0.05$):**
  - `higher` ($V=0.3372$, $p<0.0001$), `school` ($V=0.3028$, $p<0.0001$), `schoolsup` ($V=0.1774$, $p=0.000037$), `Mjob` ($V=0.1565$), `address` ($V=0.1481$), `internet` ($V=0.1462$), `sex` ($V=0.1124$, $p=0.0166$) y `paid` ($V=0.0985$).
- **Distribución en atributos sensibles (`student-por.csv`):**
  - Por escuela: `GP` tiene `7.57%` en `Bajo` frente a `30.09%` en `MS`.
  - Por zona: `R` (rural) `22.34%` en `Bajo` frente a `12.39%` en `U` (urbana).
  - Por sexo: `M` `18.80%` en `Bajo` frente a `13.05%` en `F`.

![Distribución de clases objetivo y nota final G3](reports/figures/01_distribucion_nivel_rendimiento.png)

![Relación entre notas parciales G1/G2 y nivel de rendimiento](reports/figures/02_notas_parciales_vs_rendimiento.png)

![Factores conductuales y de historial académico](reports/figures/03_factores_comportamiento.png)

![Matriz de correlación de variables numéricas](reports/figures/04_correlacion_numericas.png)

---

### 6.2 Ingeniería de características (CRISP-DM Fase 3)

En [src/data_prep.py](src/data_prep.py), `AcademicFeatureEngineer` agrega de forma segura (sin tocar `G3` y compatible con escenarios sin `G1`/`G2`) cinco características derivadas:
- `total_alcohol = Dalc + Walc`
- `parent_edu_avg = (Medu + Fedu) / 2`
- `absences_log = log1p(absences)` (atenúa asimetría de los *outliers* de inasistencia)
- `grade_avg = (G1 + G2) / 2` (si hay notas parciales)
- `grade_trend = G2 - G1` (captura mejora o caída entre periodos)

---

### 6.3 Modelado, ajuste con `GridSearchCV` y comparación (CRISP-DM Fase 4)

Sobre la partición estratificada (`519` entrenamiento / `130` prueba no vista), `GridSearchCV` (`5-fold` optimizando `0.5 * F1_macro + 0.5 * Recall_Bajo`) produjo los siguientes resultados verificados ([reports/model_comparison.csv](reports/model_comparison.csv)):

| Modelo | Mejores Hiperparámetros | Accuracy | F1-macro | **Recall (Bajo)** | ROC-AUC (OvR) | PR-AUC (Bajo) | Brier (Bajo) | Costo Pedagógico | Puntaje Selección |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Árbol de Decisión** | `max_depth=4, min_samples_leaf=12` | **0.8000** | **0.7827** | **0.7500** | 0.8915 | 0.7794 | 0.0637 | **30.0** | **0.7747** |
| **HistGradientBoosting** | `lr=0.05, max_depth=3` | **0.8308** | **0.8062** | 0.7000 | **0.9310** | **0.8207** | **0.0628** | 35.0 | 0.7739 |
| **Random Forest** | `max_depth=None, min_samples_leaf=4` | 0.8154 | 0.7885 | 0.7000 | 0.9176 | 0.8111 | 0.0633 | 36.0 | 0.7629 |
| **Regresión Logística** | `C=2.0` | 0.8000 | 0.7768 | 0.7000 | 0.9186 | 0.8007 | 0.0754 | 36.0 | 0.7546 |
| **KNN** | `n_neighbors=9, weights=distance` | 0.7077 | 0.5935 | 0.2000 | 0.8298 | 0.7000 | 0.0874 | 81.0 | 0.4786 |

#### Métricas por clase del modelo seleccionado (`Árbol de Decisión`)

| Clase | Precision | Recall | F1-score | Soporte (Test) |
|---|---:|---:|---:|---:|
| **Bajo** | 0.7500 | **0.7500** | 0.7500 | 20 |
| **Medio** | 0.7848 | 0.8732 | 0.8267 | 71 |
| **Alto** | 0.8710 | 0.6923 | 0.7714 | 39 |

![Comparación gráfica de modelos ajustados](reports/figures/05_comparacion_modelos.png)

![Matrices de confusión de los cinco algoritmos](reports/figures/06_matrices_confusion.png)

![Curvas ROC y Precision-Recall para detección de riesgo](reports/figures/08_curvas_roc_pr.png)

![Importancia por permutación de características](reports/figures/07_importancia_caracteristicas.png)

> **Nota de interpretabilidad:** Al limitar el árbol seleccionado a `max_depth=4` y `min_samples_leaf=12`, el modelo se apoya exclusivamente en `G2` (`0.3944 ± 0.0524`) y `G1` (`0.1058 ± 0.0464`) sobre las variables crudas (junto a `grade_avg`/`grade_trend`), logrando máxima interpretabilidad y el mayor `Recall(Bajo) = 0.7500` con el menor costo pedagógico (`30.0`), superando en detección de riesgo a `HistGradientBoosting` (`Accuracy = 0.8308`, `Recall(Bajo) = 0.7000`, costo `35.0`).

---

### 6.4 Evaluación de equidad (*Fairness*), análisis de errores y dictamen Go/No-Go (CRISP-DM Fase 5)

La auditoría automatizada en [reports/fairness_and_errors.json](reports/fairness_and_errors.json) desagregó el desempeño del modelo seleccionado en el conjunto de prueba (`n=130`):

| Atributo sensible | Subgrupos (`count` / `support_bajo`) | Accuracy | Recall (Bajo) | Brecha máx. Recall(Bajo) | Alerta (`> 0.25`) |
|---|---|---:|---:|---:|:---:|
| `sex` | `F` (82 / 12) vs `M` (48 / 8) | 0.8293 vs 0.7500 | **0.9167** vs **0.5000** | **0.4167** | **Sí** |
| `school` | `GP` (79 / 5) vs `MS` (51 / 15) | 0.8228 vs 0.7647 | 0.6000 vs 0.8000 | 0.2000 | No |
| `address` | `R` (41 / 10) vs `U` (89 / 10) | 0.8293 vs 0.7865 | 0.8000 vs 0.7000 | 0.1000 | No |

**Análisis cualitativo de los 5 falsos negativos en `Bajo`:**
Cuatro de los cinco estudiantes `Bajo` clasificados como `Medio` (`IDs` `81`, `508`, `52`, `565`) son varones (`sex="M"`) con calificaciones parciales justo en el borde de aprobación (`G1=10`, `G2=9` o `10`) que cayeron en `G3 < 10` al cierre; el quinto (`ID 646`) pasó de `G1=11, G2=12` a `G3 < 10`. Esto explica directamente la brecha de *recall* por sexo (`0.50` en `M`).

- **Dictamen automático Go/No-Go:** **`CONDITIONAL_GO`**
  - `recall_bajo >= 0.75`: **Aprobado** (`0.7500`)
  - `f1_macro >= 0.75`: **Aprobado** (`0.7827`)
  - `accuracy >= 0.75`: **Aprobado** (`0.8000`)
  - `fairness_gap <= 0.25`: **Observación en `sex` (`0.4167`)** — Apto como apoyo docente, recomendando seguimiento manual extra en estudiantes con `G2` entre `9` y `10`.

---

### 6.5 Ablación temprana y validación cruzada en Matemáticas

1. **Sin notas parciales (`G1`, `G2` excluidas):** `Árbol de Decisión` alcanza `Recall(Bajo) = 0.6000`, `Accuracy = 0.5231`, `F1-macro = 0.5195`; `HistGradientBoosting` `Accuracy = 0.5462`, `PR-AUC(Bajo) = 0.5232`. Demuestra señal útil previa a los exámenes, aunque las notas parciales elevan el `F1-macro` de `~0.52` a `0.78`.
2. **Dataset secundario ([student-mat.csv](student/student-mat.csv), 316 train / 79 test):** `Árbol de Decisión` logra `Accuracy = 0.9241`, `F1-macro = 0.9289`, `Recall(Bajo) = 0.8462`; `Regresión Logística` logra `Accuracy = 0.8861`, `F1-macro = 0.8892`, **`Recall(Bajo) = 0.8846`** (`ROC-AUC OvR = 0.9799`); `HistGradientBoosting` `Accuracy = 0.8987`, `F1-macro = 0.9036`.

---

## 7. Respuestas a las preguntas guía

1. **Principales variables influyentes:** Evaluaciones parciales (`G2` corr `+0.919`, `G1` corr `+0.826`), reprobaciones previas (`failures` `-0.393`), aspiración a educación superior (`higher`, V de Cramér `0.3372`), escuela (`school`, `0.3028`), tiempo de estudio (`studytime` `+0.250`), ausencias (`absences`) y consumo de alcohol (`Dalc`/`Walc`).
2. **Datos históricos requeridos:** 32 variables académicas, familiares y conductuales previas al cierre más `G3` solo para derivar `nivel_rendimiento` en entrenamiento (nunca como entrada).
3. **Algoritmos y selección:** Entre 5 algoritmos ajustados con `GridSearchCV`, el **Árbol de Decisión (`max_depth=4`, `min_samples_leaf=12`)** obtuvo la mejor combinación de `Recall(Bajo) = 0.75`, `F1-macro = 0.7827`, `Accuracy = 0.80` y menor costo pedagógico (`30.0`), con `HistGradientBoosting` (`Accuracy = 0.8308`, `ROC-AUC = 0.9310`) como alternativa principal cuando se prioriza exactitud global.
4. **Métricas de evaluación:** `Accuracy`, `Precision/Recall/F1-macro`, `Recall` por clase (priorizando `Bajo`), matriz de confusión, `ROC-AUC OvR`, `PR-AUC (Bajo)`, `Brier score`, costo pedagógico y brechas de equidad por subgrupo.
5. **Aplicación productiva:** `Pipeline` completo persistido con `joblib` ([models/best_model.joblib](models/best_model.joblib)), servido en Streamlit ([app.py](app.py)) con predicción individual y por lotes, detección automática de *data drift*, logs sin PII, empaquetado en `Dockerfile` y CI en GitHub Actions.

---

## 8. Esquemas, diagramas y evidencias de la arquitectura

```mermaid
flowchart TB
    subgraph Datos["1. Capa de Datos"]
        CSV1["student/student-por.csv (649)"]
        CSV2["student/student-mat.csv (395)"]
        HOLDOUT["data/processed/test_holdout.csv (130)"]
    end

    subgraph Nucleo["2. Núcleo ML (src/)"]
        CFG["src/config.py\nUmbrales y Go/No-Go"]
        PREP["src/data_prep.py\nFeatureEngineer + ColumnTransformer"]
        EDA["src/eda.py\nOutliers + Chi2 + Gráficos 01-04"]
        TRN["src/train.py\nGridSearchCV + 5 modelos + Fairness + 05-08"]
        MON["src/monitoring.py\nDrift Z/TVD + Logs JSONL sin PII"]
        INF["src/inference.py\npredict_student / predict_batch"]
    end

    subgraph Artefactos["3. Artefactos y Versionado"]
        MOD["models/best_model.joblib\nmodels/model_metadata.json\nmodels/registry.json"]
        DRF["models/drift_baseline.json"]
        REP["reports/fairness_and_errors.json\nreports/evaluation_summary.json"]
    end

    subgraph Despliegue["4. Despliegue y Calidad"]
        APP["app.py (5 pestañas Streamlit)"]
        OPS["Dockerfile + .github/workflows/ci.yml"]
        TST["tests/ (28 pruebas pytest)"]
    end

    CSV1 --> PREP
    CSV2 --> TRN
    PREP --> EDA
    PREP --> TRN
    PREP --> HOLDOUT
    TRN --> MOD
    TRN --> DRF
    TRN --> REP
    MOD --> INF
    DRF --> MON
    INF --> MON
    INF --> APP
    MON --> APP
    HOLDOUT --> APP
    OPS --> APP
    TST --> PREP
    TST --> TRN
    TST --> INF
    TST --> MON
    TST --> APP
```

---

## 9. Orientación técnica implementada

| Variable guía (apartado 9.1) | Implementación en el proyecto | Tipo | Uso |
|---|---|---|---|
| `edad`, `asistencia`, `nota_parcial`, `horas_estudio` | `age`, `absences` (+ `absences_log`), `G1` y `G2` (+ `grade_avg`, `grade_trend`), `studytime` | Numérica / Derivada | Entrada |
| `participacion` y contexto | `activities`, `schoolsup`, `higher`, `failures`, `Dalc`/`Walc` (`total_alcohol`), `Medu`/`Fedu` (`parent_edu_avg`), etc. | Mixta | Entrada |
| `nota_tareas`, `tareas_entregadas` | Sin columnas dedicadas en UCI; cubiertas parcialmente por `G1`, `G2` y `failures` | — | Limitación declarada |
| `nivel_rendimiento` | Derivada de `G3` (`Bajo < 10`, `Medio 10–13`, `Alto >= 14`) | Categórica | **Target (excluida de X)** |

---

## 10. Cumplimiento de recomendaciones y demostración en no vistos

Muestra real del modelo seleccionado (`Árbol de Decisión`) sobre registros del conjunto de prueba ([reports/unseen_predictions_demo.csv](reports/unseen_predictions_demo.csv)):

| ID Test | `G1` | `G2` | `absences` | `failures` | `studytime` | Real | Predicho | Acierto | `P(Bajo)` | `P(Medio)` | `P(Alto)` |
|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| 219 | 8 | 9 | 14 | 1 | 3 | Bajo | **Bajo** | Sí | 0.6893 | 0.3107 | 0.0000 |
| 370 | 8 | 8 | 2 | 2 | 2 | Bajo | **Bajo** | Sí | 0.9750 | 0.0250 | 0.0000 |
| 502 | 10 | 8 | 2 | 1 | 4 | Bajo | **Bajo** | Sí | 0.8647 | 0.1353 | 0.0000 |
| 81 | 10 | 9 | 2 | 0 | 3 | Bajo | Medio | No | 0.0334 | 0.8890 | 0.0776 |
| 33 | 13 | 12 | 0 | 0 | 2 | Medio | **Medio** | Sí | 0.0334 | 0.8890 | 0.0776 |
| 371 | 10 | 10 | 2 | 0 | 1 | Medio | **Medio** | Sí | 0.0334 | 0.8890 | 0.0776 |
| 334 | 14 | 15 | 0 | 0 | 3 | Alto | **Alto** | Sí | 0.0000 | 0.0000 | 1.0000 |
| 212 | 14 | 15 | 30 | 1 | 1 | Alto | **Alto** | Sí | 0.0000 | 0.0000 | 1.0000 |
| 198 | 14 | 15 | 8 | 0 | 2 | Alto | **Alto** | Sí | 0.0000 | 0.0000 | 1.0000 |

---

## 11. Etapas, despliegue, monitoreo, pruebas totales y retrospectiva CRISP-DM

### 11.1 Monitoreo, empaquetado y mantenimiento operativo

- **Detección de *data drift* ([src/monitoring.py](src/monitoring.py)):** Al entrenar se guarda la línea base estadística de `X_train` en [models/drift_baseline.json](models/drift_baseline.json). Cada lote evaluado en `app.py` compara desplazamientos estandarizados de media en variables numéricas (`|Δμ| / σ >= 0.5`) y Distancia de Variación Total (`TVD >= 0.20`) en categóricas, emitiendo estado `OK`, `WARNING` o `DRIFT_DETECTED`.
- **Registro de experimentos:** Cada ejecución de `train_and_evaluate()` registra hash SHA-256 del dataset, hiperparámetros, métricas y dictamen Go/No-Go en [models/registry.json](models/registry.json).
- **Empaquetado e integración continua:** [Dockerfile](Dockerfile) construye la imagen lista para servir `app.py` en el puerto `8501`, y [.github/workflows/ci.yml](.github/workflows/ci.yml) ejecuta `pytest -v` ante cada *push* o *pull request*.
- **Política de reentrenamiento:** Reentrenar al cierre de cada periodo académico al consolidarse nuevas notas `G3`, o de forma extraordinaria si el monitor reporta `DRIFT_DETECTED` o cae el *Recall(Bajo)* por debajo de `0.75`.

### 11.2 Pruebas totales implementadas (`pytest`, 28 pruebas)

| Archivo | Cobertura |
|---|---|
| [tests/test_data_prep.py](tests/test_data_prep.py) | Carga de ambos CSV, fronteras de `G3`, rechazo de valores inválidos, ausencia estricta de `G3`/`nivel_rendimiento` en `X`, split estratificado disjunto e imputación/categorías desconocidas. |
| [tests/test_training.py](tests/test_training.py) | EDA ampliada (outliers, Chi-cuadrado, `student-mat.csv`), entrenamiento y tuning de los 5 modelos, métricas ROC/PR/Brier/costo, equidad, `registry.json`, `drift_baseline.json` y reproducibilidad de `best_model.joblib`. |
| [tests/test_inference.py](tests/test_inference.py) | Eliminación de columnas de fuga en inferencia, predicción sobre registros no vistos, perfiles de riesgo/alto, valores faltantes y puntuación por lotes. |
| [tests/test_monitoring_and_fairness.py](tests/test_monitoring_and_fairness.py) | `AcademicFeatureEngineer` con y sin `G1`/`G2`, detección de *drift* en lote normal vs alterado, logs JSONL sin PII y estructura de `fairness_and_errors.json`. |
| [tests/test_app.py](tests/test_app.py) | Perfiles de ejemplo y ejecución completa de `app.main()` cubriendo las 5 pestañas, 8 gráficos, lote *holdout*, *drift*, formulario y logging. |

### 11.3 Matriz de cierre CRISP-DM y retrospectiva

| Fase CRISP-DM | Estado final | Evidencia principal | Lección aprendida / Próxima evolución |
|---|---|---|---|
| 1. Comprensión del negocio | **Implementada** | `SUCCESS_CRITERIA`, matriz de costos 5:1, reglas éticas | Ajustar pesos de costo junto a coordinación académica real. |
| 2. Comprensión de datos | **Implementada** | `eda_summary.json` (outliers, $\chi^2$, V de Cramér, subgrupos, Mat + Por) | Incorporar asistencia diaria y entregas parciales de tareas si la institución las registra. |
| 3. Preparación de datos | **Implementada** | `AcademicFeatureEngineer`, `ColumnTransformer`, anti-leakage | La transformación `absences_log` y `grade_avg`/`grade_trend` mejoró el *Recall* de los modelos basados en árboles y ensambles. |
| 4. Modelado | **Implementada** | `GridSearchCV` en 5 algoritmos (`HistGB` incluido), `registry.json` | El tuning orientado a riesgo elevó `Recall(Bajo)` de `0.70` a `0.75` con un árbol interpretable. |
| 5. Evaluación | **Implementada** | ROC/PR, Brier, `fairness_and_errors.json`, análisis de FN, Go/No-Go | La auditoría de equidad reveló la brecha en `sex` (`M=0.50` vs `F=0.92`) concentrada en casos borde `G2=9–10`. |
| 6. Despliegue | **Implementada (local/contenedor)** | `app.py` (5 pestañas), `monitoring.py`, `Dockerfile`, CI | Agregar autenticación institucional por roles (docente/directivo) si se expone en red pública. |

### Comandos de ejecución y verificación

```powershell
.venv\Scripts\python.exe run_pipeline.py
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe -m streamlit run app.py
```
