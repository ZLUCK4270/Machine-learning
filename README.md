# Sistema Predictivo de Rendimiento Académico con Machine Learning (CRISP-DM)

Aplicación supervisada de Machine Learning en Python y Scikit-learn para predecir el nivel de rendimiento académico (**Bajo**, **Medio**, **Alto**) de estudiantes, diseñada bajo las 6 fases de la metodología **CRISP-DM**.

> **Documentación integral por apartados y cumplimiento CRISP-DM:** Consulta [DOCUMENTACION_COMPLETA.md](DOCUMENTACION_COMPLETA.md) para ver los 11 apartados del trabajo final, auditoría de equidad (*fairness*), análisis de errores, monitoreo de *data drift*, retrospectiva CRISP-DM y diagramas.

---

## Cómo funciona en general

```mermaid
flowchart LR
    A["Datos históricos\n(student-por.csv, 649 reg.)"] --> B["Construcción del target\nG3 -> Bajo / Medio / Alto\n(Excluye G3 de X)"]
    B --> C["División estratificada\n80% Train (519) / 20% Test (130)"]
    C --> D["Feature Engineering + Preprocesamiento\nAcademicFeatureEngineer + ColumnTransformer"]
    D --> E["GridSearchCV (5-fold CV)\nLogReg, Árbol, RF, HistGB, KNN"]
    E --> F["Evaluación + Fairness + Go/No-Go\nÁrbol de Decisión (Recall Bajo=0.75)"]
    F --> G["Persistencia & Registro\nbest_model.joblib + registry.json + drift_baseline.json"]
    G --> H["App Streamlit (app.py) + Docker/CI\npipeline.predict(), drift y logs JSONL sin PII"]
```

## Estructura del proyecto

| Ruta | Propósito |
|---|---|
| [src/config.py](src/config.py) | Rutas, umbrales (`Bajo <= 9`, `Medio 10-13`, `Alto >= 14`), criterios Go/No-Go y atributos sensibles. |
| [src/data_prep.py](src/data_prep.py) | Carga, auditoría, bloqueo de fuga (`G3`), `AcademicFeatureEngineer` y `ColumnTransformer`. |
| [src/eda.py](src/eda.py) | EDA reproducible (`reports/eda_summary.json`): outliers IQR, pruebas Chi-cuadrado, subgrupos, espejo `student-mat.csv` y gráficos `01`–`04`. |
| [src/train.py](src/train.py) | `GridSearchCV` sobre 5 clasificadores, ROC/PR/Brier, auditoría de equidad (`fairness_and_errors.json`), `registry.json`, `drift_baseline.json` y gráficos `05`–`08`. |
| [src/monitoring.py](src/monitoring.py) | Detección de *data drift* por lotes (Z-shift / TVD) y registro de telemetría JSONL sin PII. |
| [src/inference.py](src/inference.py) | Carga de `best_model.joblib`, inferencia individual/lote, logging opcional y guía pedagógica no punitiva. |
| [app.py](app.py) | Interfaz web Streamlit con 5 pestañas (Individual, Lotes + Drift, Modelos + ROC/PR, EDA, Equidad y Monitoreo). |
| [Dockerfile](Dockerfile) / [ci.yml](.github/workflows/ci.yml) | Empaquetado reproducible en contenedor y ejecución automática de `pytest -v`. |
| [tests/](tests/) | Suite de 28 pruebas automatizadas (`pytest`). |

## Inicio rápido

```powershell
# 1. Activar entorno virtual local (ya creado en .venv)
.venv\Scripts\Activate.ps1

# 2. (Opcional) Re-ejecutar EDA + GridSearchCV + auditoría completa
.venv\Scripts\python.exe run_pipeline.py

# 3. Ejecutar todas las pruebas
.venv\Scripts\python.exe -m pytest -v

# 4. Iniciar la aplicación Streamlit
.venv\Scripts\python.exe -m streamlit run app.py
```

## Resultados principales (conjunto de prueba no visto, n=130)

| Modelo (ajustado con `GridSearchCV`) | Accuracy | F1-macro | Recall clase Bajo | ROC-AUC (OvR) | PR-AUC (Bajo) | Brier (Bajo) | Costo Pedagógico | Seleccionado |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Árbol de Decisión** (`max_depth=4, leaf=12`) | **0.8000** | **0.7827** | **0.7500** | 0.8915 | 0.7794 | 0.0637 | **30.0** | Sí |
| **HistGradientBoosting** (`lr=0.05, depth=3`) | **0.8308** | **0.8062** | 0.7000 | **0.9310** | **0.8207** | **0.0628** | 35.0 | No |
| **Random Forest** (`depth=None, leaf=4`) | 0.8154 | 0.7885 | 0.7000 | 0.9176 | 0.8111 | 0.0633 | 36.0 | No |
| **Regresión Logística** (`C=2.0`) | 0.8000 | 0.7768 | 0.7000 | 0.9186 | 0.8007 | 0.0754 | 36.0 | No |
| **K-Nearest Neighbors (KNN)** (`k=9, distance`) | 0.7077 | 0.5935 | 0.2000 | 0.8298 | 0.7000 | 0.0874 | 81.0 | No |

> **Dictamen Go/No-Go:** **`CONDITIONAL_GO`** — El modelo seleccionado (**Árbol de Decisión**) aprueba los 3 umbrales de desempeño (`Recall(Bajo)=0.75 >= 0.75`, `F1-macro=0.7827 >= 0.75`, `Accuracy=0.80 >= 0.75`) con el menor costo pedagógico (`30.0`), pero la auditoría de equidad detectó una brecha en `sex` (`F=0.9167` vs `M=0.5000`), por lo que se recomienda uso con monitoreo activo sobre estudiantes varones en valores límite.
