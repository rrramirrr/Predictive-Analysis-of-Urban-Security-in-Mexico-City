# Análisis Predictivo de Seguridad Urbana — Ciudad de México

> Sistema de predicción espacio-temporal de delitos (robos a transeúnte, secuestros y homicidios) desarrollado en colaboración con **Thales** y la **Fiscalía General de Justicia de la CDMX**.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![Prophet](https://img.shields.io/badge/TimeSeries-Prophet-green)

---

## Equipo

| Nombre | Matrícula |
|---|---|
| Ramir Santiago Alcocer Pineda | A01664841 |
| Daniel Sánchez Cataño | A01663268 |
| Jorge Pablo Quiroga Torres | A01658926 |
| Arturo Guadarrama Valderrama | A01663383 |
| Ingrid Aylin Mayorga Díaz | A01664529 |

**Institución:** Tecnológico de Monterrey  
**Patrocinador:** Thales Group

---

## Descripción del Proyecto

Este proyecto aplica ciencia de datos y aprendizaje automático para anticipar dónde y cuándo ocurrirán delitos en la Ciudad de México. A partir de más de **2 millones de registros históricos** de la Fiscalía General de Justicia (2016–2025), se construyó un pipeline completo que va desde la exploración inicial de los datos hasta un **dashboard interactivo** con predicciones a 3 días de horizonte.

El trabajo se desarrolló en tres etapas principales:

1. **EDA** — Análisis exploratorio para entender la distribución espacial y temporal del delito
2. **Clustering** — Agrupamiento geoespacial de zonas según su perfil de riesgo y vida nocturna
3. **Predicción** — Modelos Prophet + XGBoost que estiman la probabilidad de delito por celda hexagonal H3

---

## Preguntas de Investigación

1. ¿Existe una correlación significativa entre la densidad de bares y establecimientos nocturnos con la incidencia de robos a transeúnte en la CDMX?
2. ¿Los delitos se concentran en franjas horarias específicas (madrugada, fines de semana) y zonas geográficas determinadas?
3. ¿Es posible anticipar qué celdas geográficas (≈1 km²) tendrán mayor riesgo delictivo en un horizonte de 3 días?
4. ¿Qué variables contextuales (densidad nocturna, clusters urbanos, historial reciente) aportan mayor poder predictivo?

---

## Hipótesis

> **"Los delitos de robo a transeúnte tienen mayor concentración en zonas con alta densidad de bares y establecimientos nocturnos en la CDMX, particularmente entre las 00:00 y las 06:00 horas en fines de semana."**

**Hipótesis predictiva:**

> **"El riesgo de robo, secuestro y homicidio en la CDMX puede anticiparse identificando las celdas geográficas (≈1 km²) con mayor probabilidad, usando patrones espacio-temporales, clusters contextuales y la relación entre densidad de bares y actividad delictiva."**

---

## Objetivos

### Objetivo General
Desarrollar un sistema de predicción espacio-temporal del riesgo delictivo en la Ciudad de México que permita a las autoridades de seguridad pública anticipar y priorizar el despliegue de recursos preventivos.

### Objetivos Específicos
- Analizar los patrones temporales y geográficos de los delitos de robo a transeúnte (2016–2025)
- Identificar la correlación entre establecimientos nocturnos y la incidencia delictiva
- Construir un modelo de clustering geoespacial que tipifique zonas de la ciudad según su perfil de riesgo
- Entrenar modelos predictivos (Prophet y XGBoost) capaces de estimar el riesgo a nivel de celda hexagonal
- Desarrollar un dashboard interactivo accesible para tomadores de decisiones de seguridad pública

---

## Alcance

| Dimensión | Detalle |
|---|---|
| **Territorial** | Ciudad de México (16 alcaldías) |
| **Temporal** | 2016 – enero 2025 (histórico) + proyección a enero 2026 |
| **Tipos de delito** | Robo a transeúnte, secuestro, homicidio doloso |
| **Granularidad espacial** | Celdas hexagonales H3 resolución 8 (≈0.74 km²) |
| **Horizonte de predicción** | 3 días |
| **Usuarios objetivo** | Autoridades de seguridad pública (SSC, FGJ-CDMX) |

---

## Fuentes de Datos

| Fuente | Descripción | Registros |
|---|---|---|
| **FGJ-CDMX** | Carpetas de investigación 2016–2025 | >2,098,743 |
| **DENUE (INEGI)** | Establecimientos nocturnos vía API REST (clase 7224) | ~1,098 bares |
| **SSC-CDMX** | Cartografía de 847 cuadrantes policiales | GeoJSON |
| **Twitter/X** | Tweets sobre seguridad CDMX (oct 2025) | 300 posts |

---

## Estructura del Repositorio

```
AnalisisPredictivo/
│
├── README.md                          # Este archivo
├── REPORTE_TECNICO.md                 # Documentación técnica completa
├── .gitignore
│
├── EDA_Robos_Transuentes.ipynb        # Análisis Exploratorio de Datos
│
├── Evidencia1_Clustering/             # Etapa 2: Clustering Geoespacial
│   ├── Evidencia_1_Clustering.ipynb   # Notebook principal
│   ├── functionsClustering.py         # Librería de funciones reutilizables
│   ├── data/                          # Datos de entrada (GeoJSONs, CSVs)
│   │   └── gdf/                       # Capas geoespaciales (cuadrantes, bares)
│   └── results/
│       └── geo_clustering/            # Gráficas de evaluación del clustering
│
├── Evidencia1_Predicciones/           # Etapa 3: Modelos Predictivos
│   ├── Evidencia3_SeriePredictiva.ipynb      # Feature engineering + Prophet
│   ├── Evidencia3_SeriePredictiva_p2.ipynb   # Entrenamiento XGBoost + evaluación
│   ├── myUtils.py                            # Utilidades: preprocesamiento, métricas, viz
│   └── data/                                 # Datasets procesados
│
└── RetoThales/                        # Etapa 4: Dashboard interactivo
    ├── app_streamlit.py               # Aplicación Streamlit (dashboard completo)
    ├── data_reducido.csv              # Dataset limpio (149,451 registros × 16 cols)
    ├── df_points.csv                  # Robos dentro de radio 500m de bares (688 puntos)
    ├── EDA_Robos_Transuentes.ipynb    # Versión local del EDA
    ├── icons/                         # Logos e imágenes del dashboard
    └── RetoThales/                    # Datos y artefactos del modelo
        ├── cuadrantes.geojson         # 847 cuadrantes policiales SSC
        ├── limite-de-las-alcaldas.json # 16 alcaldías CDMX
        ├── zonas_bares.geojson        # 9 zonas de alta concentración nocturna
        ├── colonias-cdmx.json         # Colonias CDMX (GeoJSON)
        └── data/
            ├── geo_kmeans_final_centroids.csv   # Centroides K-Means (12 clusters)
            ├── geo_kmeans_final_model.joblib    # Modelo K-Means serializado
            ├── delitos_cdmx_train_test_full.csv # Dataset final con features (43 MB)
            ├── x_seguridad_cdmx_colecta_*.csv   # Tweets seguridad CDMX
            └── xgboost/
                ├── xgb_model_booster.joblib     # Modelo XGBoost entrenado
                ├── scores_xgb_all.csv           # ⚠️ Gitignored (~1.1 GB)
                ├── cell_coordinates.csv         # Coordenadas 134K celdas H3
                ├── cell_h3_centroids.csv        # Centroides hexagonales H3
                ├── cell_clusters.csv            # Mapeo celda → cluster
                ├── delitos_historicos.csv       # Histórico para visualización
                └── readme.txt                   # Documentación de artefactos
```

> **Nota:** Los archivos marcados con ⚠️ están excluidos del repositorio por tamaño (>100 MB). Ver sección [Datos no incluidos](#datos-no-incluidos).

---

## Metodología

### Etapa 1 — EDA (`EDA_Robos_Transuentes.ipynb`)

Pipeline de 5 pasos:

1. **Data Quality Assessment** — Manejo de nulos, homogenización de texto, conversión de tipos
2. **Integración de fuentes** — FGJ-CDMX + DENUE (API INEGI) + cartografía SSC
3. **Feature Engineering temporal** — `hora`, `dia_semana`, `noche_00_06`, `noche_finde_00_06`, codificación cíclica sin/cos
4. **Análisis espacial** — Distribución por alcaldía, colonia y cuadrante; correlación con densidad de bares
5. **Visualización** — Mapas Folium, heatmaps día-hora, series temporales

### Etapa 2 — Clustering (`Evidencia1_Clustering/`)

- **Proyección métrica** — Coordenadas WGS84 → AEQD en metros (distancias euclidianas válidas para K-Means)
- **Feature Engineering espacial** — `densidad_delictiva_1km` (BallTree Haversine), `n_bares_1km`, `indice_riesgo`, `distancia_bar_cercano_m`
- **Selección de K** — Score compuesto: Silhouette (40%) + ARI bootstrap (40%) + Calinski-Harabász (15%) + Davies-Bouldin (5%)
- **Resultado** — 12 clusters que tipifican zonas de CDMX por su perfil delictivo-nocturno

### Etapa 3 — Predicción (`Evidencia1_Predicciones/`)

- **Discretización H3 r=8** — Malla de celdas hexagonales de ~0.74 km², ~1,200 celdas activas
- **Prophet** — Series diarias por cluster+categoría; downscaling a nivel celda con pesos históricos
- **XGBoost** — Clasificador binario (¿habrá delito en 3 días?) con features espacio-temporales + cluster
- **Score combinado** — Fusión de ambos modelos para mayor robustez
- **Métricas** — Hit@k, Macro-F1, AUC-ROC, MAE

### Etapa 4 — Dashboard (`RetoThales/`)

Aplicación Streamlit con 5 páginas:

| Página | Contenido | Acceso |
|---|---|---|
| Monitoreo | KPIs, mapa Folium, heatmap día-hora, top alcaldías | Usuario + Admin |
| Análisis Temporal | Series de tiempo, tendencias, estacionalidad | Usuario + Admin |
| Zonificación | Mapa de clusters K-Means interactivo | Usuario + Admin |
| Análisis de Bares | Validación hipótesis, factor de riesgo por zona | Usuario + Admin |
| Predicciones | Mapa de riesgo XGBoost, hotspots, proyección 2026 | **Solo Admin** |

---

## Stack Tecnológico

```
Datos y procesamiento      pandas · numpy · scipy
Geoespacial                geopandas · folium · h3 · pyproj · pygeohash · shapely
Machine Learning           scikit-learn · xgboost
Series de tiempo           prophet · statsmodels (SARIMAX)
Visualización              matplotlib · seaborn · altair · pydeck
Dashboard                  streamlit · streamlit-folium
Persistencia               joblib · scipy.sparse
```

---

## Instalación y Ejecución

### Requisitos
- Python 3.10+
- ~8 GB de RAM (para datasets completos)

### Setup

```bash
# 1. Clonar el repositorio
git clone https://github.com/<tu-usuario>/AnalisisPredictivo.git
cd AnalisisPredictivo

# 2. Crear entorno virtual
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# 3. Instalar dependencias del dashboard
pip install streamlit pandas numpy geopandas folium streamlit-folium \
            altair pydeck shapely scikit-learn xgboost prophet joblib h3

# 4. Correr el dashboard
cd RetoThales
streamlit run app_streamlit.py
```

> **Importante:** Antes de correr, actualiza las rutas en `app_streamlit.py` líneas 29–37.  
> Cambia `C:/Users/dansa/OneDrive/Documentos/tec/RetoThales` por la ruta local del proyecto.

### Notebooks

Cada notebook puede correrse de forma independiente en Jupyter o Google Colab:

```bash
pip install jupyter
jupyter notebook
```

---

## Datos no incluidos

Los siguientes archivos **no están en el repositorio** por superar el límite de GitHub (100 MB). Deben descargarse o generarse por separado:

| Archivo | Tamaño | Cómo obtenerlo |
|---|---|---|
| `carpetasFGJ_acumulado_2025_01.csv` | ~534 MB | [Portal FGJ-CDMX](https://datos.cdmx.gob.mx/dataset/carpetas-de-investigacion-pgj-cdmx) |
| `carpetasFGJ_reducido_50.csv` | ~267 MB | Generado con el 50% del archivo anterior |
| `scores_xgb_all.csv` | ~1.1 GB | Generado ejecutando `Evidencia3_SeriePredictiva_p2.ipynb` |
| `feat_temp_serie_*.joblib` | ~212 MB | Generado ejecutando `Evidencia3_SeriePredictiva.ipynb` |

---

## Resultados Principales

- Se confirmó la hipótesis: los robos en madrugada de fin de semana se concentran **5–8x más** en zonas con alta densidad de bares que en el resto de la ciudad
- El modelo XGBoost alcanza un **AUC-ROC macro > 0.80** en datos de test (2024)
- Los 12 clusters K-Means son estables temporalmente (ARI bootstrap > 0.85)
- La proyección Prophet para 2025–2026 muestra estacionalidad consistente con años previos

---

## Aportaciones a la Sociedad

1. **Autoridades de seguridad** — Mapa de riesgo actualizable a 3 días para despliegue preventivo
2. **Ciudadanos** — Información sobre zonas y horarios de mayor riesgo
3. **Política pública** — Evidencia cuantitativa para regular establecimientos nocturnos y evaluar intervenciones
4. **Academia** — Pipeline reproducible que integra datos judiciales, económicos y cartográficos

---

## Licencia

Este proyecto fue desarrollado con fines académicos en el Tecnológico de Monterrey. Los datos utilizados son públicos (FGJ-CDMX, INEGI-DENUE). El código es de libre uso con atribución.

---

## Referencia Técnica

Para una explicación detallada de cada etapa, métricas, decisiones de diseño y glosario, consulta [`REPORTE_TECNICO.md`](./REPORTE_TECNICO.md).
