# app_streamlit.py
# Dashboard de Robos a Transeúnte CDMX - Versión 7
# Login (admin/user) -> Monitoreo -> Análisis Temporal -> Zonificación -> Análisis de Bares -> Predicciones (solo admin)

import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import geopandas as gpd
from datetime import datetime, timedelta
import folium
from streamlit_folium import st_folium
from folium.features import GeoJsonTooltip
from folium.plugins import MarkerCluster
import pydeck as pdk
from shapely.geometry import Point, Polygon, MultiPolygon
import base64
import os
from math import radians, cos, sin, asin, sqrt

# CONFIG GLOBAL
st.set_page_config(
    page_title="Dashboard de Robos a Transeúntes – CDMX",
    layout="wide",
    initial_sidebar_state="expanded"
)

# RUTAS DE ARCHIVOS
BASE_PATH = "C:/Users/dansa/OneDrive/Documentos/tec/RetoThales"
DATA_PATH = f"{BASE_PATH}/data_reducido.csv"
ZONAS_PATH = f"{BASE_PATH}/RetoThales/zonas_bares.geojson"
ALCALDIAS_PATH = f"{BASE_PATH}/RetoThales/limite-de-las-alcaldas.json"
COLONIAS_PATH = f"{BASE_PATH}/RetoThales/catlogo-de-colonias.json"
CUADRANTES_PATH = f"{BASE_PATH}/RetoThales/cuadrantes.geojson"
CLUSTERING_DATA_PATH = f"{BASE_PATH}/RetoThales/data/delitos_cdmx_train_test_full.csv"
CENTROIDS_PATH = f"{BASE_PATH}/RetoThales/data/geo_kmeans_final_centroids.csv"
PROFILE_IMG_PATH = f"{BASE_PATH}/icons/blank-profile-picture-973460_1280.webp"

# SISTEMA DE USUARIOS
USERS = {
    "admin": {"password": "123", "role": "admin", "name": "Administrador"},
    "user": {"password": "123", "role": "user", "name": "Usuario"},
}

alt.data_transformers.disable_max_rows()

# PALETA DE COLORES
custom_colors = [
    "#E9F0FB", "#C3D4F4", "#9CB8ED", "#759DE6", "#4E81DF",
    "#2865D7", "#2053B1", "#1A438D", "#122F63", "#0B1C3C", "#040A16",
]

macro_colors = {
    "robos_viales":     "#1A438D",
    "robos_transporte": "#4E81DF",
    "otros":            "#9CB8ED",
}

# Colores distintivos para clusters 
CLUSTER_COLORS = [
    "#1A438D",  # Azul oscuro
    "#E4572E",  # Rojo/naranja
    "#2A9D8F",  # Verde azulado
    "#F4A261",  # Naranja
    "#9B59B6",  # Púrpura
    "#E91E63",  # Rosa
    "#00BCD4",  # Cyan
    "#8BC34A",  # Verde claro
    "#FF9800",  # Naranja brillante
    "#607D8B",  # Gris azulado
]



# Nombres de centroides para Análisis de Bares
CENTROID_NOMBRES = {
    0: "Zona 1",
    1: "Zona 2",
    2: "Zona 3",
    3: "Zona 4",
    4: "Zona 5",
    5: "Zona 6",
    6: "Zona 7",
    7: "Zona 8",
    8: "Zona 9",
    9: "Zona 10",
    10: "Zona 11",
    11: "Zona 12"
}

CENTROID_NOMBRES_LONG = {
    0: "Zona 1 (Santa Lucía)",
    1: "Zona 2 (Centro Histórico)",
    2: "Zona 3 (Cruce Av. Ermita - Av. de las Torres)",
    3: "Zona 4 (Coyoacán - Ciudad Jardín)",
    4: "Zona 5 (Gustavo A. - Santa Isabel)",
    5: "Zona 6 (Xochimilco - Santiago Tepetl.)",
    6: "Zona 7 (Calz. Ignacio Zaragoza - Autódromo Hnos. Rodríguez)",
    7: "Zona 8 (Av. San Antonio Abad - Av. Patriotismo)",
    8: "Zona 9 (Tláhuac - Los Reyes)",
    9: "Zona 10 (Azcapotzalco - Parque Bicentenario)",
    10: "Zona 11 (Carr. Picacho Ajusco - Jardines del Ajusco)",
    11: "Zona 12 (Iztapalapa - Utopía Libertad)"
}


# LOGIN: ESTADO DE SESIÓN
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "role" not in st.session_state:
    st.session_state.role = ""

# CARGA DE DATOS
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df["hora"] = pd.to_numeric(df["hora"], errors="coerce")
    
    if "anio_hecho" in df.columns:
        df["anio"] = pd.to_numeric(df["anio_hecho"], errors="coerce")
    elif "anio" not in df.columns and "anio_mes" in df.columns:
        df["anio"] = pd.to_datetime(df["anio_mes"].astype(str), format="%Y-%m", errors="coerce").dt.year
    
    if "alcaldia_hecho" in df.columns and "alcaldia" not in df.columns:
        df["alcaldia"] = df["alcaldia_hecho"]
    
    # Detectar si tiene violencia basado en el nombre del delito
    if "delito" in df.columns:
        df["con_violencia"] = df["delito"].str.upper().str.contains("CON VIOLENCIA", na=False)
    
    return df

@st.cache_data
def load_zonas():
    gdf = gpd.read_file(ZONAS_PATH).to_crs(4326)
    if "ZONA" not in gdf.columns:
        raise KeyError("La columna 'ZONA' no se encontró en el GeoJSON de zonas.")
    return gdf

@st.cache_data
def load_alcaldias():
    gdf = gpd.read_file(ALCALDIAS_PATH).to_crs(4326)
    return gdf

@st.cache_data
def load_colonias():
    try:
        gdf = gpd.read_file(COLONIAS_PATH).to_crs(4326)
        return gdf
    except:
        return None

@st.cache_data
def load_cuadrantes():
    try:
        gdf = gpd.read_file(CUADRANTES_PATH).to_crs(4326)
        return gdf
    except:
        return None

@st.cache_data
def load_geodelitos():
    df = load_data().copy()
    lat_candidates = ["latitud", "Latitud", "LATITUD", "lat", "latitude"]
    lon_candidates = ["longitud", "Longitud", "LONGITUD", "lon", "lng", "longitude"]
    lat_col = next((c for c in lat_candidates if c in df.columns), None)
    lon_col = next((c for c in lon_candidates if c in df.columns), None)
    if lat_col is None or lon_col is None:
        raise KeyError("No se encontraron columnas de latitud/longitud.")
    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
    df_geo = df.dropna(subset=[lat_col, lon_col]).copy()
    gdf = gpd.GeoDataFrame(df_geo, geometry=gpd.points_from_xy(df_geo[lon_col], df_geo[lat_col]), crs=4326)
    return gdf, lat_col, lon_col

# CARGA DE DATOS - CLUSTERING
@st.cache_data
def load_delitos_clustering():
    """Carga el dataset de delitos con cluster_id para la página de clustering."""
    try:
        df = pd.read_csv(CLUSTERING_DATA_PATH, low_memory=False)
        # Preparar fechas
        for col in ['fecha_hecho', 'fecha_inicio']:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        if 'fecha_hecho' in df.columns and 'fecha_inicio' in df.columns:
            df['fecha_final'] = df['fecha_hecho'].combine_first(df['fecha_inicio'])
        elif 'fecha_hecho' in df.columns:
            df['fecha_final'] = df['fecha_hecho']
        elif 'fecha_inicio' in df.columns:
            df['fecha_final'] = df['fecha_inicio']
        else:
            df['fecha_final'] = pd.NaT
        
        df['year'] = df['fecha_final'].dt.year
        
        # Tipos numéricos
        if 'cluster_id' in df.columns:
            df['cluster_id'] = pd.to_numeric(df['cluster_id'], errors='coerce').astype('Int64')
        if 'hora' in df.columns:
            df['hora'] = pd.to_numeric(df['hora'], errors='coerce')
        for c in ['latitud', 'longitud', 'n_bares_1km', 'densidad_delitos_km2', 'indice_riesgo']:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        return df
    except Exception as e:
        return None

@st.cache_data
def load_centroids_clustering():
    """Carga los centroides del clustering K-Means."""
    try:
        df = pd.read_csv(CENTROIDS_PATH)
        # Renombrar columnas si vienen como col_0, col_1, etc.
        if all(c in df.columns for c in ['col_0','col_1','col_2','col_3','col_4','col_5','col_6']):
            rename_map = {
                'col_0':'densidad_delictiva',
                'col_1':'densidad_bares',
                'col_2':'indice_riesgo',
                'col_3':'noche_finde_00_06',
                'col_4':'x_m',
                'col_5':'y_m',
                'col_6':'ratio_extra'
            }
            df = df.rename(columns=rename_map)
        if 'cluster_id' in df.columns:
            df['cluster_id'] = pd.to_numeric(df['cluster_id'], errors='coerce').astype('Int64')
        return df
    except Exception as e:
        return None
@st.cache_data(ttl=3600)  # Cache por 1 hora
def load_prediction_scores():
    """
    Carga los scores de predicción XGBoost.
    OPTIMIZACIÓN: Se cachea para evitar recargar el CSV cada vez.
    """
    XGBOOST_PATH = "C:/Users/dansa/OneDrive/Documentos/tec/RetoThales/RetoThales/data/xgboost"
    try:
        df = pd.read_csv(f"{XGBOOST_PATH}/scores_xgb_all.csv")
        # Convertir ds a datetime
        df['ds'] = pd.to_datetime(df['ds'], errors='coerce')
        # Filtrar scores válidos (0-1)
        df = df[(df['score_xgb'] >= 0) & (df['score_xgb'] <= 1)].copy()
        return df
    except Exception as e:
        st.error(f"Error al cargar scores: {e}")
        return None

@st.cache_data(ttl=3600)  # Cache por 1 hora
def load_cell_coordinates():
    """
    Carga las coordenadas de las celdas.
    OPTIMIZACIÓN: Se cachea para evitar recargar el CSV cada vez.
    """
    XGBOOST_PATH = "C:/Users/dansa/OneDrive/Documentos/tec/RetoThales/RetoThales/data/xgboost"
    try:
        df = pd.read_csv(f"{XGBOOST_PATH}/cell_coordinates.csv")
        df['cell_id'] = df['cell_id'].astype(str).str.strip()
        # Eliminar duplicados
        df = df.drop_duplicates(subset=['cell_id'])
        return df
    except Exception as e:
        st.error(f"Error al cargar coordenadas: {e}")
        return None

@st.cache_data(ttl=600)  # Cache por 10 minutos
def merge_scores_with_coordinates(df_scores, df_coords):
    """
    Hace el merge de scores con coordenadas.
    OPTIMIZACIÓN: Se cachea para evitar repetir el merge costoso.
    """
    df_scores = df_scores.copy()
    df_scores['cell_id'] = df_scores['cell_id'].astype(str).str.strip()
    df_merged = df_scores.merge(
        df_coords[['cell_id', 'latitud', 'longitud']], 
        on='cell_id', 
        how='left'
    )
    return df_merged

@st.cache_data(ttl=600)  # Cache por 10 minutos
def get_temporal_aggregation(df_scores):
    """
    Calcula agregación temporal de scores.
    OPTIMIZACIÓN: Se cachea para evitar recalcular.
    """
    temporal_agg = df_scores.groupby('ds').agg({
        'score_xgb': ['mean', 'max', 'min', lambda x: x.quantile(0.95), lambda x: x.quantile(0.05)],
        'cell_id': 'count'
    }).reset_index()
    temporal_agg.columns = ['fecha', 'score_medio', 'score_max', 'score_min', 'percentil_95', 'percentil_05', 'n_predicciones']
    temporal_agg['score_max_vis'] = temporal_agg['percentil_95']
    temporal_agg['score_min_vis'] = temporal_agg['percentil_05']
    return temporal_agg

def detect_lat_lon_columns(df):
    lat_candidates = ["lat", "latitude", "latitud", "LATITUD", "y", "coord_y"]
    lon_candidates = ["lon", "lng", "longitude", "longitud", "LONGITUD", "x", "coord_x"]
    lat_col = next((c for c in lat_candidates if c in df.columns), None)
    lon_col = next((c for c in lon_candidates if c in df.columns), None)
    return lat_col, lon_col

# Cargar datos
data_raw = load_data()
gdf_zonas = load_zonas()
gdf_alcaldias = load_alcaldias()
gdf_colonias = load_colonias()
gdf_cuadrantes = load_cuadrantes()
gdf_delitos, lat_col_geo, lon_col_geo = load_geodelitos()
alcaldia_col = "alcaldia" if "alcaldia" in data_raw.columns else None

# FUNCIONES PARA HIPÓTESIS (ZONAS DE BARES)
def calcular_kpis_hipotesis(df, gdf_zonas, anio=None):
    """
    Calcula KPIs relacionados con la hipótesis de zonas de bares.
    IMPORTANTE: Asume que df ya está filtrado por noche y fin de semana.
    Retorna dict con métricas clave.
    """
    if gdf_zonas is None or len(gdf_zonas) == 0:
        return {
            "robos_en_zonas": 0,
            "total_noche_finde": 0,
            "pct_en_zonas": 0,
            "zona_max": "N/A",
            "robos_zona_max": 0,
            "factor_riesgo": 0,
            "densidad_zonas": 0,
            "densidad_resto": 0,
        }
    
    tmp = df.copy()
    
    # Filtrar por año si se especifica
    if anio is not None and "anio" in tmp.columns:
        tmp = tmp[tmp["anio"] == anio]
    
    # Ya NO filtramos por noche/finde porque df_work ya viene filtrado
    # Solo limpiamos coordenadas
    tmp["latitud"] = pd.to_numeric(tmp.get("latitud"), errors="coerce")
    tmp["longitud"] = pd.to_numeric(tmp.get("longitud"), errors="coerce")
    tmp_noche_finde = tmp.dropna(subset=["latitud", "longitud"]).copy()
    
    if len(tmp_noche_finde) == 0:
        return {
            "robos_en_zonas": 0,
            "total_noche_finde": 0,
            "pct_en_zonas": 0,
            "zona_max": "N/A",
            "robos_zona_max": 0,
            "factor_riesgo": 0,
            "densidad_zonas": 0,
            "densidad_resto": 0,
        }
    
    gdf_robos = gpd.GeoDataFrame(
        tmp_noche_finde,
        geometry=gpd.points_from_xy(tmp_noche_finde["longitud"], tmp_noche_finde["latitud"]),
        crs=4326
    )
    
    # Unir todas las zonas
    zonas_union = gdf_zonas.unary_union
    
    # Robos dentro de zonas
    robos_en_zonas = len(gdf_robos[gdf_robos.geometry.within(zonas_union)])
    total_noche_finde = len(tmp_noche_finde)
    pct_en_zonas = (robos_en_zonas / total_noche_finde * 100) if total_noche_finde > 0 else 0
    
    # Zona más peligrosa
    zona_max = "N/A"
    robos_zona_max = 0
    for _, zona in gdf_zonas.iterrows():
        robos_zona = len(gdf_robos[gdf_robos.geometry.within(zona.geometry)])
        if robos_zona > robos_zona_max:
            robos_zona_max = robos_zona
            zona_max = zona.get("ZONA", "Zona")
    
    # Factor de riesgo (densidad zonas vs resto)
    area_zonas_km2 = gdf_zonas.to_crs(32614).area.sum() / 1e6
    area_cdmx = 1485  # km² aproximado
    area_resto = area_cdmx - area_zonas_km2
    
    robos_fuera = total_noche_finde - robos_en_zonas
    
    densidad_zonas = robos_en_zonas / area_zonas_km2 if area_zonas_km2 > 0 else 0
    densidad_resto = robos_fuera / area_resto if area_resto > 0 else 0
    factor_riesgo = densidad_zonas / densidad_resto if densidad_resto > 0 else 0
    
    return {
        "robos_en_zonas": robos_en_zonas,
        "total_noche_finde": total_noche_finde,
        "pct_en_zonas": pct_en_zonas,
        "zona_max": zona_max,
        "robos_zona_max": robos_zona_max,
        "factor_riesgo": factor_riesgo,
        "densidad_zonas": densidad_zonas,
        "densidad_resto": densidad_resto,
    }

# FUNCIONES PARA KPIs
def calcular_kpis(df, anio, alcaldia_col=None):
    df_anio = df[df["anio"] == anio].copy()
    df_anio_anterior = df[df["anio"] == anio - 1].copy()
    
    total_robos = len(df_anio)
    total_robos_anterior = len(df_anio_anterior)
    cambio_pct = ((total_robos - total_robos_anterior) / total_robos_anterior * 100) if total_robos_anterior > 0 else 0
    
    df_anio["hora"] = pd.to_numeric(df_anio["hora"], errors="coerce")
    mask_madrugada_finde = df_anio["hora"].between(0, 6) & df_anio["dia_semana_num"].isin([4, 5, 6])
    pct_madrugada_finde = (mask_madrugada_finde.sum() / total_robos * 100) if total_robos > 0 else 0
    
    meses_unicos = df_anio["anio_mes"].nunique() if "anio_mes" in df_anio.columns else 12
    promedio_diario = total_robos / (meses_unicos * 30) if meses_unicos > 0 else 0
    
    alcaldia_max, alcaldia_max_count = "N/A", 0
    if alcaldia_col and alcaldia_col in df_anio.columns:
        df_alc = df_anio[~df_anio[alcaldia_col].str.upper().str.contains("INDETERMINADA", na=False)]
        if not df_alc.empty:
            top = df_alc[alcaldia_col].value_counts()
            alcaldia_max = top.index[0] if len(top) > 0 else "N/A"
            alcaldia_max_count = top.iloc[0] if len(top) > 0 else 0
    
    return {
        "total_robos": total_robos, "cambio_pct": cambio_pct,
        "pct_madrugada_finde": pct_madrugada_finde, "promedio_diario": promedio_diario,
        "alcaldia_max": alcaldia_max, "alcaldia_max_count": alcaldia_max_count, "anio": anio,
    }

def calcular_violencia(df, anio):
    """Calcula porcentaje de robos con y sin violencia."""
    df_anio = df[df["anio"] == anio].copy()
    if "con_violencia" not in df_anio.columns:
        return {"con_violencia": 50, "sin_violencia": 50}
    
    con = df_anio["con_violencia"].sum()
    sin = len(df_anio) - con
    total = con + sin
    return {
        "con_violencia": round(con / total * 100, 1) if total > 0 else 0,
        "sin_violencia": round(sin / total * 100, 1) if total > 0 else 0,
    }

def calcular_violencia_filtrada(df, anio, hora_min=0, hora_max=23, tipos_robo=None, dias=None):
    """Calcula porcentaje de robos con y sin violencia con filtros interactivos."""
    df_anio = df[df["anio"] == anio].copy()
    
    # Filtrar por hora
    df_anio["hora"] = pd.to_numeric(df_anio["hora"], errors="coerce")
    df_anio = df_anio[df_anio["hora"].between(hora_min, hora_max)]
    
    # Filtrar por tipo de robo
    if tipos_robo and "macro_delito" in df_anio.columns:
        df_anio = df_anio[df_anio["macro_delito"].isin(tipos_robo)]
    
    # Filtrar por días
    if dias and "dia_semana_num" in df_anio.columns:
        df_anio = df_anio[df_anio["dia_semana_num"].isin(dias)]
    
    if "con_violencia" not in df_anio.columns or len(df_anio) == 0:
        return {"con_violencia": 0, "sin_violencia": 0, "total": 0}
    
    con = df_anio["con_violencia"].sum()
    sin = len(df_anio) - con
    total = con + sin
    return {
        "con_violencia": round(con / total * 100, 1) if total > 0 else 0,
        "sin_violencia": round(sin / total * 100, 1) if total > 0 else 0,
        "total": total,
    }

def calcular_top_alcaldias(df, anio, alcaldia_col, n=5):
    if alcaldia_col is None or alcaldia_col not in df.columns:
        return [], []
    
    df_anio = df[df["anio"] == anio].copy()
    df_anio = df_anio[
    df_anio[alcaldia_col].notna()
    & ~df_anio[alcaldia_col].str.upper().str.contains("SIN DATO|INDETERMINADA")
]
    conteo = df_anio[alcaldia_col].value_counts()
    
    top_mas = conteo.head(n).reset_index()
    top_mas.columns = ["alcaldia", "count"]
    top_mas["rank"] = range(1, len(top_mas) + 1)
    
    bottom = conteo[conteo > 10].tail(n).reset_index()
    bottom.columns = ["alcaldia", "count"]
    bottom["rank"] = range(len(conteo) - len(bottom) + 1, len(conteo) + 1)
    
    def calc_tendencia(alc):
        df_alc = df_anio[df_anio[alcaldia_col] == alc]
        if "anio_mes" not in df_alc.columns or df_alc.empty:
            return "estable", "■"
        df_alc = df_alc.copy()
        df_alc["anio_mes_dt"] = pd.to_datetime(df_alc["anio_mes"], format="%Y-%m", errors="coerce")
        meses = sorted(df_alc["anio_mes_dt"].dropna().unique())
        if len(meses) < 4:
            return "estable", "■"
        rec = df_alc[df_alc["anio_mes_dt"].isin(meses[-2:])].shape[0]
        ant = df_alc[df_alc["anio_mes_dt"].isin(meses[-4:-2])].shape[0]
        if ant == 0:
            return "estable", "■"
        cambio = (rec - ant) / ant
        if cambio > 0.15: return "tendencia", "▲"
        elif cambio > 0.05: return "ligera", "▲"
        elif cambio < -0.15: return "baja", "▼"
        elif cambio < -0.05: return "ligera", "▼"
        return "estable", "■"
    
    for df_list in [top_mas, bottom]:
        df_list["tendencia_txt"], df_list["tendencia_icon"] = zip(*df_list["alcaldia"].apply(calc_tendencia)) if len(df_list) > 0 else ([], [])
    
    return top_mas.to_dict("records"), bottom.to_dict("records")

# COMPONENTE: HEADER CON SKYLINE Y LOGOS
def render_header(titulo, subtitulo=""):
    """Header reutilizable con skyline y logos para todas las páginas."""
    st.markdown(
        """
        <style>
        .header-container {
            position: relative;
            width: 100%;
            height: 120px;
            background: linear-gradient(135deg, #0a1628 0%, #1a3a5c 50%, #0d2137 100%);
            border-bottom: 2px solid #1F3B63;
            margin-bottom: 1rem;
            overflow: hidden;
        }
        .header-skyline {
            position: absolute;
            bottom: 0;
            left: 0;
            right: 0;
            height: 80px;
            background-image: url('icons/header_skyline.png');
            background-size: cover;
            background-position: center bottom;
            opacity: 0.3;
        }
        .header-content {
            position: relative;
            z-index: 2;
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.8rem 2rem;
            height: 100%;
        }
        .header-logo-left {
            flex: 0 0 auto;
        }
        .header-logo-left img {
            height: 45px;
        }
        .header-title-center {
            flex: 1;
            text-align: center;
        }
        .header-title-center h1 {
            color: #FFFFFF;
            font-size: 1.4rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin: 0;
            text-shadow: 0 2px 4px rgba(0,0,0,0.3);
        }
        .header-title-center h2 {
            color: #9CB8ED;
            font-size: 0.9rem;
            font-weight: 500;
            margin: 0.2rem 0 0;
        }
        .header-logos-right {
            flex: 0 0 auto;
            display: flex;
            gap: 1.2rem;
            align-items: center;
        }
        .header-logos-right img {
            height: 40px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    
    # Usar columnas de Streamlit para los logos
    col1, col2, col3 = st.columns([1.5, 4, 2])
    
    with col1:
        try:
            st.image("icons/thales.png", width=140)
        except:
            st.markdown("**THALES**")
    
    with col2:
        st.markdown(
            f"""
            <div style="text-align: center; padding-top: 0.5rem;">
                <h1 style="color: #FFFFFF; font-size: 1.5rem; font-weight: 800; letter-spacing: 0.08em; 
                           text-transform: uppercase; margin: 0; text-shadow: 0 2px 4px rgba(0,0,0,0.3);">
                    {titulo}
                </h1>
                <p style="color: #9CB8ED; font-size: 0.95rem; margin: 0.2rem 0 0;">{subtitulo}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    
    with col3:
        subcol1, subcol2 = st.columns(2)
        with subcol1:
            try:
                st.image("icons/fgj.png", width=70)
            except:
                pass
        with subcol2:
            try:
                st.image("icons/tec.png", width=70)
            except:
                pass
    
    # Línea divisoria
    st.markdown("<hr style='border: 1px solid #1F3B63; margin: 0.5rem 0 1rem 0;'>", unsafe_allow_html=True)

# CSS GLOBAL DASHBOARD
def apply_dashboard_css():
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #071733;
            color: #FFFFFF;
            font-family: "Segoe UI", system-ui, sans-serif;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 3rem;
            max-width: 1400px;
        }
        h1, h2, h3, h4 { color: #FFFFFF; font-weight: 700; }
        
        /* Cards */
        .kpi-card {
            background-color: #0E2443;
            border-radius: 14px;
            border: 1px solid #1F3B63;
            padding: 1.2rem;
            text-align: center;
            color: #FFFFFF;
            height: 100%;
        }
        .kpi-number {
            font-size: 2.2rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }
        .kpi-label {
            font-size: 0.85rem;
            color: #C3D4F4;
        }
        .kpi-sub {
            font-size: 0.75rem;
            color: #9CB8ED;
            margin-top: 0.3rem;
        }
        .kpi-sub-up { color: #FF6B6B; }
        .kpi-sub-down { color: #4ECB71; }
        
        /* KPI Cards Compactas - 4 en una fila */
        .kpi-card-compact {
            background-color: #0E2443;
            border-radius: 12px;
            border: 1px solid #1F3B63;
            padding: 0.8rem 0.6rem;
            text-align: center;
            color: #FFFFFF;
            height: 100%;
            min-height: 85px;
        }
        .kpi-number-compact {
            font-size: 1.5rem;
            font-weight: 800;
            margin-bottom: 0.1rem;
            line-height: 1.2;
        }
        .kpi-label-compact {
            font-size: 0.68rem;
            color: #C3D4F4;
            line-height: 1.2;
        }
        .kpi-sub-compact {
            font-size: 0.62rem;
            color: #9CB8ED;
            margin-top: 0.2rem;
        }
        
        /* Pills para alcaldías */
        .alcaldia-pills-container {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.5rem;
        }
        .alcaldia-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.4rem 0.8rem;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .pill-top { background-color: #2865D7; color: white; }
        .pill-bottom { background-color: #1F3B63; color: #C3D4F4; }
        .pill-icon-up { color: #FF6B6B; }
        .pill-icon-down { color: #4ECB71; }
        .pill-icon-stable { color: #9CB8ED; }
        
        /* Section cards */
        .section-card {
            background-color: #0E2443;
            border-radius: 14px;
            padding: 1.4rem;
            border: 1px solid #1F3B63;
            margin-bottom: 1rem;
        }
        .section-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        
        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: #050E23;
            border-right: 1px solid #1F3B63;
        }
        .sidebar-logo {
            font-weight: 700;
            font-size: 1.2rem;
            letter-spacing: 0.2em;
            text-transform: uppercase;
            color: #FFFFFF;
            text-align: center;
            padding: 0.8rem 0;
            border-bottom: 1px solid #1F3B63;
            margin-bottom: 1rem;
        }
        
        /* Chart card */
        .chart-card {
            background-color: #0E2443;
            border-radius: 14px;
            padding: 1.4rem;
            border: 1px solid #1F3B63;
            margin-bottom: 1rem;
        }
        .chart-title {
            font-size: 1rem;
            font-weight: 700;
            margin-bottom: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .small-label {
            font-size: 0.82rem;
            color: #C3D4F4;
        }
        .pill-title {
            font-size: 0.78rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: #9CB8ED;
            font-weight: 600;
            margin-bottom: 0.4rem;
        }
        .hero-title {
            font-size: 1.5rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.6rem;
        }
        .hero-subtext {
            font-size: 0.9rem;
            color: #C3D4F4;
            line-height: 1.5;
        }
        .subsection-title {
            font-size: 1rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            margin-bottom: 0.3rem;
        }
        .description-text {
            font-size: 0.88rem;
            color: #E0E6F2;
            line-height: 1.5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# LOGIN PAGE
def show_login_page():
    st.markdown(
        """
        <style>
        .stApp {
            background-image: url("icons/background.jpg");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            color: #FFFFFF;
        }
        [data-testid="stSidebar"] { display: none; }
        .block-container { padding-top: 2.5rem; max-width: 1180px; }
        .login-subtitle {
            font-size: 1.1rem;
            text-align: center;
            text-transform: uppercase;
            letter-spacing: 0.16em;
            font-weight: 600;
            padding: 0.6rem 1.6rem;
            border: 2px solid #FFFFFF;
            display: inline-block;
            margin-bottom: 2rem;
        }
        div[data-testid="stForm"] {
            background-color: rgba(7,23,51,0.94);
            border-radius: 18px;
            padding: 1.8rem 2rem;
            border: 1px solid rgba(156,184,237,0.6);
            box-shadow: 0 22px 50px rgba(0,0,0,0.75);
        }
        .login-caption { font-size: 0.78rem; margin-top: 0.8rem; text-align: center; color: #E0E6F2; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns([1.4, 2.2, 1.1, 1.1])
    with col1:
        try: st.image("icons/thales.png", use_container_width=True)
        except: pass
    with col3:
        try: st.image("icons/fgj.png", use_container_width=True)
        except: pass
    with col4:
        try: st.image("icons/tec.png", use_container_width=True)
        except: pass

    st.markdown("<div style='text-align:center;'><div class='login-subtitle'>DASHBOARD DE ROBOS A TRANSEÚNTE EN CDMX</div></div>", unsafe_allow_html=True)
    st.write("")

    c1, c2, c3 = st.columns([1, 1.1, 1])
    with c2:
        with st.form("login_form"):
            st.markdown("<p style='font-size:1rem; font-weight:600;'>Ingresar</p>", unsafe_allow_html=True)
            username = st.text_input("Usuario")
            password = st.text_input("Contraseña", type="password")
            if st.form_submit_button("Iniciar sesión"):
                if username in USERS and USERS[username]["password"] == password:
                    st.session_state.logged_in = True
                    st.session_state.username = username
                    st.session_state.role = USERS[username]["role"]
                    st.rerun()
                else:
                    st.error("Usuario o contraseña incorrectos")
        st.markdown("<div class='login-caption'>Usuarios: <strong>admin</strong> o <strong>user</strong> | Contraseña: <strong>123</strong></div>", unsafe_allow_html=True)

# FUNCIÓN: CREAR MAPA FOLIUM DE ROBOS NOCTURNOS
def crear_mapa_robos_nocturnos(df, gdf_alc, anio_filtro=None, capa_geo="Alcaldías", gdf_col=None, gdf_cuad=None):
    """
    Crea un mapa Folium con robos nocturnos (00:00-06:00) en fin de semana.
    Incluye contorno CDMX, capa geográfica seleccionada y puntos de robos con popups.
    """
    # Filtrar robos nocturnos fin de semana
    tmp = df.copy()
    tmp["hora"] = pd.to_numeric(tmp.get("hora"), errors="coerce")
    
    # Filtrar noche (00:00-06:00)
    if "es_noche" in tmp.columns:
        tmp = tmp[tmp["es_noche"] == 1]
    else:
        tmp = tmp[tmp["hora"].between(0, 6)]
    
    # Filtrar fin de semana (vie, sab, dom)
    if "es_finde" in tmp.columns:
        tmp = tmp[tmp["es_finde"] == 1]
    else:
        tmp["dia_semana_num"] = pd.to_numeric(tmp.get("dia_semana_num"), errors="coerce")
        tmp = tmp[tmp["dia_semana_num"].isin([4, 5, 6])]
    
    # Filtrar por año si se especifica
    if anio_filtro is not None:
        tmp = tmp[tmp["anio"] == anio_filtro]
    
    # Limpiar coordenadas
    tmp["latitud"] = pd.to_numeric(tmp.get("latitud"), errors="coerce")
    tmp["longitud"] = pd.to_numeric(tmp.get("longitud"), errors="coerce")
    tmp = tmp.dropna(subset=["latitud", "longitud"])
    tmp = tmp[tmp["latitud"].between(19.0, 20.0) & tmp["longitud"].between(-99.5, -98.9)]
    
    # Limitar puntos para rendimiento
    if len(tmp) > 2000:
        tmp = tmp.sample(n=2000, random_state=42)
    
    # Crear mapa base
    m = folium.Map(location=[19.38, -99.15], zoom_start=11, tiles="cartodbpositron")
    
    # Contorno CDMX
    gdf_cdmx_outline = gdf_alc.dissolve().to_crs(4326)
    folium.GeoJson(
        gdf_cdmx_outline,
        name="Contorno CDMX",
        style_function=lambda f: {
            "fillColor": "transparent",
            "color": "#0F2B6D",
            "weight": 2.5,
            "fillOpacity": 0.0
        }
    ).add_to(m)
    
    # Alcaldías / Colonias / Cuadrantes según selección
    if capa_geo == "Alcaldías":
        alc_field = None
        for field in ["nomgeo", "NOMGEO", "nombre", "NOMBRE", "alcaldia", "ALCALDIA"]:
            if field in gdf_alc.columns:
                alc_field = field
                break
        
        if alc_field:
            folium.GeoJson(
                gdf_alc.to_crs(4326),
                name="Alcaldías",
                style_function=lambda f: {
                    "fillColor": "#E9F0FB",
                    "color": "#0F2B6D",
                    "weight": 1.2,
                    "fillOpacity": 0.05
                },
                tooltip=GeoJsonTooltip(fields=[alc_field], aliases=["Alcaldía:"])
            ).add_to(m)
    
    elif capa_geo == "Colonias" and gdf_col is not None:
        col_field = None
        for field in ["COLONIA", "colonia", "nombre", "NOMBRE", "nomut", "NOM_COL"]:
            if field in gdf_col.columns:
                col_field = field
                break
        
        if col_field:
            folium.GeoJson(
                gdf_col.to_crs(4326),
                name="Colonias",
                style_function=lambda f: {
                    "fillColor": "#E9F0FB",
                    "color": "#0F2B6D",
                    "weight": 0.5,
                    "fillOpacity": 0.03
                },
                tooltip=GeoJsonTooltip(fields=[col_field], aliases=["Colonia:"])
            ).add_to(m)
    
    elif capa_geo == "Cuadrantes" and gdf_cuad is not None:
        cuad_field = None
        for field in ["no_cuadran", "CUADRANTE", "cuadrante", "id", "NO_CUADRAN"]:
            if field in gdf_cuad.columns:
                cuad_field = field
                break
        
        if cuad_field:
            folium.GeoJson(
                gdf_cuad.to_crs(4326),
                name="Cuadrantes",
                style_function=lambda f: {
                    "fillColor": "#E9F0FB",
                    "color": "#0F2B6D",
                    "weight": 0.8,
                    "fillOpacity": 0.03
                },
                tooltip=GeoJsonTooltip(fields=[cuad_field], aliases=["Cuadrante:"])
            ).add_to(m)
    
    # Capa de robos
    robos_layer = folium.FeatureGroup(name="Robos nocturnos")
    
    # Mapa de días
    dias_map = {0: "Lunes", 1: "Martes", 2: "Miércoles", 3: "Jueves", 4: "Viernes", 5: "Sábado", 6: "Domingo"}
    
    for _, robo in tmp.iterrows():
        delito_txt = robo.get("delito", "Robo a transeúnte")
        fecha_txt = str(robo.get("dt_hecho", "")).split(" ")[0] if pd.notna(robo.get("dt_hecho")) else "N/A"
        hora = robo.get("hora", "N/A")
        dia = robo.get("dia_semana_num", "N/A")
        alcaldia = robo.get("alcaldia_hecho", robo.get("alcaldia", "N/A"))
        colonia = robo.get("colonia_hecho", "N/A")
        
        dia_nombre = dias_map.get(dia, str(dia)) if pd.notna(dia) else "N/A"
        hora_txt = f"{int(hora)}:00" if pd.notna(hora) else "N/A"
        
        popup_html = (
            f"<b>{delito_txt}</b><br>"
            f"Fecha: {fecha_txt}<br>"
            f"Hora: {hora_txt}<br>"
            f"Día: {dia_nombre}<br>"
            f"Alcaldía: {alcaldia}<br>"
            f"Colonia: {colonia}"
        )
        
        folium.CircleMarker(
            [robo["latitud"], robo["longitud"]],
            radius=3,
            color="#1A438D",
            fill=True,
            fillColor="#1A438D",
            fill_opacity=0.5,
            weight=0.5,
            popup=folium.Popup(popup_html, max_width=250)
        ).add_to(robos_layer)
    
    robos_layer.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    
    return m, len(tmp)

# FUNCIÓN: CREAR MAPA FOLIUM DE CLUSTERING
def crear_mapa_clustering_folium(df, gdf_alc, sel_clusters, cluster_colors, capa_geo="Alcaldías", gdf_col=None, gdf_cuad=None):
    """
    Crea un mapa Folium con puntos coloreados por cluster y centroides calculados.
    Permite seleccionar capa geográfica (Alcaldías/Colonias/Cuadrantes).
    """
    # Limpiar coordenadas
    tmp = df.copy()
    tmp["latitud"] = pd.to_numeric(tmp.get("latitud"), errors="coerce")
    tmp["longitud"] = pd.to_numeric(tmp.get("longitud"), errors="coerce")
    tmp = tmp.dropna(subset=["latitud", "longitud"])
    tmp = tmp[tmp["latitud"].between(19.0, 20.0) & tmp["longitud"].between(-99.5, -98.9)]
    tmp = tmp[tmp["cluster_id"].isin(sel_clusters)]
    
    # Limitar puntos para rendimiento
    max_points = 5000
    if len(tmp) > max_points:
        tmp = tmp.sample(n=max_points, random_state=42)
    
    # Crear mapa base (mismo estilo que monitoreo)
    m = folium.Map(location=[19.38, -99.15], zoom_start=11, tiles="cartodbpositron")
    
    # Contorno CDMX
    gdf_cdmx_outline = gdf_alc.dissolve().to_crs(4326)
    folium.GeoJson(
        gdf_cdmx_outline,
        name="Contorno CDMX",
        style_function=lambda f: {
            "fillColor": "transparent",
            "color": "#0F2B6D",
            "weight": 2.5,
            "fillOpacity": 0.0
        }
    ).add_to(m)
    
    # Capa geográfica según selección
    if capa_geo == "Alcaldías":
        alc_field = None
        for field in ["nomgeo", "NOMGEO", "nombre", "NOMBRE", "alcaldia", "ALCALDIA"]:
            if field in gdf_alc.columns:
                alc_field = field
                break
        
        if alc_field:
            folium.GeoJson(
                gdf_alc.to_crs(4326),
                name="Alcaldías",
                style_function=lambda f: {
                    "fillColor": "#E9F0FB",
                    "color": "#0F2B6D",
                    "weight": 1.2,
                    "fillOpacity": 0.05
                },
                tooltip=GeoJsonTooltip(fields=[alc_field], aliases=["Alcaldía:"])
            ).add_to(m)
    
    elif capa_geo == "Colonias" and gdf_col is not None:
        col_field = None
        for field in ["COLONIA", "colonia", "nombre", "NOMBRE", "nomut", "NOM_COL"]:
            if field in gdf_col.columns:
                col_field = field
                break
        
        if col_field:
            folium.GeoJson(
                gdf_col.to_crs(4326),
                name="Colonias",
                style_function=lambda f: {
                    "fillColor": "#E9F0FB",
                    "color": "#0F2B6D",
                    "weight": 0.5,
                    "fillOpacity": 0.03
                },
                tooltip=GeoJsonTooltip(fields=[col_field], aliases=["Colonia:"])
            ).add_to(m)
    
    elif capa_geo == "Cuadrantes" and gdf_cuad is not None:
        cuad_field = None
        for field in ["no_cuadran", "CUADRANTE", "cuadrante", "id", "NO_CUADRAN"]:
            if field in gdf_cuad.columns:
                cuad_field = field
                break
        
        if cuad_field:
            folium.GeoJson(
                gdf_cuad.to_crs(4326),
                name="Cuadrantes",
                style_function=lambda f: {
                    "fillColor": "#E9F0FB",
                    "color": "#0F2B6D",
                    "weight": 0.8,
                    "fillOpacity": 0.03
                },
                tooltip=GeoJsonTooltip(fields=[cuad_field], aliases=["Cuadrante:"])
            ).add_to(m)
    
    # Mapeo de cluster_id a color
    clusters_available = sorted(tmp["cluster_id"].unique())
    color_map = {c: cluster_colors[i % len(cluster_colors)] for i, c in enumerate(clusters_available)}
    
    # Agregar puntos por cluster
    for cluster_id in sel_clusters:
        cluster_data = tmp[tmp["cluster_id"] == cluster_id]
        if cluster_data.empty:
            continue
        
        color = color_map.get(cluster_id, "#1A438D")
        cluster_layer = folium.FeatureGroup(name=f"Cluster {cluster_id}")
        
        for _, row in cluster_data.iterrows():
            folium.CircleMarker(
                [row["latitud"], row["longitud"]],
                radius=4,
                color=color,
                fill=True,
                fillColor=color,
                fill_opacity=0.6,
                weight=0.5,
                popup=f"<b>Cluster {cluster_id}</b>"
            ).add_to(cluster_layer)
        
        cluster_layer.add_to(m)
    
    # Calcular centroides reales desde los datos (promedio de lat/lon por cluster)
    centroids_calc = tmp.groupby("cluster_id").agg({
        "latitud": "mean",
        "longitud": "mean"
    }).reset_index()
    
    # Capa de centroides
    centroids_layer = folium.FeatureGroup(name="Centroides")
    
    for _, centroid in centroids_calc.iterrows():
        cluster_id = int(centroid["cluster_id"])
        if cluster_id not in sel_clusters:
            continue
        
        color = color_map.get(cluster_id, "#1A438D")
        
        # Marcador de centroide (icono X grande)
        folium.Marker(
            [centroid["latitud"], centroid["longitud"]],
            icon=folium.DivIcon(
                html=f'''
                <div style="
                    font-size: 22px;
                    font-weight: bold;
                    color: #000000;
                    text-shadow: 2px 2px 2px white, -2px -2px 2px white, 2px -2px 2px white, -2px 2px 2px white;
                ">✖</div>
                ''',
                icon_size=(22, 22),
                icon_anchor=(11, 11)
            ),
            popup=f"<b>Centroide Cluster {cluster_id}</b>"
        ).add_to(centroids_layer)
        
        # Etiqueta del cluster
        folium.Marker(
            [centroid["latitud"], centroid["longitud"]],
            icon=folium.DivIcon(
                html=f'''
                <div style="
                    font-size: 11px;
                    font-weight: bold;
                    color: {color};
                    background: rgba(255,255,255,0.9);
                    padding: 2px 5px;
                    border-radius: 3px;
                    border: 1px solid {color};
                    white-space: nowrap;
                ">Cluster {cluster_id}</div>
                ''',
                icon_size=(80, 20),
                icon_anchor=(-15, 10)
            )
        ).add_to(centroids_layer)
    
    centroids_layer.add_to(m)
    
    # Control de capas
    folium.LayerControl(collapsed=False).add_to(m)
    
    return m, len(tmp), centroids_calc

# MONITOREO - PÁGINA MEJORADA
def render_dashboard_monitoreo():
    apply_dashboard_css()
    
    # CSS adicional para KPIs tipo dashboard
    st.markdown("""
        <style>
        .kpi-big {
            background: linear-gradient(135deg, #1A438D 0%, #2865D7 100%);
            border-radius: 12px;
            padding: 1.5rem;
            text-align: center;
            color: white;
            margin-bottom: 0.5rem;
        }
        .kpi-big-number {
            font-size: 2.5rem;
            font-weight: 800;
            line-height: 1.1;
        }
        .kpi-big-label {
            font-size: 0.85rem;
            opacity: 0.9;
            margin-top: 0.3rem;
        }
        .kpi-danger {
            background: linear-gradient(135deg, #E63946 0%, #c1121f 100%);
        }
        .kpi-success {
            background: linear-gradient(135deg, #2A9D8F 0%, #1d7a6e 100%);
        }
        .kpi-warning {
            background: linear-gradient(135deg, #F4A261 0%, #e07b3c 100%);
        }
        .kpi-info {
            background: linear-gradient(135deg, #4E81DF 0%, #2865D7 100%);
        }
        .hipotesis-card {
            background-color: #0E2443;
            border: 2px solid #E4572E;
            border-radius: 12px;
            padding: 1rem;
            margin-bottom: 1rem;
        }
        .hipotesis-title {
            color: #E4572E;
            font-weight: 700;
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.8rem;
        }
        </style>
    """, unsafe_allow_html=True)
    
    anios_disponibles = sorted(
        [anio for anio in data_raw["anio"].dropna().astype(int).unique() if 2016 <= anio <= 2026],
        reverse=True,
    )
    if not anios_disponibles:
        st.error("No se encontraron datos de años.")
        return
    
    # Header compacto
    render_header("MONITOREO DE ROBOS A TRANSEÚNTE CDMX", "(2016–2025) 00:00-06:00 hrs. Fines de Semana")
    
    # Filtro de año en esquina
    col_title, col_filter = st.columns([3, 1])
    with col_filter:
        anio_sel = st.selectbox("Año", anios_disponibles, index=0, key="anio_mon", label_visibility="collapsed")
    
    # Calcular todos los KPIs
    kpis = calcular_kpis(data_raw, anio_sel, alcaldia_col)
    kpis_hip = calcular_kpis_hipotesis(data_raw, gdf_zonas, anio_sel)
    top_mas, top_menos = calcular_top_alcaldias(data_raw, anio_sel, alcaldia_col, n=5)
    
    # FILA 1: KPIs PRINCIPALES (5 columnas)
    st.markdown("####  Indicadores Generales")
    c1, c2, c3, c4, c5 = st.columns(5)
    
    with c1:
        cambio_txt = f"+{kpis['cambio_pct']:.1f}%" if kpis['cambio_pct'] > 0 else f"{kpis['cambio_pct']:.1f}%"
        st.markdown(f"""
            <div class="kpi-big">
                <div class="kpi-big-number">{kpis['total_robos']:,}</div>
                <div style="font-size:0.75rem; margin-top:0.3rem;">{cambio_txt} vs {anio_sel-1}</div>
            </div>
        """, unsafe_allow_html=True)
    
    with c2:
        st.markdown(f"""
            <div class="kpi-big">
                <div class="kpi-big-number">{kpis['pct_madrugada_finde']:.1f}%</div>
                <div class="kpi-big-label">Robos 00-06h Finde</div>
            </div>
        """, unsafe_allow_html=True)
    
    with c3:
        st.markdown(f"""
            <div class="kpi-big">
                <div class="kpi-big-number">{kpis['promedio_diario']:.0f}</div>
                <div class="kpi-big-label">Robos/Día Promedio</div>
            </div>
        """, unsafe_allow_html=True)
    
    with c4:
        st.markdown(f"""
            <div class="kpi-big">
                <div class="kpi-big-number" style="font-size:1.5rem;">{kpis['alcaldia_max']}</div>
                <div class="kpi-big-label">Alcaldía #1</div>
                <div style="font-size:0.75rem;">{kpis['alcaldia_max_count']:,} casos</div>
            </div>
        """, unsafe_allow_html=True)
    
    with c5:
        # Calcular robos con violencia
        df_anio = data_raw[data_raw["anio"] == anio_sel]
        pct_violencia = (df_anio["con_violencia"].sum() / len(df_anio) * 100) if len(df_anio) > 0 else 0
        st.markdown(f"""
            <div class="kpi-big">
                <div class="kpi-big-number">{pct_violencia:.1f}%</div>
                <div class="kpi-big-label">Con Violencia</div>
            </div>
        """, unsafe_allow_html=True)
    
    
    # FILA 3: MAPA CENTRAL + GRÁFICAS LATERALES
    col_left, col_map, col_right = st.columns([1, 2, 1])
    
    #  COLUMNA IZQUIERDA: Top Alcaldías 
    with col_left:
        st.markdown("<div class='section-card'><h4 style='margin-top:0;'>Top 5 Alcaldías mas peligrosas</h4>", unsafe_allow_html=True)
        
        for item in top_mas[:5]:
            icon = item.get('tendencia_icon', '■')
            if icon == "▲":
                color_icon = "▲"
            elif icon == "▼":
                color_icon = "▼"
            else:
                color_icon = "="
            
            st.markdown(f"{item['rank']}. **{item['alcaldia']}** {color_icon}")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Mini donut
        st.markdown("<div class='section-card'><h4 style='margin-top:0;'>Gráfica de robos con/sin violencia</h4>", unsafe_allow_html=True)
        
        df_anio = data_raw[data_raw["anio"] == anio_sel]
        con_v = df_anio["con_violencia"].sum() if "con_violencia" in df_anio.columns else 0
        sin_v = len(df_anio) - con_v
        total = con_v + sin_v
        
        # Calcular porcentajes
        pct_con = (con_v / total * 100) if total > 0 else 0
        pct_sin = (sin_v / total * 100) if total > 0 else 0
        
        donut_data = pd.DataFrame({
            "Tipo": ["Con Violencia", "Sin Violencia"],
            "Casos": [con_v, sin_v],
            "Porcentaje": [pct_con, pct_sin]
        })
        
        # Gráfica donut
        donut = alt.Chart(donut_data).mark_arc(innerRadius=40, outerRadius=70).encode(
            theta=alt.Theta("Casos:Q"),
            color=alt.Color("Tipo:N", 
                scale=alt.Scale(
                    domain=["Con Violencia", "Sin Violencia"],
                    range=["#1A438D", "#4E81DF"]
                ),
                legend=alt.Legend(
                    orient='none',
                    legendX=10, legendY=10,
                    direction='vertical',
                    titleAnchor='start',
                    title=None,
                    labelFontSize=11,
                    symbolSize=80
                )
            ),
            tooltip=[
                alt.Tooltip("Tipo:N", title="Tipo"),
                alt.Tooltip("Casos:Q", title="Casos", format=","),
                alt.Tooltip("Porcentaje:Q", title="Porcentaje", format=".1f")
            ]
        )
        
        # Texto con porcentajes DENTRO de la gráfica
        text = alt.Chart(donut_data).mark_text(
            radius=55,
            size=13,
            fontWeight='bold',
            color='white'
        ).encode(
            theta=alt.Theta("Casos:Q", stack=True),
            text=alt.Text("Porcentaje:Q", format=".1f"),
            color=alt.value('white')
        )
        
        # Combinar donut + texto
        chart = (donut + text).properties(height=160)
        
        st.altair_chart(chart, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    #  COLUMNA CENTRAL: MAPA 
    with col_map:
        
        # Selector de capa compacto
        capa_geo = st.radio("", ["Alcaldías", "Colonias", "Cuadrantes"], horizontal=True, key="capa_mon", label_visibility="collapsed")
        
        with st.spinner("Cargando mapa..."):
            mapa, num_puntos = crear_mapa_robos_nocturnos(
                data_raw, gdf_alcaldias, anio_sel,
                capa_geo=capa_geo, gdf_col=gdf_colonias, gdf_cuad=gdf_cuadrantes
            )
            st_folium(mapa, width=None, height=400, returned_objects=[])
        
        st.caption(f" {num_puntos:,} robos (00:00-06:00, Vie-Dom) en {anio_sel}")
    
    #  COLUMNA DERECHA: Barras horizontales 
    with col_right:
        st.markdown("<div class='section-card'><h4 style='margin-top:0;'>Por Hora (00-06h)</h4>", unsafe_allow_html=True)
        
        df_hora = data_raw[(data_raw["anio"] == anio_sel) & (data_raw["hora"].between(0, 6))]
        hora_counts = df_hora.groupby("hora").size().reset_index(name="casos")
        
        bars_hora = alt.Chart(hora_counts).mark_bar(color="#1A438D").encode(
            x=alt.X("casos:Q", title=""),
            y=alt.Y("hora:O", title="Hora", sort=list(range(7))),
            tooltip=["hora", "casos"]
        ).properties(height=150)
        
        st.altair_chart(bars_hora, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='section-card'><h4 style='margin-top:0;'>Por Día</h4>", unsafe_allow_html=True)
        
        df_dia = data_raw[(data_raw["anio"] == anio_sel) & (data_raw["hora"].between(0, 6))]
        dias_map = {0: "Lun", 1: "Mar", 2: "Mié", 3: "Jue", 4: "Vie", 5: "Sáb", 6: "Dom"}
        df_dia["dia_nombre"] = df_dia["dia_semana_num"].map(dias_map)
        dia_counts = df_dia.groupby("dia_nombre").size().reset_index(name="casos")
        
        orden_dias = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
        dia_counts["dia_nombre"] = pd.Categorical(dia_counts["dia_nombre"], categories=orden_dias, ordered=True)
        dia_counts = dia_counts.sort_values("dia_nombre")
        
        bars_dia = alt.Chart(dia_counts).mark_bar().encode(
            x=alt.X("casos:Q", title=""),
            y=alt.Y("dia_nombre:N", title="", sort=orden_dias),
            color=alt.condition(
                alt.FieldOneOfPredicate(field='dia_nombre', oneOf=['Vie', 'Sáb', 'Dom']),
                alt.value("#2865D7"),
                alt.value("#759DE6")
            ),
            tooltip=["dia_nombre", "casos"]
        ).properties(height=150)
        
        st.altair_chart(bars_dia, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
 # === Gráfica 3: Heatmap día-hora (solo 00:00-06:00) ===
    st.markdown('<div class="section-card"><h3 style="margin-top:0;">Mapa de calor: Horario crítico (00:00 - 06:00)</div></h3>', unsafe_allow_html=True)

    # Filtrar por año seleccionado
    data_heatmap = data_raw.copy()
    if "anio" in data_heatmap.columns:
        data_heatmap = data_heatmap[data_heatmap["anio"] == anio_sel]
    
    mask_temporal_ok = (
        data_heatmap["hora"].notna()
        & data_heatmap["dia_semana_num"].notna()
    )

    tmp_heatmap = data_heatmap.loc[
        mask_temporal_ok, ["dia_semana_num", "hora"]
    ].copy()

    map_dias = {
        0: "Lunes",
        1: "Martes",
        2: "Miércoles",
        3: "Jueves",
        4: "Viernes",
        5: "Sábado",
        6: "Domingo",
    }
    tmp_heatmap["dia_nombre"] = tmp_heatmap["dia_semana_num"].map(map_dias)
    
    # SOLO mostrar horas 00:00 - 06:00
    tmp_heatmap = tmp_heatmap[tmp_heatmap["hora"].between(0, 6)]

    heat_df = (
        tmp_heatmap.groupby(["dia_nombre", "hora"])
        .size()
        .reset_index(name="casos")
    )
    orden_dias = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
    heat_df["dia_nombre"] = pd.Categorical(
        heat_df["dia_nombre"], categories=orden_dias, ordered=True
    )

    # Destacar fin de semana
    highlight_df = heat_df[
        heat_df["dia_nombre"].isin(["Viernes", "Sábado", "Domingo"])
    ].copy()

    with st.container():
        
        if heat_df.empty:
            st.info("No hay datos para la selección actual en esta gráfica.")
        else:
            base_heatmap = (
                alt.Chart(heat_df)
                .mark_rect()
                .encode(
                    x=alt.X("hora:O", title="Hora", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("dia_nombre:N", title="Día de la semana", sort=orden_dias),
                    color=alt.Color(
                        "casos:Q",
                        title="Número de robos",
                        scale=alt.Scale(range=custom_colors),
                    ),
                    tooltip=[
                        alt.Tooltip("dia_nombre:N", title="Día"),
                        alt.Tooltip("hora:O", title="Hora"),
                        alt.Tooltip("casos:Q", title="Casos"),
                    ],
                )
                .properties(width=900, height=340)
            )

            highlight = (
                alt.Chart(highlight_df)
                .mark_rect(stroke="red", strokeWidth=2, fillOpacity=0)
                .encode(
                    x="hora:O",
                    y=alt.Y("dia_nombre:N", sort=orden_dias),
                )
            )

            heatmap_chart = base_heatmap + highlight

            st.altair_chart(heatmap_chart, use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)


# PÁGINA: PREDICCIONES (solo admin)
def haversine_m(lat1, lon1, lat2, lon2):
    """Calcula distancia en metros entre dos puntos usando Haversine."""
    R = 6371000.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2.0)**2 + cos(lat1) * cos(lat2) * sin(dlon/2.0)**2
    c = 2 * asin(sqrt(a))
    return R * c

def puntos_en_radio(lat_c, lon_c, df_points, lat_col, lon_col, radio_m):
    """Obtiene puntos dentro de un radio desde un centroide."""
    lats = df_points[lat_col].astype(float).values
    lons = df_points[lon_col].astype(float).values
    
    # Vectorized haversine
    def hav_vec(lat2_arr, lon2_arr):
        R = 6371000.0
        lat1 = radians(lat_c)
        lon1 = radians(lon_c)
        lat2 = np.radians(lat2_arr)
        lon2 = np.radians(lon2_arr)
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
        c = 2 * np.arcsin(np.sqrt(a))
        return R * c
    
    dists = hav_vec(lats, lons)
    inside_mask = dists <= radio_m
    inside = df_points.loc[inside_mask].copy()
    inside["dist_to_centroid_m"] = dists[inside_mask]
    return inside

@st.cache_data(ttl=600)
def summarize_centroids_bares(centroids_df, df_points, lat_col, lon_col, bar_col, cat_col, radius_m):
    """
    Recorre centroides y calcula estadísticas de bares y delitos.
    """
    recs = []
    for _, c in centroids_df.iterrows():
        try:
            latc = float(c.get("centroid_lat", c.get("x_m", float("nan"))))
            lonc = float(c.get("centroid_lon", c.get("y_m", float("nan"))))
        except Exception:
            continue
        cid = c.get("cluster_id", None)
        
        inside = puntos_en_radio(latc, lonc, df_points, lat_col, lon_col, radius_m)
        n_del = int(inside.shape[0])
        
        # Conteo de bares
        if inside.empty or bar_col not in inside.columns:
            bars_agg = pd.DataFrame(columns=["bar_name", "n_delitos", "lat_mean", "lon_mean"])
        else:
            inside_counts = inside[bar_col].value_counts().rename_axis("bar_name").reset_index(name="n_delitos")
            coords = inside.groupby(bar_col).agg(
                lat_mean=(lat_col, "mean"),
                lon_mean=(lon_col, "mean")
            ).reset_index().rename(columns={bar_col: "bar_name"})
            bars_agg = coords.merge(inside_counts, on="bar_name", how="left")
            bars_agg["n_delitos"] = bars_agg["n_delitos"].fillna(0).astype(int)
            bars_agg = bars_agg.sort_values("n_delitos", ascending=False).reset_index(drop=True)
        
        # Categorías top
        if cat_col and cat_col in inside.columns:
            ct = inside[cat_col].value_counts().reset_index()
            ct.columns = ["categoria", "count"]
            cat_top = ct.head(10)
        else:
            cat_top = pd.DataFrame(columns=["categoria", "count"])
        
        # Sample de delitos
        sample_var = None
        if not inside.empty:
            keep_cols = [c for c in [lat_col, lon_col, bar_col] if c in inside.columns]
            sample_var = inside[keep_cols].head(50).reset_index(drop=True) if keep_cols else None
        
        inside_records = inside.reset_index(drop=True).to_dict("records")
        
        recs.append({
            "cluster_id": cid,
            "centroid_lat": latc,
            "centroid_lon": lonc,
            "n_delitos": n_del,
            "top_bars": bars_agg,
            "cat_top": cat_top,
            "sample_var": sample_var,
            "inside_records": inside_records
        })
    
    return pd.DataFrame(recs)

def render_predicciones():
    """
    Página de Predicciones con modelo XGBoost.
    Muestra comparación entre crímenes reales vs predichos (2016-2026).
    """
    apply_dashboard_css()
    render_header("PREDICCIONES DE ZONAS DE RIESGO", "Modelo XGBoost (2016-2025)")
    
    # CARGAR DATOS
    
    BASE_PATH = "C:/Users/dansa/OneDrive/Documentos/tec/RetoThales/RetoThales/data/xgboost/exports_xgb_full"
    
    try:
        # Archivo principal con predicciones vs realidad
        # Columnas: fecha_evento, ds, y_real, xgb_pred, es_prediccion
        df_pred = pd.read_csv(f"{BASE_PATH}/xgb_predicciones_2016_2026.csv")
        df_pred['fecha_evento'] = pd.to_datetime(df_pred['fecha_evento'])
        df_pred['ds'] = pd.to_datetime(df_pred['ds'])
        
        # Coordenadas de celdas
        # Columnas: cell_id, lat, lon
        df_coords = pd.read_csv(f"{BASE_PATH}/cells_geom_latlon.csv")
        
        # Delitos observados (para mapa)
        # Columnas: fecha_evento, latitud, longitud, categoria_delito, cell_id
        df_delitos = pd.read_csv(f"{BASE_PATH}/delitos_observados_2016_2024.csv")
        df_delitos['fecha_evento'] = pd.to_datetime(df_delitos['fecha_evento'])
        
        
    except Exception as e:
        st.error(f"Error al cargar archivos: {e}")
        st.info("Verifica que los archivos estén en: " + BASE_PATH)
        return
    
    
    
    # CONTROLES
    
    st.markdown('<div class="section-card"><h3 style="margin-top:0;">Controles de Visualización</h3>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Rango de fechas (usar ds para la serie temporal)
        fecha_min = df_pred['ds'].min()
        fecha_max = df_pred['ds'].max()
        
        fecha_inicio = st.date_input(
            "Fecha Inicio",
            value=fecha_max - pd.Timedelta(days=90),
            min_value=fecha_min.date(),
            max_value=fecha_max.date(),
            help="Fecha inicial para visualizar la serie temporal"
        )
        
    with col2:
        fecha_fin = st.date_input(
            "Fecha Fin",
            value=fecha_max.date(),
            min_value=fecha_min.date(),
            max_value=fecha_max.date(),
            help="Fecha final para visualizar la serie temporal"
        )
    
    with col3:
        # Fecha específica para mapa (usar rango de predicciones para permitir 2025)
        fecha_min_mapa = df_delitos['fecha_evento'].min()
        fecha_max_mapa = df_pred['ds'].max()  # Usar máximo de predicciones (2025-12-31)
        fecha_mapa = st.date_input(
            "Fecha para Mapa",
            value=fecha_max_mapa.date(),
            min_value=fecha_min_mapa.date(),
            max_value=fecha_max_mapa.date(),
            help="Fecha específica para mostrar en el mapa espacial (incluye predicciones 2025)"
        )
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    
    # GRÁFICA: CRIMEN REAL VS PREDICHO
    
    st.markdown('<div class="section-card"><h3 style="margin-top:0;"> Evolución Temporal: Crimen Real vs Predicho</h3>', unsafe_allow_html=True)
    
    # Filtrar datos por rango de fechas (usar columna 'ds')
    df_plot = df_pred[
        (df_pred['ds'] >= pd.to_datetime(fecha_inicio)) &
        (df_pred['ds'] <= pd.to_datetime(fecha_fin))
    ].copy()
    
    if len(df_plot) > 0:
        # Calcular métricas de error (solo donde y_real no es NaN)
        df_error = df_plot[df_plot['y_real'].notna()].copy()
        
        if len(df_error) > 0:
            mae = abs(df_error['y_real'] - df_error['xgb_pred']).mean()
            rmse = ((df_error['y_real'] - df_error['xgb_pred'])**2).mean()**0.5
            mape = (abs(df_error['y_real'] - df_error['xgb_pred']) / (df_error['y_real'] + 1)).mean() * 100
            

        
        # Preparar datos para gráfica
        df_plot_long = df_plot.melt(
            id_vars=['ds'],
            value_vars=['y_real', 'xgb_pred'],
            var_name='Tipo',
            value_name='Delitos'
        )
        
        # Renombrar para leyenda
        df_plot_long['Tipo'] = df_plot_long['Tipo'].map({
            'y_real': 'Crimen Real',
            'xgb_pred': 'Crimen Predicho'
        })
        
        # Crear gráfica con Altair
        base = alt.Chart(df_plot_long).encode(
            x=alt.X('ds:T', title='Fecha', axis=alt.Axis(format='%Y-%m-%d'))
        )
        
        # Línea de crimen real
        line_real = base.transform_filter(
            alt.datum.Tipo == 'Crimen Real'
        ).mark_line(color='#DC143C', size=2).encode(
            y=alt.Y('Delitos:Q', title='Número de Delitos'),
            tooltip=[
                alt.Tooltip('ds:T', title='Fecha', format='%Y-%m-%d'),
                alt.Tooltip('Delitos:Q', title='Delitos Reales', format=',')
            ]
        )
        
        # Línea de predicción
        line_pred = base.transform_filter(
            alt.datum.Tipo == 'Crimen Predicho'
        ).mark_line(color='#1A438D', size=2, strokeDash=[5, 5]).encode(
            y='Delitos:Q',
            tooltip=[
                alt.Tooltip('ds:T', title='Fecha', format='%Y-%m-%d'),
                alt.Tooltip('Delitos:Q', title='Delitos Predichos', format=',')
            ]
        )
        
        # Combinar
        chart = (line_real + line_pred).properties(
            height=400
        ).configure_axis(
            gridOpacity=0.3
        )
        
        st.altair_chart(chart, use_container_width=True)
        
        # Leyenda
        st.markdown("""
        <div style="background: #0E2443; padding: 0.8rem; border-radius: 6px; margin-top: 0.5rem;">
            <div style="display: flex; gap: 2rem; flex-wrap: wrap; justify-content: center;">
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <div style="width: 40px; height: 3px; background: #DC143C;"></div>
                    <span style="font-size: 0.9rem;">Crimen Real</span>
                </div>
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <div style="width: 40px; height: 3px; background: #1A438D; border-top: 3px dashed #1A438D;"></div>
                    <span style="font-size: 0.9rem;">Crimen Predicho (XGBoost)</span>
                </div>
            </div>
            <div style="margin-top: 0.5rem; font-size: 0.85rem; opacity: 0.9; text-align: center;">
                 <b>Interpretación:</b> La línea roja muestra los delitos reales ocurridos. 
                La línea azul punteada muestra las predicciones del modelo XGBoost.
                Menor distancia entre líneas = mejor precisión del modelo.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    else:
        st.warning("No hay datos disponibles para el rango de fechas seleccionado")
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    
    # MAPA ESPACIAL: DELITOS OBSERVADOS + PREDICHOS (CON PLANTILLA 2025)
    
    st.markdown('<div class="section-card"><h3 style="margin-top:0;"> Distribución Espacial: Delitos Observados + Predichos</h3>', unsafe_allow_html=True)
    
    # Filtrar datos para la fecha seleccionada
    fecha_mapa_dt = pd.to_datetime(fecha_mapa)
    
    # DELITOS OBSERVADOS (2016-2024)
    df_obs = df_delitos[
        (df_delitos['fecha_evento'] >= fecha_mapa_dt - pd.Timedelta(days=3)) &
        (df_delitos['fecha_evento'] <= fecha_mapa_dt + pd.Timedelta(days=3))
    ].copy()
    
    # DELITOS PREDICHOS (con plantilla para fechas futuras)
    tiene_predicciones = False
    df_pred_mapa = pd.DataFrame()
    usa_plantilla = False
    
    try:
        df_scores_celda = pd.read_csv(f"{BASE_PATH}/scores_xgb_por_celda.csv")
        df_scores_celda['ds'] = pd.to_datetime(df_scores_celda['ds'])
        fecha_max_scores = df_scores_celda['ds'].max()
        
        # CASO 1: Fecha dentro del rango histórico de scores
        if fecha_mapa_dt <= fecha_max_scores:
            # Usar datos reales
            df_pred_mapa = df_scores_celda[
                (df_scores_celda['ds'] >= fecha_mapa_dt - pd.Timedelta(days=3)) &
                (df_scores_celda['ds'] <= fecha_mapa_dt + pd.Timedelta(days=3))
            ].copy()
            usa_plantilla = False
        
        # CASO 2: Fecha FUTURA (después del histórico)
        else:
            # Crear plantilla espacial promedio (igual que el notebook)
            xgb_template = (
                df_scores_celda
                .groupby(["cell_id", "categoria_delito"], as_index=False)["score_xgb"]
                .mean()
            )
            xgb_template['ds'] = fecha_mapa_dt
            df_pred_mapa = xgb_template.copy()
            usa_plantilla = True

        # Merge con coordenadas usando cell_id
        if 'cell_id' in df_pred_mapa.columns and len(df_pred_mapa) > 0:
            df_pred_mapa = df_pred_mapa.merge(
                df_coords[['cell_id', 'lat', 'lon']],
                on='cell_id',
                how='left'
            )
            
            df_pred_mapa = df_pred_mapa.dropna(subset=['lat', 'lon'])
            tiene_predicciones = len(df_pred_mapa) > 0
        
    except Exception as e:
        st.warning(f"No se pudieron cargar predicciones espaciales: {e}")
        df_pred_mapa = pd.DataFrame()
        tiene_predicciones = False
    
    total_obs = len(df_obs)
    total_pred = len(df_pred_mapa)
    
    
    if total_obs > 0 or total_pred > 0:
        # Controles del mapa
        col_map1, col_map2, col_map3, col_map4 = st.columns(4)
        
        with col_map1:
            mostrar_obs = st.checkbox("Mostrar Observados", value=True)
        
        with col_map2:
            mostrar_pred = st.checkbox("Mostrar Predichos", value=tiene_predicciones)
        
        max_puntos = None  

        
        with col_map4:
            # Filtro de score mínimo para predicciones
            if tiene_predicciones:
                umbral_score = st.slider("Score mínimo", 0.0, 1.0, 0.1, 0.05, 
                                        help="Mostrar solo predicciones con una probabilidad mayor este valor")
            else:
                umbral_score = 0.1
        
        # Filtrar categorías si existen
        if total_obs > 0 and 'categoria_delito' in df_obs.columns:
            categorias_obs = df_obs['categoria_delito'].unique().tolist()
            if len(categorias_obs) > 0:
                cat_sel = st.multiselect(
                    "Categorías (Observados)", 
                    categorias_obs, 
                    default=categorias_obs[:min(3, len(categorias_obs))]
                )
                if cat_sel:
                    df_obs = df_obs[df_obs['categoria_delito'].isin(cat_sel)]
        
        # Filtrar predicciones por score
        if tiene_predicciones and 'score_xgb' in df_pred_mapa.columns:
            df_pred_mapa = df_pred_mapa[df_pred_mapa['score_xgb'] >= umbral_score]
        
        # Limitar puntos
        df_obs_mapa = df_obs if mostrar_obs else pd.DataFrame()
        df_pred_mapa_final = df_pred_mapa if mostrar_pred and tiene_predicciones else pd.DataFrame()

        
        # Crear mapa
        if len(df_obs_mapa) > 0 or len(df_pred_mapa_final) > 0:
            centro_cdmx = [19.4326, -99.1332]
            mapa = folium.Map(location=centro_cdmx, zoom_start=11, tiles='CartoDB dark_matter')
            
            # Agregar delitos OBSERVADOS (rojos)
            if len(df_obs_mapa) > 0:
                for _, row in df_obs_mapa.iterrows():
                    folium.CircleMarker(
                        location=[row['latitud'], row['longitud']],
                        radius=4,
                        popup=f"""
                        <b>OBSERVADO</b><br>
                        <b>Categoría:</b> {row['categoria_delito']}<br>
                        <b>Fecha:</b> {row['fecha_evento'].strftime('%Y-%m-%d')}<br>
                        <b>Celda:</b> {row.get('cell_id', 'N/A')}
                        """,
                        color='#DC143C',
                        fill=True,
                        fillColor='#DC143C',
                        fillOpacity=0.6,
                        weight=1
                    ).add_to(mapa)
            
            # Agregar delitos PREDICHOS (azules)
            if len(df_pred_mapa_final) > 0:
                for _, row in df_pred_mapa_final.iterrows():
                    # Determinar opacidad según score (mayor score = más opaco)
                    score_val = row.get('score_xgb', 0.5)
                    opacity = 0.3 + (score_val * 0.7)  # Rango: 0.3 a 1.0
                    
                    # Determinar radio según score (mayor score = más grande)
                    radius = 3 + (score_val * 7)  # Rango: 3 a 10
                    
                    folium.CircleMarker(
                        location=[row['lat'], row['lon']],
                        radius=radius,
                        popup=f"""
                        <b>PREDICHO {'(Promedio histórico)' if usa_plantilla else ''}</b><br>
                        <b>Categoría:</b> {row.get('categoria_delito', 'N/A')}<br>
                        <b>Fecha:</b> {fecha_mapa}<br>
                        <b>Celda:</b> {row['cell_id']}<br>
                        <b>Score:</b> {score_val:.3f}
                        """,
                        color='#1A438D',
                        fill=True,
                        fillColor='#1A438D',
                        fillOpacity=opacity,
                        weight=1
                    ).add_to(mapa)
            
            # Mostrar mapa
            st_folium(mapa, width=None, height=500, returned_objects=[])
            
            # Leyenda del mapa
            legend_extra = " (promedio histórico)" if usa_plantilla else ""
            st.markdown(f"""
            <div style="background: #0E2443; padding: 0.8rem; border-radius: 6px; margin-top: 0.5rem;">
                <div style="display: flex; gap: 1.5rem; flex-wrap: wrap; justify-content: center; align-items: center;">
                    <div style="display: flex; align-items: center; gap: 0.5rem;">
                        <div style="width: 20px; height: 20px; border-radius: 50%; background: #DC143C;"></div>
                        <span style="font-size: 0.9rem;">Delitos Observados ({len(df_obs_mapa):,})</span>
                    </div>
                    <div style="display: flex; align-items: center; gap: 0.5rem;">
                        <div style="width: 20px; height: 20px; border-radius: 50%; background: #1A438D;"></div>
                        <span style="font-size: 0.9rem;">Delitos Predichos{legend_extra} ({len(df_pred_mapa_final):,})</span>
                    </div>
                </div>
                <div style="margin-top: 0.5rem; font-size: 0.85rem; opacity: 0.9; text-align: center;">
                     Los puntos rojos son delitos realmente ocurridos. Los puntos azules son predicciones del modelo.
                    Puntos más grandes y opacos = mayor score de riesgo.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("No hay datos para mostrar con los filtros seleccionados")
    else:
        st.warning(f"No hay datos disponibles alrededor de {fecha_mapa}")
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
def render_analisis_bares():
    """
    Página de análisis de bares y delitos por centroides.
    Layout: Controles arriba, mapa izquierda + resumen derecha, rankings abajo.
    """
    render_header("Análisis de Zonas de Bares", "Centroides y Delitos")
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Cargar datos específicos para esta página
    try:
        df_bares = pd.read_csv(CLUSTERING_DATA_PATH, low_memory=False)
    except Exception as e:
        st.error(f"Error al cargar datos: {e}")
        return
    
    # Detectar columnas
    lat_candidates = ["latitud", "lat", "latitude", "y_m"]
    lon_candidates = ["longitud", "lon", "longitude", "x_m"]
    lat_col = next((c for c in lat_candidates if c in df_bares.columns), None)
    lon_col = next((c for c in lon_candidates if c in df_bares.columns), None)
    
    if lat_col is None or lon_col is None:
        st.error("No se detectaron columnas de latitud/longitud en los datos.")
        return
    
    bar_col = "nombre_bar_cercano" if "nombre_bar_cercano" in df_bares.columns else None
    cat_col = "categoria_delito" if "categoria_delito" in df_bares.columns else None
    id_cuad_col = "id_cuadrante" if "id_cuadrante" in df_bares.columns else None
    dist_bar_col = "distancia_bar_cercano_m" if "distancia_bar_cercano_m" in df_bares.columns else None
    fecha_col = "fecha_hecho" if "fecha_hecho" in df_bares.columns else ("fecha_inicio" if "fecha_inicio" in df_bares.columns else None)
    
    if bar_col is None:
        st.error("No se detectó la columna 'nombre_bar_cercano' en los datos.")
        return
    
    # Preparar año
    if "anio" not in df_bares.columns:
        if fecha_col:
            df_bares["anio"] = pd.to_datetime(df_bares[fecha_col], errors="coerce").dt.year
        else:
            df_bares["anio"] = pd.NA
    
    # Limpiar datos
    df_bares = df_bares.dropna(subset=[bar_col, lat_col, lon_col]).copy()
    df_bares[bar_col] = df_bares[bar_col].astype(str).str.strip()
    if cat_col:
        df_bares[cat_col] = df_bares[cat_col].astype(str).str.strip()
    if dist_bar_col:
        df_bares[dist_bar_col] = pd.to_numeric(df_bares[dist_bar_col], errors="coerce")
    
    # Cargar centroides
    try:
        centroids = pd.read_csv(CENTROIDS_PATH)
        if {"latitud", "longitud"}.issubset(set(centroids.columns)):
            centroids_df = centroids.rename(columns={"latitud":"centroid_lat","longitud":"centroid_lon"})
        else:
            if "cluster_id" in df_bares.columns:
                centroids_df = df_bares.groupby("cluster_id").agg(
                    centroid_lat=(lat_col, "mean"),
                    centroid_lon=(lon_col, "mean")
                ).reset_index()
            else:
                centroids_df = pd.DataFrame([{
                    "cluster_id": 0,
                    "centroid_lat": df_bares[lat_col].mean(),
                    "centroid_lon": df_bares[lon_col].mean()
                }])
        
        if "cluster_id" not in centroids_df.columns:
            if "clusterid" in centroids_df.columns:
                centroids_df = centroids_df.rename(columns={"clusterid":"cluster_id"})
            else:
                centroids_df["cluster_id"] = range(len(centroids_df))
    except Exception as e:
        st.error(f"Error al cargar centroides: {e}")
        return
    
    # CONTROLES EN ÁREA PRINCIPAL
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        anio_choices = sorted(df_bares["anio"].dropna().unique().astype(int).tolist()) if df_bares["anio"].notna().any() else []
        anio_sel = st.selectbox("Año (opcional)", options=[None] + anio_choices, index=0)
    
    with col2:
        cluster_options = list(centroids_df["cluster_id"].unique())
        cluster_sel = st.selectbox("Centroide", options=["Todos"] + cluster_options, index=0)
    
    with col3:
        radius_m = st.number_input("Radio (metros)", value=1000, step=100, min_value=100, max_value=5000)
    
    with col4:
        if cat_col:
            categorias = sorted(df_bares[cat_col].dropna().unique().tolist())
            categorias_sel = st.multiselect("Categorías", options=categorias, default=[])
        else:
            categorias_sel = []
    
    col5, col6 = st.columns(2)
    with col5:
        show_bares = st.checkbox("Mostrar bares (agregados)", value=True)
    with col6:
        show_delitos_puntos = st.checkbox("Mostrar delitos individuales", value=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    
    # FILTRADO DE DATOS
    df_work = df_bares.copy()
    
    if anio_sel:
        df_work = df_work[df_work["anio"] == int(anio_sel)]
    
    # Filtrar noche (00:00-06:00)
    df_work["hora"] = pd.to_numeric(df_work.get("hora"), errors="coerce")
    if "es_noche" in df_work.columns:
        df_work = df_work[df_work["es_noche"] == 1]
    else:
        df_work = df_work[df_work["hora"].between(0, 6, inclusive="both")]
    
    # Filtrar fin de semana
    if "es_finde" in df_work.columns:
        df_work = df_work[df_work["es_finde"] == 1]
    else:
        if "dia_semana_num" in df_work.columns:
            df_work["dia_semana_num"] = pd.to_numeric(df_work.get("dia_semana_num"), errors="coerce")
            df_work = df_work[df_work["dia_semana_num"].isin([4, 5, 6])]
    
    # Limpiar coordenadas
    df_work[lat_col] = pd.to_numeric(df_work.get(lat_col), errors="coerce")
    df_work[lon_col] = pd.to_numeric(df_work.get(lon_col), errors="coerce")
    df_work = df_work.dropna(subset=[lat_col, lon_col])
    df_work = df_work[df_work[lat_col].between(19.0, 20.0) & df_work[lon_col].between(-99.5, -98.9)]
    
    # Filtrar por categorías
    if categorias_sel:
        df_work = df_work[df_work[cat_col].isin(categorias_sel)]
    
    # CALCULAR RESÚMENES
    summaries_df = summarize_centroids_bares(centroids_df, df_work.reset_index(drop=True), lat_col, lon_col, bar_col, cat_col, radius_m)
    
    # Cargar geometrías para KPIs de hipótesis
    try:
        gdf_zonas = gpd.read_file(ZONAS_PATH)
    except Exception as e:
        st.warning(f"No se pudo cargar el archivo de zonas de bares: {e}")
        gdf_zonas = None
    
    # Calcular KPIs de hipótesis
    if gdf_zonas is not None and len(gdf_zonas) > 0:
        # Usar df_work (ya filtrado por año) en vez de df_bares
        kpis_hip = calcular_kpis_hipotesis(df_work, gdf_zonas, None)  # None porque df_work ya está filtrado
    else:
        kpis_hip = {
            'pct_en_zonas': 0,
            'factor_riesgo': 0,
            'zona_max': "N/D",
            'robos_zona_max': 0,
            'robos_en_zonas': 0,
            'total_noche_finde': 0
        }
    
    # LAYOUT: MAPA (IZQUIERDA) + RESUMEN (DERECHA)
    col_mapa, col_resumen = st.columns([1.2, 1])
    
    with col_mapa:
        st.markdown('<div class="section-card"><h3 style="margin-top:0;">Mapa de Zonas de Bares y Delitos</h3>', unsafe_allow_html=True)
        
        map_center_lat = centroids_df["centroid_lat"].mean()
        map_center_lon = centroids_df["centroid_lon"].mean()
        m = folium.Map(location=[float(map_center_lat), float(map_center_lon)], zoom_start=12, tiles="CartoDB Positron")
        
        centroid_group = folium.FeatureGroup(name="Centroides").add_to(m)
        bars_group = folium.FeatureGroup(name="Bares (agregados)").add_to(m)
        delitos_group = folium.FeatureGroup(name="Delitos individuales").add_to(m)
        
        # Plot centroides
        for _, r in summaries_df.iterrows():
            cid = r["cluster_id"]
            latc = r["centroid_lat"]
            lonc = r["centroid_lon"]
            n_del = int(r["n_delitos"])
            top_bars = r["top_bars"]
            cat_top = r["cat_top"]
            
            zona_name = CENTROID_NOMBRES.get(int(cid), f"Centroid {cid}")
            popup_html = f"<b>{zona_name}</b><br/><b>ID:</b> {cid}<br/><b>Delitos ({radius_m}m):</b> {n_del}<br/>"
            
            if not top_bars.empty:
                popup_html += "<b>Top bares:</b><br/><ol>"
                for _, b in top_bars.head(5).iterrows():
                    popup_html += f"<li>{b['bar_name']} - {int(b['n_delitos'])} delitos</li>"
                popup_html += "</ol>"
            
            if not cat_top.empty:
                popup_html += "<b>Top categorías:</b><br/><ul>"
                for _, ct in cat_top.head(5).iterrows():
                    popup_html += f"<li>{ct['categoria']} - {int(ct['count'])}</li>"
                popup_html += "</ul>"
            
            folium.Circle(location=[latc, lonc], radius=radius_m, color="#1f77b4", fill=False, weight=2,
                          popup=folium.Popup(popup_html, max_width=350)).add_to(centroid_group)
            folium.Marker(
                location=[latc, lonc],
                icon=folium.DivIcon(html=f"""
                    <div style="font-size:12px;color:#000;background-color:white;padding:2px 4px;border-radius:4px;border:1px solid #666;">
                        <b>{zona_name}</b>
                    </div>
                """),
                popup=folium.Popup(popup_html, max_width=350)
            ).add_to(centroid_group)
        
        # Plot bares
        if show_bares:
            marker_cluster_b = MarkerCluster(name="Top bares").add_to(bars_group)
            bars_to_plot = []
            for _, r in summaries_df.iterrows():
                top_b = r["top_bars"]
                if isinstance(top_b, pd.DataFrame) and not top_b.empty:
                    for _, b in top_b.iterrows():
                        bars_to_plot.append({
                            "bar_name": b["bar_name"],
                            "n_delitos": int(b["n_delitos"]),
                            "lat": float(b["lat_mean"]),
                            "lon": float(b["lon_mean"]),
                            "cluster_id": r["cluster_id"]
                        })
            
            if bars_to_plot:
                bars_plot_df = pd.DataFrame(bars_to_plot)
                bars_plot_df = bars_plot_df.sort_values("n_delitos", ascending=False).drop_duplicates(subset=["bar_name"])
                max_count_b = bars_plot_df["n_delitos"].max()
                
                def scale_radius_b(c):
                    return max(6, int(6 + 30 * (c / max_count_b)))
                
                for _, b in bars_plot_df.iterrows():
                    popup = folium.Popup(f"<b>{b['bar_name']}</b><br/>Delitos: {b['n_delitos']}<br/>Centroid: {b['cluster_id']}", max_width=300)
                    folium.CircleMarker(
                        location=[b["lat"], b["lon"]],
                        radius=scale_radius_b(b["n_delitos"]),
                        popup=popup,
                        color="#E4572E",
                        fill=True,
                        fillColor="#E4572E",
                        fill_opacity=0.7
                    ).add_to(marker_cluster_b)
        
        # Plot delitos individuales
        if show_delitos_puntos:
            marker_cluster_d = MarkerCluster(name="Delitos individuales").add_to(delitos_group)
            
            if cluster_sel == "Todos":
                display_summ = summaries_df
            else:
                display_summ = summaries_df[summaries_df["cluster_id"] == cluster_sel]
            
            for _, s in display_summ.iterrows():
                inside_records = s.get("inside_records", [])
                if not inside_records:
                    continue
                inside_df = pd.DataFrame(inside_records)
                
                for _, crime in inside_df.head(200).iterrows():
                    try:
                        crim_lat = float(crime[lat_col])
                        crim_lon = float(crime[lon_col])
                    except Exception:
                        continue
                    
                    cat = crime[cat_col] if (cat_col in crime.index and pd.notna(crime[cat_col])) else "N/D"
                    fecha = crime[fecha_col] if (fecha_col and fecha_col in crime.index and pd.notna(crime[fecha_col])) else ""
                    idc = crime[id_cuad_col] if (id_cuad_col in crime.index and pd.notna(crime[id_cuad_col])) else ""
                    barname = crime[bar_col] if pd.notna(crime[bar_col]) else ""
                    distbar = crime[dist_bar_col] if (dist_bar_col and dist_bar_col in crime.index and pd.notna(crime[dist_bar_col])) else ""
                    
                    popup_txt = f"<b>Delito:</b> {cat}<br/>"
                    if fecha:
                        popup_txt += f"<b>Fecha:</b> {fecha}<br/>"
                    if idc:
                        popup_txt += f"<b>Cuadrante:</b> {idc}<br/>"
                    if barname:
                        popup_txt += f"<b>Bar cercano:</b> {barname}<br/>"
                    if distbar != "":
                        popup_txt += f"<b>Dist a bar:</b> {round(float(distbar),1)}m<br/>"
                    
                    folium.CircleMarker(
                        location=[crim_lat, crim_lon],
                        radius=4,
                        popup=folium.Popup(popup_txt, max_width=300),
                        color="red",
                        fill=True,
                        fill_color="red",
                        fill_opacity=0.9,
                        weight=0.3
                    ).add_to(marker_cluster_d)
        
        folium.LayerControl().add_to(m)
        st_folium(m, width=None, height=500)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col_resumen:
        st.markdown('<div class="section-card"><h3 style="margin-top:0;">Resumen por Zona</h3>', unsafe_allow_html=True)
        
        if cluster_sel == "Todos":
            st.markdown("**Delitos por zona:**")
            for _, r in summaries_df.sort_values("n_delitos", ascending=False).iterrows():
                zona_name = CENTROID_NOMBRES_LONG.get(int(r["cluster_id"]), f"Zona {r['cluster_id']}")
                n_del = int(r["n_delitos"])
                st.markdown(f"**{zona_name}:** {n_del} delitos")
        else:
            sel = summaries_df[summaries_df["cluster_id"] == cluster_sel]
            if sel.empty:
                st.info("No hay resumen para el centroide seleccionado.")
            else:
                sel = sel.iloc[0]
                zona_name = CENTROID_NOMBRES_LONG.get(int(cluster_sel), f"Zona {cluster_sel}")
                
                st.markdown(f"#### {zona_name}")
                st.markdown(f"**Delitos en radio de {radius_m}m:** {sel['n_delitos']}")
                
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**Top Bares:**")
                if isinstance(sel["top_bars"], pd.DataFrame) and not sel["top_bars"].empty:
                    for idx, b in sel["top_bars"].head(10).iterrows():
                        st.markdown(f"• {b['bar_name']}: **{int(b['n_delitos'])}** delitos")
                else:
                    st.write("No se detectaron bares.")
                
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**Top Categorías:**")
                if isinstance(sel["cat_top"], pd.DataFrame) and not sel["cat_top"].empty:
                    for idx, ct in sel["cat_top"].head(5).iterrows():
                        st.markdown(f"• {ct['categoria']}: **{int(ct['count'])}** casos")
                else:
                    st.write("No hay categorías.")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # FILA 2: KPIs DE LA HIPÓTESIS (destacados)
    st.markdown("####  Información General")
    
    h1, h2, h3, h4 = st.columns(4)
    
    with h1:
        st.markdown(f"""
            <div class="kpi-big">
                <div class="kpi-big-number">{kpis_hip['pct_en_zonas']:.1f}%</div>
                <div class="kpi-big-label">Robos Nocturnos en Zonas de Bares</div>
            </div>
        """, unsafe_allow_html=True)
    
    with h2:
        st.markdown(f"""
            <div class="kpi-big">
                <div class="kpi-big-number">{kpis_hip['factor_riesgo']:.1f}x</div>
                <div class="kpi-big-label">Más Riesgo vs Resto CDMX</div>
            </div>
        """, unsafe_allow_html=True)
    
    with h3:
        zona_display = kpis_hip['zona_max'].replace("Zona ", "") if "Zona" in kpis_hip['zona_max'] else kpis_hip['zona_max']
        st.markdown(f"""
            <div class="kpi-big">
                <div class="kpi-big-number" style="font-size:1.8rem;">Zona {zona_display}</div>
                <div class="kpi-big-label">Zona Más Peligrosa</div>
                <div style="font-size:0.75rem; opacity:0.9; margin-top:0.3rem;">{kpis_hip['robos_zona_max']:,} robos</div>
            </div>
        """, unsafe_allow_html=True)
    
    with h4:
        st.markdown(f"""
            <div class="kpi-big">
                <div class="kpi-big-number">{kpis_hip['robos_en_zonas']:,}</div>
                <div class="kpi-big-label">Robos en Zonas de Bares</div>
                <div style="font-size:0.75rem; opacity:0.9; margin-top:0.3rem;">de {kpis_hip['total_noche_finde']:,} nocturnos</div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    # TOP BARES (ABAJO, EN FORMATO DE TEXTO)
    bars_rows = []
    if cluster_sel == "Todos":
        display_summ = summaries_df
    else:
        display_summ = summaries_df[summaries_df["cluster_id"] == cluster_sel]
    
    for _, r in display_summ.iterrows():
        top_b = r["top_bars"]
        if isinstance(top_b, pd.DataFrame) and not top_b.empty:
            for _, b in top_b.iterrows():
                bars_rows.append({"bar_name": b["bar_name"], "n_delitos": int(b["n_delitos"])})
    
    if len(bars_rows) > 0:
        bars_agg = pd.DataFrame(bars_rows)
        bars_agg = bars_agg.groupby("bar_name", as_index=False).agg(n_delitos=("n_delitos", "sum"))
        bars_agg = bars_agg.sort_values("n_delitos", ascending=False).reset_index(drop=True)
        
        col_pelig, col_seg = st.columns(2)
        
        with col_pelig:
            st.markdown('<div class="section-card"><h3 style="margin-top:0;">Top 5 Bares Más Peligrosos</h3>', unsafe_allow_html=True)
            top5_pelig = bars_agg.head(5).reset_index(drop=True)
            for idx, row in top5_pelig.iterrows():
                st.markdown(f"**{idx+1}. {row['bar_name']}:** {row['n_delitos']} delitos")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col_seg:
            st.markdown('<div class="section-card"><h3 style="margin-top:0;">Top 5 Bares Más Seguros</h3>', unsafe_allow_html=True)
            top5_seg = bars_agg.nsmallest(5, "n_delitos").reset_index(drop=True)
            for idx, row in top5_seg.iterrows():
                st.markdown(f"**{idx+1}. {row['bar_name']}:** {row['n_delitos']} delitos")
            st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-card"><h3 style="margin-top:0;">Evolución Temporal por Zona</h3>', unsafe_allow_html=True)

    # Cargar datos de clustering
    delitos_cluster = load_delitos_clustering()
    centroids = load_centroids_clustering()
    
    if delitos_cluster is None:
        st.error("No se pudo cargar el archivo de delitos con clustering. Verifica que existe: delitos_cdmx_train_test_full.csv")
        return
    
    if delitos_cluster['fecha_final'].isna().all():
        st.error("No se detectaron fechas válidas en el CSV de delitos.")
        return
    
    # Validar cluster_id
    if 'cluster_id' not in delitos_cluster.columns:
        st.error("El archivo no contiene la columna 'cluster_id'.")
        return
    
    years = sorted(delitos_cluster['year'].dropna().unique().astype(int).tolist())
    if len(years) == 0:
        st.error("No se detectaron años válidos.")
        return
    
    clusters_available = sorted([int(x) for x in delitos_cluster['cluster_id'].dropna().unique().astype(int).tolist()])
    if len(clusters_available) == 0:
        st.error("No hay cluster_id válidos en los datos.")
        return
    
    # === FILTROS ===
    col_f1, col_f2, col_f3, col_f4 = st.columns([1, 1, 1, 1])
    
    years_list = sorted([int(y) for y in years])
    
    with col_f1:
        year_inicio = st.selectbox("De:", years_list, index=0, key="cluster_year_inicio")
    with col_f2:
        year_fin = st.selectbox("A:", years_list, index=len(years_list)-1, key="cluster_year_fin")
    
    # Validar que inicio <= fin
    if year_inicio > year_fin:
        year_fin = year_inicio
    year_range = (year_inicio, year_fin)
    
    with col_f3:
        aggregate = st.selectbox("Granularidad", options=['Anual', 'Mensual'], index=0, key="cluster_granularidad")
        aggregate_val = 'year' if aggregate == 'Anual' else 'month'
    
    with col_f4:
        normalize = st.checkbox("Normalizar (%)", value=False, key="cluster_normalize")
    
    # Multiselect de clusters
    sel_clusters = st.multiselect(
        "Clusters a mostrar",
        options=clusters_available,
        default=clusters_available,
        key="cluster_multiselect"
    )
    
    if not sel_clusters:
        st.warning("Selecciona al menos un cluster.")
        return
    
    # Filtrar datos
    df = delitos_cluster.copy()
    df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]
    df = df.dropna(subset=['cluster_id']).copy()
    df['cluster_id'] = df['cluster_id'].astype(int)
    
    if df.empty:
        st.warning("No hay registros tras aplicar los filtros.")
        st.markdown("</div>", unsafe_allow_html=True)
        return
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    if aggregate_val == 'year':
        df['periodo'] = pd.to_datetime(df['year'].astype(str) + '-01-01')
        periods = pd.to_datetime([f"{y}-01-01" for y in range(year_range[0], year_range[1] + 1)])
    else:
        df['periodo'] = pd.to_datetime(df['fecha_final']).dt.to_period('M').dt.to_timestamp()
        periods = pd.date_range(start=f"{year_range[0]}-01-01", end=f"{year_range[1]}-12-01", freq='MS')
    
    series = df.groupby(['periodo', 'cluster_id']).size().reset_index(name='casos')
    
    # Grid completo
    full_idx = pd.MultiIndex.from_product([periods, sel_clusters], names=['periodo', 'cluster_id'])
    series_full = series.set_index(['periodo', 'cluster_id']).reindex(full_idx, fill_value=0).reset_index()
    
    if normalize:
        total_per = series_full.groupby('periodo')['casos'].transform('sum').replace(0, np.nan)
        series_full['pct'] = series_full['casos'] / total_per * 100
        y_field, y_label = 'pct', 'Porcentaje de casos (%)'
    else:
        y_field, y_label = 'casos', 'Número de casos'
    
    series_plot = series_full[series_full['cluster_id'].isin(sel_clusters)]
    
    # Colores para clusters
    cluster_colors = ["#1A438D", "#4E81DF", "#9CB8ED", "#2865D7", "#122F63", "#759DE6", "#0B1C3C", "#C3D4F4"]
    
    line = alt.Chart(series_plot).mark_line(point=True).encode(
        x=alt.X('periodo:T', title='Periodo'),
        y=alt.Y(f'{y_field}:Q', title=y_label),
        color=alt.Color('cluster_id:N', title='Cluster', scale=alt.Scale(
            domain=sel_clusters,
            range=cluster_colors[:len(sel_clusters)]
        )),
        tooltip=[
            alt.Tooltip('periodo:T', title='Periodo'),
            alt.Tooltip('cluster_id:N', title='Cluster'),
            alt.Tooltip(f'{y_field}:Q', title=y_label, format='.1f')
        ]
    ).properties(height=350)
    
    st.altair_chart(line, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)  

# FUNCIÓN: OBTENER IMAGEN DE PERFIL
def get_profile_image_base64():
    """Obtiene la imagen de perfil en base64."""
    try:
        with open(PROFILE_IMG_PATH, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode()
    except:
        return None

# MAIN DASHBOARD
def show_dashboard():
    apply_dashboard_css()
    
    with st.sidebar:
        st.markdown('<div class="sidebar-logo">INDICE</div>', unsafe_allow_html=True)
        
        # Perfil de usuario
        profile_img = get_profile_image_base64()
        user_name = USERS.get(st.session_state.username, {}).get("name", "Usuario")
        user_role = "Administrador" if st.session_state.role == "admin" else "Usuario"
        
        if profile_img:
            st.markdown(f"""
                <div style="display: flex; align-items: center; gap: 0.8rem; padding: 1rem 0.5rem; border-bottom: 1px solid #1F3B63; margin-bottom: 1rem;">
                    <img src="data:image/webp;base64,{profile_img}" style="width:45px; height:45px; border-radius:50%; object-fit:cover; border: 2px solid #1A438D;">
                    <div>
                        <div style="font-weight: 600; color: #FFFFFF; font-size: 0.9rem;">Hola, {user_name}</div>
                        <div style="font-size: 0.75rem; color: #9CB8ED;">{user_role}</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div style="display: flex; align-items: center; gap: 0.8rem; padding: 1rem 0.5rem; border-bottom: 1px solid #1F3B63; margin-bottom: 1rem;">
                    <div style="width:45px;height:45px;border-radius:50%;background:#1F3B63;display:flex;align-items:center;justify-content:center;font-size:1.2rem;">👤</div>
                    <div>
                        <div style="font-weight: 600; color: #FFFFFF; font-size: 0.9rem;">Hola, {user_name}</div>
                        <div style="font-size: 0.75rem; color: #9CB8ED;">{user_role}</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        # Navegación
        sections = ["Monitoreo", "Análisis de Bares"]
        
        # Solo admin puede ver Predicciones
        if st.session_state.role == "admin":
            sections.append("Predicciones")
        
        section = st.radio(
            "Navegación",
            sections,
            index=0, label_visibility="collapsed"
        )
        
        st.markdown("<br>" * 2, unsafe_allow_html=True)
        if st.button("Cerrar sesión"):
            st.session_state.logged_in = False
            st.session_state.username = ""
            st.session_state.role = ""
            st.rerun()
    
    if "Monitoreo" in section:
        render_dashboard_monitoreo()
    elif "Análisis de Bares" in section:
        render_analisis_bares()
    elif "Predicciones" in section:
        if st.session_state.role == "admin":
            render_predicciones()
        else:   
            st.error("No tienes permisos para acceder a esta página.")

# MAIN
if not st.session_state.logged_in:
    show_login_page()
else:
    show_dashboard()