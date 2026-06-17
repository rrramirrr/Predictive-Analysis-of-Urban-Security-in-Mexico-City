# Para clustering especializado
from typing import Tuple, Optional, Sequence, Iterable, Dict, List
from pyproj import CRS, Transformer

from sklearn.preprocessing import MinMaxScaler

from sklearn.preprocessing import label_binarize, StandardScaler

from sklearn.neighbors import BallTree

from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    pairwise_distances_argmin_min,
)

from sklearn.utils import check_random_state
import joblib
import folium


from math import radians, sin, cos, sqrt, atan2

from typing import List, Optional, Tuple, Dict

# Librerias estandar
import pandas as pd

# Variables globales
_PYPROJ_AVAILABLE = True

# Librerias y diccionarios para limpieza y normalización de datos
from geopy.distance import geodesic


MESES_MAP = {
    "january": "enero", "february": "febrero", "march": "marzo",
    "april": "abril", "may": "mayo", "june": "junio", "july": "julio",
    "august": "agosto", "september": "septiembre", "october": "octubre",
    "november": "noviembre", "december": "diciembre"
}

# Librerias para features engineering
from pathlib import Path
import geopandas as gpd
import numpy as np
import unicodedata
import matplotlib.pyplot as plt
from sklearn.neighbors import BallTree
import os



# -------------------------------------------------------------------
# Funciones para limpieza y normalización de datos
# -------------------------------------------------------------------
# 1. Eliminar duplicados por ubicación cercana para bares y nightclubs
def eliminar_duplicados_ubicacion(df, nombre_col="Nombre", lat_col="Latitud", lon_col="Longitud", umbral_m=60):
    """
    Elimina registros duplicados que tienen el mismo nombre y coordenadas dentro de un radio pequeño (umbral_m en metros).
    Conserva un solo registro por ubicación real y mantiene sucursales en distintas coordenadas.
    """

    df = df.dropna(subset=[nombre_col, lat_col, lon_col]).copy()
    indices_a_eliminar = set()

    # Iterar por cada grupo de nombre
    for nombre, grupo in df.groupby(nombre_col):
        if len(grupo) <= 1:
            continue  # solo un registro, nada que comparar

        coords = list(zip(grupo[lat_col].astype(float), grupo[lon_col].astype(float)))
        usados = set()

        # Compara todas las combinaciones posibles dentro del grupo
        for i in range(len(coords)):
            if i in usados:
                continue
            for j in range(i + 1, len(coords)):
                dist_m = geodesic(coords[i], coords[j]).meters
                if dist_m <= umbral_m:
                    # el punto j está demasiado cerca del i → eliminar j
                    indices_a_eliminar.add(grupo.index[j])
                    usados.add(j)

    # Crear nuevo DataFrame sin los duplicados encontrados
    df_sin_dup = df.drop(index=list(indices_a_eliminar)).copy()

    print(f"Eliminados {len(indices_a_eliminar)} registros duplicados dentro de {umbral_m} m del mismo nombre.")
    print(f"Registros finales: {len(df_sin_dup)}")

    return df_sin_dup

# 2. Aplicar dtypes finales al dataset de delitos CDMX
def apply_dtypes(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Aplica tipos de datos finales al dataset de delitos CDMX (sin usar maps externos).
    - Fechas → datetime64[ns] (parseo robusto con dayfirst=True, errors='coerce')
    - Años → Int64 (nullable)
    - Coordenadas y anio_hecho → Float64 (nullable)
    - Textuales → string (pandas StringDtype)
    
    Imprime un resumen: columnas procesadas, faltantes, y NaT resultantes en fechas.
    Retorna el DataFrame (misma referencia) con dtypes finales.
    """
    # Definición de columnas esperadas por bloque lógico
    date_cols   = ["fecha_inicio", "fecha_hecho"]
    time_cols   = ["hora_inicio", "hora_hecho"]                 # se mantienen como string
    month_cols  = ["mes_inicio", "mes_hecho"]                   # string (normalización aparte)
    int_cols    = ["anio_inicio", "anio_hecho"]                 # años con faltantes → Int64
    float_cols  = ["latitud", "longitud"]         # Float64 (nullable)
    text_cols   = [
        "delito", "categoria_delito", "competencia", "fiscalia",
        "agencia", "unidad_investigacion", "colonia_hecho", "colonia_catalogo",
        "alcaldia_hecho", "alcaldia_catalogo", "municipio_hecho"
    ]

    expected = set(date_cols + time_cols + month_cols + int_cols + float_cols + text_cols)

    # 1) Reporte de columnas faltantes/sobrantes
    missing = [c for c in expected if c not in df.columns]
    extras  = [c for c in df.columns if c not in expected]
    if verbose:
        print(f"Columnas esperadas totales: {len(expected)}")
        if missing:
            print(f"Faltan {len(missing)} columnas: {missing}")
        else:
            print("No faltan columnas esperadas.")
        if extras:
            print(f"Columnas adicionales presentes (no tipificadas): {len(extras)} → {extras}")

    # 2) Conversión de tipos (solo columnas existentes)
    # Textuales (incluye meses y horas): usar pandas StringDtype
    to_string = [c for c in (text_cols + time_cols + month_cols) if c in df.columns]
    for c in to_string:
        try:
            df[c] = df[c].astype("string")
        except Exception as e:
            if verbose:
                print(f"No se pudo convertir '{c}' a string: {e}")

    # Años (enteros con nulos permitidos)
    for c in [x for x in int_cols if x in df.columns]:
        try:
            # Primero asegurar numérico; luego a Int64 (nullable)
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
        except Exception as e:
            if verbose:
                print(f"No se pudo convertir '{c}' a Int64: {e}")

    # Float64 (anio_hecho, latitud, longitud)
    for c in [x for x in float_cols if x in df.columns]:
        try:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Float64")
        except Exception as e:
            if verbose:
                print(f"No se pudo convertir '{c}' a Float64: {e}")

    # 3) Parseo de fechas a datetime
    nat_report = {}
    for c in [x for x in date_cols if x in df.columns]:
        # Contar no-nulos “visibles” antes del parseo (para entender NaT introducidos)
        before_non_null = df[c].notna().sum()
        try:
            df[c] = pd.to_datetime(df[c], errors="coerce", dayfirst=True)
            after_nat = df[c].isna().sum()
            nat_report[c] = {"no_nulos_antes": int(before_non_null), "NaT_despues": int(after_nat)}
        except Exception as e:
            if verbose:
                print(f"No se pudo parsear '{c}' a datetime: {e}")

    # 4) Impresión para seguimiento
    if verbose:
        print("\nResumen de casting:")
        if to_string:
            print(f"• A string: {len(to_string)} columnas → {to_string}")
        if int_cols:
            present = [c for c in int_cols if c in df.columns]
            if present:
                print(f"• A Int64: {present}")
        if float_cols:
            present = [c for c in float_cols if c in df.columns]
            if present:
                print(f"• A Float64: {present}")
        if date_cols:
            present = [c for c in date_cols if c in df.columns]
            if present:
                print(f"• A datetime64[ns]: {present}")
                if nat_report:
                    for k, v in nat_report.items():
                        print(f"   - '{k}': no nulos antes = {v['no_nulos_antes']}, NaT después = {v['NaT_despues']}")

    return df


# 3.Normalización general de texto
def normalize_text(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """
    Normaliza el texto de una columna específica:
    - Convierte a minúsculas
    - Elimina espacios extra
    - Quita tildes y caracteres especiales
    - Devuelve el DataFrame modificado

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame que contiene la columna a limpiar.
    col : str
        Nombre de la columna a normalizar.

    Retorna
    -------
    pd.DataFrame
        DataFrame con la columna normalizada.
    """
    if col not in df.columns:
        raise ValueError(f"La columna '{col}' no existe en el DataFrame.")

    # Convertimos a string y limpiamos espacios
    df[col] = (
        df[col]
        .astype(str)
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .fillna("")  # por seguridad
    )

    # Quitamos tildes y caracteres especiales
    df[col] = df[col].apply(
        lambda x: unicodedata.normalize("NFKD", x)
        .encode("ascii", errors="ignore")
        .decode("utf-8")
        if isinstance(x, str) else x
    )

    return df

# Filtrar categorias

def normalize_text2(s):
    """
    Normaliza texto: minúsculas, sin acentos, sin dobles espacios.
    """
    if pd.isna(s):
        return s
    s = s.lower()
    s = ''.join(c for c in unicodedata.normalize('NFD', s)
                if unicodedata.category(c) != 'Mn')
    s = ' '.join(s.split())
    return s


def filtrar_categorias(df, categorias_incluir=None, categorias_excluir=None):
    """
    Filtra el dataframe según categorías a incluir o excluir.
    
    - categorias_incluir: lista de strings normalizados o None.
    - categorias_excluir: lista de strings normalizados o None.
    """

    df = df.copy()
    
    # Normalizar categorías del dataframe
    df["categoria_delito_norm"] = df["categoria_delito"].apply(normalize_text2)

    if categorias_incluir is not None:
        categorias_incluir = [normalize_text2(c) for c in categorias_incluir]
        df = df[df["categoria_delito_norm"].isin(categorias_incluir)]

    if categorias_excluir is not None:
        categorias_excluir = [normalize_text2(c) for c in categorias_excluir]
        df = df[~df["categoria_delito_norm"].isin(categorias_excluir)]

    return df



# 4. Normalización de meses (español + inglés)
def normalize_months(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Normaliza nombres de meses (maneja español/inglés y errores comunes)."""
    df[col] = (
        df[col]
        .astype(str)
        .str.lower()
        .str.strip()
        .replace(MESES_MAP)
        .str.replace(r"^abr$", "abril", regex=True)
        .str.replace(r"^jun$", "junio", regex=True)
        .str.replace(r"^jul$", "julio", regex=True)
        .str.replace(r"^ago$", "agosto", regex=True)
        .str.replace(r"^sept?$", "septiembre", regex=True)
        .str.replace(r"^dic$", "diciembre", regex=True)
        .str.capitalize()
    )
    return df


# 5. Eliminación de nulos críticos en columnas críticas
def drop_missing_rows(df: pd.DataFrame, cols_required: list) -> pd.DataFrame:
    """
    Elimina filas con valores nulos (NaN o None) en las columnas críticas especificadas.
    Imprime cuántas filas fueron eliminadas.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame de entrada.
    cols_required : list
        Lista de columnas que no deben contener valores nulos.

    Retorna
    -------
    pd.DataFrame
        DataFrame sin filas con valores nulos en las columnas críticas.
    """
    for col in cols_required:
        if col not in df.columns:
            raise ValueError(f"La columna requerida '{col}' no existe en el DataFrame.")

    total_inicial = len(df)
    df = df.dropna(subset=cols_required)
    total_final = len(df)
    eliminadas = total_inicial - total_final

    print(f"Filas eliminadas por nulos en columnas críticas: {eliminadas} de {total_inicial} ({(eliminadas/total_inicial)*100:.2f}%)")

    return df

# 6. Conversión de meses en texto a número (1-12)
def map_month_to_number(df: pd.DataFrame, col: str = "mes_hecho") -> pd.DataFrame:
    """
    Convierte los nombres de meses (en español o inglés) a su valor numérico (1–12)
    y sobrescribe la columna original.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame que contiene la columna con los meses.
    col : str, opcional
        Nombre de la columna a convertir. Por defecto 'mes_hecho'.

    Retorna
    -------
    pd.DataFrame
        Mismo DataFrame con la columna convertida a valores numéricos (Int64).
    """

    # Diccionario robusto: español e inglés, minúsculas
    month_map = {
        "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
        "julio": 7, "agosto": 8, "septiembre": 9, "setiembre": 9,
        "octubre": 10, "noviembre": 11, "diciembre": 12,
        "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
        "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12
    }

    # Validar existencia
    if col not in df.columns:
        raise ValueError(f"La columna '{col}' no existe en el DataFrame.")

    # Normalizar texto y mapear
    df[col] = (
        df[col]
        .astype(str)
        .str.lower()
        .str.strip()
        .map(month_map)
        .astype("Int64")  # Int64 permite nulos (<NA>)
    )

    # Reporte
    n_total = len(df)
    n_missing = df[col].isna().sum()
    print(f"Columna '{col}' convertida a valores numéricos (1–12).")
    print(f" Registros sin mapeo: {n_missing} de {n_total} ({n_missing/n_total:.2%})")

    return df


# -----------------------------
# Funciones para División temporal Holdout
# -----------------------------
# 1. División temporal holdout
def temporal_holdout_split(
    df: pd.DataFrame,
    date_col: str,
    cutoff: pd.Timestamp,
    include_cutoff_in: str = "test"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separa el DataFrame en train/test con base en una fecha de corte.

    Parameters
    ----------
    date_col : nombre de columna con fecha (datetime64)
    cutoff : fecha de corte (pd.Timestamp)
    include_cutoff_in : 'train' o 'test' para decidir dónde cae la igualdad

    Returns
    -------
    (df_train, df_test)
    """
    assert_required_columns(df, [date_col], context="temporal_holdout_split")
    if not np.issubdtype(df[date_col].dtype, np.datetime64):
        raise TypeError(f"{date_col} debe ser datetime64[ns]. Convierte antes de llamar.")

    if include_cutoff_in == "train":
        df_train = df[df[date_col] <= cutoff].copy()
        df_test  = df[df[date_col] >  cutoff].copy()
    else:
        df_train = df[df[date_col] <  cutoff].copy()
        df_test  = df[df[date_col] >= cutoff].copy()

    return df_train, df_test


# -------------------------------------------------------------------
# Funciones auxiliares para Feature Engineering 
# -------------------------------------------------------------------

# 1. Cargar capas de contexto
def load_context_layers(context_dir: str):
    context_dir = Path(context_dir)
    gdf_cuad = gpd.read_file(context_dir / "cuadrantes.geojson")               # EPSG:4326
    gdf_cuad_m = gpd.read_file(context_dir / "cuadrantes_metros.geojson")    # EPSG:32614 con area_km2
    gdf_bares = gpd.read_file(context_dir / "bares.geojson")                   # EPSG:4326
    # sanity CRS
    if gdf_cuad.crs is None: gdf_cuad.set_crs(4326, inplace=True)
    if gdf_bares.crs is None: gdf_bares.set_crs(4326, inplace=True)
    if gdf_cuad_m.crs is None: gdf_cuad_m.set_crs(32614, inplace=True)
    return gdf_cuad, gdf_cuad_m, gdf_bares


# 2. Asignar id_cuadrante a delitos (point-in-polygon)
def assign_quadrant_id(df_events: pd.DataFrame, gdf_cuad: gpd.GeoDataFrame) -> pd.DataFrame:
    gdf_ev = gpd.GeoDataFrame(
        df_events.copy(),
        geometry=gpd.points_from_xy(df_events['longitud'], df_events['latitud']),
        crs="EPSG:4326"
    )
    gdf_join = gpd.sjoin(
        gdf_ev, gdf_cuad[['id', 'alcaldia', 'sector', 'geometry']],
        how='left', predicate='within'
    ).drop(columns='index_right')
    out = pd.DataFrame(gdf_join.drop(columns='geometry'))
    out = out.rename(columns={'id':'id_cuadrante'})
    return out


# 3. Densidad de bares por cuadrante (usa cuadrantes métricos)
def quadrant_bar_density(gdf_cuad_m: gpd.GeoDataFrame,
                         gdf_bares: gpd.GeoDataFrame) -> pd.DataFrame:
    # contar bares por cuadrante (en WGS84 para el join)
    gdf_cuad_w = gdf_cuad_m.to_crs(4326)
    gdf_b = gdf_bares.to_crs(4326)
    gdf_b_cuad = gpd.sjoin(gdf_b, gdf_cuad_w[['id','geometry']], how='left', predicate='within')
    n_bares = gdf_b_cuad.groupby('id').size().rename('n_bares_cuadrante').reset_index()

    # traer area_km2 desde la versión métrica
    cuad_area = gdf_cuad_m[['id','area_km2']].copy()
    if 'area_km2' not in cuad_area.columns:
        # si no viene precalculada, la calculamos
        cuad_area['area_km2'] = gdf_cuad_m.geometry.area / 1e6

    bars_by_quad = n_bares.merge(cuad_area, on='id', how='left')
    bars_by_quad['densidad_bares_km2'] = bars_by_quad['n_bares_cuadrante'] / bars_by_quad['area_km2']
    return bars_by_quad.rename(columns={'id':'id_cuadrante'})


# 4. Densidad delictiva por cuadrante
def quadrant_crime_density(
    df_events_with_quad: pd.DataFrame,
    gdf_cuad_m: gpd.GeoDataFrame
) -> pd.DataFrame:
    """
    Calcula la densidad delictiva por cuadrante (delitos / km²),
    asumiendo que df_events_with_quad ya tiene la columna 'id_cuadrante'.

    Parámetros
    ----------
    df_events_with_quad : DataFrame
        DataFrame de delitos que YA contiene la columna 'id_cuadrante',
        asignada previamente con assign_quadrant_id().
    gdf_cuad_m : GeoDataFrame
        GeoDataFrame de cuadrantes en CRS métrico (p.ej. EPSG:32614),
        con columnas:
            - 'id'
            - 'geometry'
            - opcionalmente 'area_km2'

    Retorna
    -------
    DataFrame con columnas:
        - id_cuadrante
        - n_delitos_cuadrante
        - area_km2
        - densidad_delitos_km2
    """

    if "id_cuadrante" not in df_events_with_quad.columns:
        raise KeyError(
            "df_events_with_quad debe contener la columna 'id_cuadrante'. "
            "Asegúrate de haber llamado antes a assign_quadrant_id()."
        )

    # 1) Conteo de delitos por cuadrante
    n_delitos = (
        df_events_with_quad
        .groupby("id_cuadrante")
        .size()
        .rename("n_delitos_cuadrante")
        .reset_index()
    )

    # 2) Traer área de cuadrantes desde gdf_cuad_m
    #    (id de cuadrante en gdf_cuad_m es 'id')
    cuad_area = gdf_cuad_m[["id", "area_km2"]].copy()
    if "area_km2" not in cuad_area.columns or cuad_area["area_km2"].isnull().any():
        cuad_area["area_km2"] = gdf_cuad_m.geometry.area / 1e6  # m² -> km²

    # 3) Renombrar 'id' -> 'id_cuadrante' para hacer merge cómodo
    cuad_area = cuad_area.rename(columns={"id": "id_cuadrante"})

    # 4) Unir conteos + área
    crimes_by_quad = n_delitos.merge(cuad_area, on="id_cuadrante", how="left")

    # 5) Calcular densidad delictiva por km²
    crimes_by_quad["densidad_delitos_km2"] = (
        crimes_by_quad["n_delitos_cuadrante"] / crimes_by_quad["area_km2"]
    )

    return crimes_by_quad


# 5. Densidad de establecimientos nocturnos alrededor de delitos
def compute_bars_around_delitos(
    df_events: pd.DataFrame,
    df_bares: pd.DataFrame,
    lat_event_col: str = "latitud",
    lon_event_col: str = "longitud",
    lat_bar_col: str = "latitud_establecimiento",
    lon_bar_col: str = "longitud_establecimiento",
    radios_m: tuple = (1000,),
    compute_nearest: bool = True,
    compute_density: bool = False,
    bar_name_col: str = "nombre_establecimiento",   # 👈 ajusta este nombre a tu columna real
    bar_id_col: str | None = None                   # opcional: si tienes un id
) -> pd.DataFrame:
    """
    Calcula:
    - n_bares_{r_m}m  (y opcional densidad por km2)
    - distancia_bar_cercano_m
    - nombre_bar_cercano (y opcional id_bar_cercano)
    """

    df = df_events.copy()

    # Convertir a numérico
    df[lat_event_col] = pd.to_numeric(df[lat_event_col], errors="coerce")
    df[lon_event_col] = pd.to_numeric(df[lon_event_col], errors="coerce")
    df_bares = df_bares.copy()
    df_bares[lat_bar_col] = pd.to_numeric(df_bares[lat_bar_col], errors="coerce")
    df_bares[lon_bar_col] = pd.to_numeric(df_bares[lon_bar_col], errors="coerce")

    # Máscaras válidas
    ev_mask = df[lat_event_col].notna() & df[lon_event_col].notna()
    bar_mask = df_bares[lat_bar_col].notna() & df_bares[lon_bar_col].notna()

    # Si no hay eventos o bares válidos
    if bar_mask.sum() == 0 or ev_mask.sum() == 0:
        for r_m in radios_m:
            df[f"n_bares_{r_m}m"] = 0
            if compute_density:
                df[f"densidad_bares_{r_m}m_km2"] = 0
        if compute_nearest:
            df["distancia_bar_cercano_m"] = np.nan
            df["nombre_bar_cercano"] = np.nan
            if bar_id_col is not None:
                df["id_bar_cercano"] = np.nan
        return df

    # Subset de bares válidos (para alinear índices del BallTree)
    df_bares_valid = df_bares.loc[bar_mask].reset_index(drop=True)

    # Coordenadas
    ev_deg = df.loc[ev_mask, [lat_event_col, lon_event_col]].to_numpy(dtype=float)
    bar_deg = df_bares_valid[[lat_bar_col, lon_bar_col]].to_numpy(dtype=float)
    ev_rad = np.radians(ev_deg)
    bar_rad = np.radians(bar_deg)

    # BallTree
    tree = BallTree(bar_rad, metric="haversine")

    # Conteo de bares en radios
    for r_m in radios_m:
        r_km = r_m / 1000.0
        r_rad = r_km / 6371.0  # radio de la Tierra en km

        counts_valid = tree.query_radius(ev_rad, r=r_rad, count_only=True)

        counts = np.zeros(len(df), dtype=int)
        counts[ev_mask.to_numpy()] = counts_valid

        if r_m == 1000:
            df["n_bares_1km"] = counts
        else:
            df[f"n_bares_{r_m}m"] = counts

        if compute_density:
            area_km2 = np.pi * (r_km ** 2)
            df[f"densidad_bares_{r_m}m_km2"] = counts / area_km2

    # Bar más cercano: distancia + nombre (+ id)
    if compute_nearest:
        # dist_rad: (n_eventos_validos, 1), ind: índices en df_bares_valid
        dist_rad, ind = tree.query(ev_rad, k=1)
        dist_m_valid = (dist_rad.flatten() * 6371.0) * 1000.0

        # Vector completo alineado con df
        dist_m_full = np.full(len(df), np.nan, dtype=float)
        dist_m_full[ev_mask.to_numpy()] = dist_m_valid
        df["distancia_bar_cercano_m"] = dist_m_full

        # Nombre del bar más cercano
        nearest_idx_valid = ind.flatten()
        nombres_valid = df_bares_valid.iloc[nearest_idx_valid][bar_name_col].astype(str).values
        nombres_full = np.full(len(df), np.nan, dtype=object)
        nombres_full[ev_mask.to_numpy()] = nombres_valid
        df["nombre_bar_cercano"] = nombres_full

        # Opcional: id del bar más cercano
        if bar_id_col is not None and bar_id_col in df_bares_valid.columns:
            ids_valid = df_bares_valid.iloc[nearest_idx_valid][bar_id_col].values
            ids_full = np.full(len(df), np.nan, dtype=object)
            ids_full[ev_mask.to_numpy()] = ids_valid
            df["id_bar_cercano"] = ids_full

    return df


# 6. Crear nuevas features combinadas
# 6.1 Ratio bares / delitos
def crear_ratio_bares_delitos(
    df,
    columna_bares="densidad_bares_km2",
    columna_delitos="densidad_delitos_km2",
    nombre_nueva="ratio_bares_delitos"
):
    epsilon = 1e-6
    df[nombre_nueva] = df[columna_bares] / (df[columna_delitos] + epsilon)
    return df


# 6.2 Diferencia bares - delitos
def crear_diferencia_bares_delitos(
    df,
    columna_bares="densidad_bares_km2",
    columna_delitos="densidad_delitos_km2",
    nombre_nueva="diff_bares_delitos"
):
    df[nombre_nueva] = df[columna_bares] - df[columna_delitos]
    return df

# 6.3 Índice de riesgo combinado
def crear_indice_riesgo_combinado(
    df,
    columna_bares="densidad_bares_km2",
    columna_delitos="densidad_delitos_km2",
    columna_distancia="distancia_bar_cercano_m",
    nombre_nuevo="indice_riesgo"
):
    epsilon = 1e-6
    df[nombre_nuevo] = (
        df[columna_bares] * df[columna_delitos]
    ) / (df[columna_distancia] + epsilon)
    return df

# 6.4 Densidad relativa bares / delitos
def crear_densidad_relativa(
    df,
    columna_bares="densidad_bares_km2",
    columna_delitos="densidad_delitos_km2",
    nombre_nueva="densidad_relativa"
):
    epsilon = 1e-6
    df[nombre_nueva] = df[columna_bares] / (df[columna_delitos] + epsilon)
    return df

# 7. Densidad delictiva alrededor de cada punto
def compute_densidad_delictiva(df: pd.DataFrame,
                               lat_col: str = "latitud",
                               lon_col: str = "longitud",
                               radio_km: float = 1.0,
                               include_self: bool = True) -> pd.DataFrame:
    """
    Densidad delictiva = número de eventos dentro de un radio (km) alrededor de cada punto.
    Usa BallTree + métrica haversine (coordenadas en radianes) y cálculo vectorizado.

    Params
    ------
    include_self : si True, cuenta al propio punto; si False, resta 1 al conteo.
    """

    # Asegurar numérico y máscara válida
    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
    valid_mask = df[lat_col].notna() & df[lon_col].notna()

    # Si no hay suficientes puntos válidos, devolver ceros
    if valid_mask.sum() == 0:
        df["densidad_delictiva_1km"] = 0
        return df

    # Coordenadas en radianes como matriz NumPy (n, 2) de floats
    coords_deg = df.loc[valid_mask, [lat_col, lon_col]].to_numpy(dtype=float)
    coords_rad = np.radians(coords_deg)

    # BallTree en haversine; radio en radianes
    tree = BallTree(coords_rad, metric="haversine")
    radio = radio_km / 6371.0

    # Conteo vectorizado de vecinos dentro del radio
    counts_valid = tree.query_radius(coords_rad, r=radio, count_only=True)

    # Excluir el propio punto 
    if not include_self:
        counts_valid = counts_valid - 1
        counts_valid[counts_valid < 0] = 0

    # Colocar resultados a la serie completa
    counts = np.zeros(len(df), dtype=np.int64)
    counts[valid_mask.to_numpy()] = counts_valid
    df["densidad_delictiva_1km"] = counts

    print(f"  Densidad delictiva calculada en radio ≈ {radio_km} km (include_self={include_self}).")
    return df

# 8. Distancia al centro de CDMX
def calc_distancia_centro(df: pd.DataFrame,
                          lat_col: str = "latitud",
                          lon_col: str = "longitud",
                          lat_centro: float = 19.432608,
                          lon_centro: float = -99.133209) -> pd.DataFrame:
    """
    Calcula la distancia (en km) desde cada punto al centro de CDMX.
    Usa la fórmula del haversine.
    """

    R = 6371  # radio de la Tierra (km)

    lat1 = np.radians(df[lat_col])
    lon1 = np.radians(df[lon_col])
    lat2 = radians(lat_centro)
    lon2 = radians(lon_centro)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    df["distancia_centro_cdmx"] = R * c
    return df

# -------------------------------------------------------------------
# Funciones para Feature Engineering 
# -------------------------------------------------------------------
# 1. Extracción de features temporales
def extract_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extrae características temporales a partir de las columnas
    'fecha_inicio' y 'hora_inicio'.

    Variables generadas:
    - noche_00_06 (bool)
    - noche_finde_00_06 (bool)
    - dia_semana (0=lunes ... 6=domingo)
    - hora (0-23)
    """

    # 1. Asegurar que fecha y hora estén en formato datetime 
    df["fecha_inicio"] = pd.to_datetime(df["fecha_inicio"], errors="coerce", dayfirst=True)
    df["fecha_hecho"] = pd.to_datetime(df["fecha_hecho"], errors="coerce", dayfirst=True)

    # Procesar hora si está como string tipo '12:30:00'
    df["hora_inicio"] = pd.to_datetime(df["hora_inicio"], format="%H:%M:%S", errors="coerce").dt.hour
    df["hora_hecho"] = pd.to_datetime(df["hora_hecho"], format="%H:%M:%S", errors="coerce").dt.hour

    # 2. Variables básicas temporales 
    df["anio_inicio"] = df["anio_inicio"].astype("Int64", errors="ignore")
    df["anio_hecho"] = df["anio_hecho"].astype("Int64", errors="ignore")

    df["mes_hecho_num"] = map_month_to_number(df, col="mes_hecho")["mes_hecho"].astype("Int64")

    df["dia_semana"] = df["fecha_hecho"].dt.dayofweek.astype("Int64")   # 0=Lunes, 6=Domingo
    df["hora"] = df["hora_hecho"].astype("float").fillna(0).astype(int)

    # 3. Fin de semana 
    df["fin_de_semana"] = df["dia_semana"].isin([4, 5, 6])  # 4=Viernes, 5=Sábado, 6=Domingo

    # 5. NUEVAS features
    # 00:00 <= hora < 06:00
    df["noche_00_06"] = (df["hora"] >= 0) & (df["hora"] < 6)

    # Madrugada fin de semana (Viernes, Sábado o Domingo) en 00:00–06:00
    df["noche_finde_00_06"] = df["noche_00_06"] & df["dia_semana"].isin([4, 5, 6])

    return df


# 2. Extracción de features espaciales
def extract_spatial_features(df: pd.DataFrame,
                             gdf_cuad: gpd.GeoDataFrame,
                             gdf_cuad_m: gpd.GeoDataFrame,
                             gdf_bares: gpd.GeoDataFrame,
                             radios_bares_m: tuple = (1000,),
                             radio_km: float = 1.0) -> pd.DataFrame:
    """
    Construye las features espaciales clave para el clustering:

    Variables generadas:
    - latitud, longitud (ya existentes)
    - alcaldia_hecho (asegurada como string)
    - id_cuadrante (asignado vía overlay)
    - densidad_delictiva_1km (conteo en radio 1 km)
    - distancia_bar_m (distancia al bar más cercano)
    - distancia_centro_cdmx (distancia al centro geográfico de CDMX)
    - n_bares_1km (total por cuadrante)
    - densidad_bares_km2 (densidad de bares por km²)
    - area_km2 (área del cuadrante)
    """

    # =========================================================
    # 1. Limpieza inicial
    # =========================================================
    df["latitud"] = pd.to_numeric(df["latitud"], errors="coerce")
    df["longitud"] = pd.to_numeric(df["longitud"], errors="coerce")

    # =========================================================
    # 2. Asignar cuadrante
    # =========================================================
    df = assign_quadrant_id(df, gdf_cuad)

    # =========================================================
    # 3. Densidad de bares alrededor (1 km) y distancia al bar más cercano
    # =========================================================
    df = compute_bars_around_delitos(
        df_events=df,
        df_bares=gdf_bares,
        lat_event_col="latitud",
        lon_event_col="longitud",
        lat_bar_col="latitud_establecimiento",
        lon_bar_col="longitud_establecimiento",
        radios_m=radios_bares_m,
        compute_nearest=True,
        bar_name_col="nombre", 
        bar_id_col=None
    )

    # =========================================================
    # 4. Densidad de bares y delitos por cuadrante
    # =========================================================
    # (Aqui generamos id_cuadrante, n_bares_cuadrante, area_km2, densidad_bares_km2)
    bars_by_quad = quadrant_bar_density(gdf_cuad_m, gdf_bares)
    df = df.merge(bars_by_quad, on="id_cuadrante", how="left")

    #4.1 Densidad delictiva por cuadrante
    # Aqui generamos: id_cuadrante, n_delitos_cuadrante, area_km2, densidad_delitos_km2
    crimes_by_quad = quadrant_crime_density(
        df_events_with_quad=df,
        gdf_cuad_m=gdf_cuad_m
    )

    df = df.merge(crimes_by_quad, on="id_cuadrante", how="left")


    # =========================================================
    # 5. Distancia al centro de la CDMX
    # =========================================================
    df = calc_distancia_centro(df)

    # =========================================================
    # 6. Densidad delictiva local (radio 1 km)
    # =========================================================
    df = compute_densidad_delictiva(df, radio_km=radio_km)

    # 6.1 Crear ratio bares/delitos
    df = crear_ratio_bares_delitos(df, columna_bares='n_bares_1km', columna_delitos='densidad_delictiva_1km', nombre_nueva='ratio_bares_delitos')

    # 6.2 Diferencia
    df = crear_diferencia_bares_delitos(df)

    # 6.3 Índice de riesgo combinado
    df = crear_indice_riesgo_combinado(df)

    # 6.4 Densidad relativa
    df = crear_densidad_relativa(df)

    # =========================================================
    # 7. Ajustes finales
    # =========================================================
    df["alcaldia_hecho"] = df["alcaldia_hecho"].astype("string")

    print("Features espaciales generadas correctamente (sin geo-clusters).")

    return df



# -------------------------------------------------------------------
# Funciones auxiliares para clustering
# -------------------------------------------------------------------

# 1. Assert_required_columns:
"""
Esta función verifica que un DataFrame contenga todas las columnas requeridas,
"""
def assert_required_columns(
    df: pd.DataFrame,
    required: Sequence[str],
    context: str = "dataset"
) -> None:
    """
    Verifica que el DataFrame contenga todas las columnas requeridas.
    Lanza AssertionError con mensaje amigable si falta alguna.

    Parameters
    df : DataFrame
    required : lista/tupla de columnas requeridas
    context : descripción corta para el mensaje de error
    """
    missing = [c for c in required if c not in df.columns]
    assert len(missing) == 0, (
        f"[{context}] Faltan columnas requeridas: {missing}. "
        f"Columnas disponibles: {list(df.columns)}"
)


# 2. Get_local_crs:
"""
Esta función genera un sistema de referencia de coordenadas (CRS) local centrado especficamente en la 
Ciudad de México.
"""

def get_local_crs(
    center_lat: float,
    center_lon: float,
    method: str = "aeqd"
) -> str:
    """
    Devuelve un CRS local (proj4) centrado en (center_lat, center_lon).
    Métodos:
      - "aeqd": Azimuthal Equidistant (bueno para distancias radiales)
      - "laea": Lambert Azimuthal Equal-Area (áreas)
      - "lcc" : Lambert Conformal Conic (regional, latitudes medias)
    Nota:
      Elegimos 'aeqd' por simplicidad para distancias euclídeas locales.
    """
    method = method.lower()
    assert method in {"aeqd", "laea", "lcc"}, "Método CRS no soportado."
    if method == "aeqd":
        proj4 = f"+proj=aeqd +lat_0={center_lat} +lon_0={center_lon} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    elif method == "laea":
        proj4 = f"+proj=laea +lat_0={center_lat} +lon_0={center_lon} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    else:  # lcc
        # Dos paralelos estándar razonables alrededor de la latitud central
        lat1 = center_lat - 2.0
        lat2 = center_lat + 2.0
        proj4 = (
            f"+proj=lcc +lat_1={lat1} +lat_2={lat2} "
            f"+lat_0={center_lat} +lon_0={center_lon} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
        )
    return proj4

# 3. Ajustar K-Means
def fit_kmeans(
    X: np.ndarray,
    k: int,
    use_minibatch: bool = True,
    random_state: int = 42,
    n_init: int | str = "auto",
    max_iter: int = 300,
    batch_size: int = 2048,
) -> Tuple[object, np.ndarray, np.ndarray]:
    """
    Entrena K-Means (o MiniBatchKMeans) y devuelve modelo, etiquetas y centroides.
    """
    if use_minibatch:
        km = MiniBatchKMeans(
            n_clusters=k,
            random_state=random_state,
            n_init=n_init,
            batch_size=batch_size,
            max_iter=max_iter,
            verbose=0,
        )
    else:
        km = KMeans(
            n_clusters=k,
            random_state=random_state,
            n_init=n_init,
            max_iter=max_iter,
            verbose=0,
        )
    labels = km.fit_predict(X)
    centroids = km.cluster_centers_
    return km, labels, centroids

# 4. Métricas internas seguras
# 4.1 Silhouette
def _safe_silhouette(X: np.ndarray, labels: np.ndarray, random_state: Optional[int] = None, sample_size: Optional[int] = None) -> float:
    """
    Calcula Silhouette de forma segura, con submuestreo opcional para acelerar.
    Devuelve np.nan si no se puede calcular (p.ej. un único cluster o un cluster vacío).
    """
    unique = np.unique(labels)
    if unique.size < 2 or unique.size > X.shape[0] - 1:
        return float("nan")

    if sample_size is not None and X.shape[0] > sample_size:
        rng = check_random_state(random_state)
        idx = rng.choice(X.shape[0], size=sample_size, replace=False)
        X_eval = X[idx]
        y_eval = labels[idx]
    else:
        X_eval = X
        y_eval = labels

    try:
        return float(silhouette_score(X_eval, y_eval, metric="euclidean"))
    except Exception:
        return float("nan")

# 4.2 Davies–Bouldin
def _safe_davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Calcula Davies–Bouldin; devuelve np.nan si no se puede calcular.
    """
    unique = np.unique(labels)
    if unique.size < 2:
        return float("nan")
    try:
        return float(davies_bouldin_score(X, labels))
    except Exception:
        return float("nan")

# 4.3 Calinski–Harabasz
def _safe_calinski_harabasz(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Calcula Calinski–Harabasz; devuelve np.nan si no se puede calcular.
    """
    unique = np.unique(labels)
    if unique.size < 2:
        return float("nan")
    try:
        return float(calinski_harabasz_score(X, labels))
    except Exception:
        return float("nan")

# 4.4 Métricas internas combinadas
def compute_internal_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    random_state: Optional[int] = None,
    silhouette_sample_size: Optional[int] = 10000,
) -> Dict[str, float]:
    """
    Métricas internas estándar para evaluar un clustering.

    Parameters
    ----------
    X : array [n_samples, 2] (x_m, y_m)
    labels : etiquetas de cluster
    silhouette_sample_size : límite superior de muestras para calcular Silhouette

    Returns
    -------
    dict: {'silhouette': float, 'dbi': float, 'chi': float}
    """
    sil = _safe_silhouette(X, labels, random_state=random_state, sample_size=silhouette_sample_size)
    dbi = _safe_davies_bouldin(X, labels)
    chi = _safe_calinski_harabasz(X, labels)
    return {"silhouette": sil, "dbi": dbi, "chi": chi}


# 5. Bootstrap para estabilidad de K-Means
# 5.1 Etiquetas desde modelo
def _labels_from_model(model, X: np.ndarray) -> np.ndarray:
    """
    Asigna clusters a X con el modelo entrenado (via predict).
    """
    return model.predict(X)

# 5.2 Bootstrap K-Means stability con ARI
def bootstrap_kmeans_stability(
    X: np.ndarray,
    k: int,
    n_boot: int = 10,
    sample_frac: float = 0.8,
    random_state: int = 42,
    use_minibatch: bool = True,
    n_init: int | str = "auto",
    max_iter: int = 300,
    batch_size: int = 2048,
) -> Dict[str, float]:
    """
    Estima la estabilidad de K-Means via bootstrap con ARI:
      - Entrena un modelo de referencia en el 100% de X.
      - Para cada bootstrap:
          * toma una submuestra (80% por defecto),
          * entrena un nuevo modelo,
          * compara etiquetas del modelo referencia vs. bootstrap EN LA SUBMUESTRA
            usando Adjusted Rand Index (ARI, invariante a permutaciones de etiquetas).

    Returns
    -------
    dict: {'mean_ari': float, 'std_ari': float}
    """
    rng = check_random_state(random_state)

    # Modelo de referencia (full data)
    ref_model, _, _ = fit_kmeans(
        X, k,
        use_minibatch=use_minibatch,
        random_state=random_state,
        n_init=n_init,
        max_iter=max_iter,
        batch_size=batch_size,
    )
    ref_labels_full = _labels_from_model(ref_model, X)

    aris = []
    n = X.shape[0]
    m = int(np.clip(int(sample_frac * n), 2 * k, n))  # asegura > 2k puntos para robustez

    for b in range(n_boot):
        idx = rng.choice(n, size=m, replace=False)
        Xb = X[idx]

        boot_model, _, _ = fit_kmeans(
            Xb, k,
            use_minibatch=use_minibatch,
            random_state=rng.randint(0, 10_000_000),
            n_init=n_init,
            max_iter=max_iter,
            batch_size=batch_size,
        )
        # Etiquetas comparables en el mismo subconjunto
        y_ref = ref_labels_full[idx]
        y_boot = _labels_from_model(boot_model, Xb)
        ari = adjusted_rand_score(y_ref, y_boot)
        aris.append(ari)

    aris = np.asarray(aris, dtype=float)
    return {"mean_ari": float(np.nanmean(aris)), "std_ari": float(np.nanstd(aris, ddof=1) if len(aris) > 1 else 0.0)}

# 6. Selección de K óptimo con score compuesto
# 6.1 Normalización min-max
def _normalize_series(s: pd.Series, higher_is_better: bool) -> pd.Series:
    """
    Min–max normalization. Si 'higher_is_better' es False, invierte el sentido.
    Devuelve NaN si varianza cero; caller debe manejar NaN.
    """
    s = s.copy()
    if not higher_is_better:
        s = -s
    s_min, s_max = s.min(), s.max()
    if not np.isfinite(s_min) or not np.isfinite(s_max) or np.isclose(s_min, s_max):
        return pd.Series(np.nan, index=s.index)
    return (s - s_min) / (s_max - s_min)

# 6.2 Selección de K con score compuesto
def select_best_k(
    df_metrics: pd.DataFrame,
    weights: Dict[str, float] = None,
    add_column: bool = True
) -> int:
    """
    Selecciona K mediante un score compuesto.
    Por defecto, pondera Silhouette y ARI de manera balanceada.

    weights por defecto:
      - silhouette: 0.40 (↑ mejor)
      - mean_ari  : 0.40 (↑ mejor)
      - chi       : 0.15 (↑ mejor)
      - dbi       : 0.05 (↓ mejor)

    Devuelve:
      - best_k (y añade 'composite_score' si add_column=True)
    """
    if weights is None:
        weights = {"silhouette": 0.40, "mean_ari": 0.40, "chi": 0.15, "dbi": 0.05}

    df = df_metrics.copy()

    # Normalizaciones (min-max)
    nsil = _normalize_series(df["silhouette"], higher_is_better=True)
    nari = _normalize_series(df["mean_ari"], higher_is_better=True)
    nchi = _normalize_series(df["chi"], higher_is_better=True)
    ndbi = _normalize_series(df["dbi"], higher_is_better=False)

    comp = (
        weights.get("silhouette", 0) * nsil.fillna(0) +
        weights.get("mean_ari", 0)  * nari.fillna(0) +
        weights.get("chi", 0)       * nchi.fillna(0) +
        weights.get("dbi", 0)       * ndbi.fillna(0)
    )

    if add_column:
        df["composite_score"] = comp
        # Devuelve el K del máximo score compuesto
        best_k = int(df.loc[df["composite_score"].idxmax(), "k"])
        # Empata con CH como desempate secundario si hay NaNs generalizados
        if not np.isfinite(df["composite_score"].max()):
            best_k = int(df.loc[df["chi"].idxmax(), "k"])
        return best_k
    else:
        # Si no se añade columna, solo devuelve mejor K por comp
        if np.all(~np.isfinite(comp)):
            return int(df.loc[df["chi"].idxmax(), "k"])
        return int(df.loc[comp.idxmax(), "k"])
    

# 7. Construcción de matriz X con pesos
def _build_matrix(
    df: pd.DataFrame,
    feature_cols: List[str],
    col_weights: Optional[Dict[str, float]] = None
) -> Tuple[np.ndarray, List[str]]:
    """Arma la matriz X (float), respeta el orden, y aplica pesos por columna si se indican."""
    used = [c for c in feature_cols if c in df.columns]
    X = df[used].to_numpy(dtype=float)

    # Reponderación opcional por columna (antes del escalado)
    if col_weights:
        w = np.ones(X.shape[1], dtype=float)
        pos = {c: i for i, c in enumerate(used)}
        for c, val in col_weights.items():
            if c in pos:
                w[pos[c]] = float(val)
        X = X * w
    return X, used

# -------------------------------------------------------------------
# Funciones  para clustering
# -------------------------------------------------------------------
# 1. Project_to_local_meters:
"""
Esta función nos ayuda a convertir coordenadas geográficas (WGS84) a un sistema de coordenadas local en metros
lo cual es útil para cálculos de distancia precisos en análisis espaciales. Para KMEANS es importante trabajar
con distancias euclidianas en unidades consistentes como metros.
"""
def project_to_local_meters(
    df: pd.DataFrame,
    lat_col: str = "latitud",
    lon_col: str = "longitud",
    center_lat: float = 19.4326,
    center_lon: float = -99.1332,
    method: str = "aeqd",
    x_name: str = "x_m",
    y_name: str = "y_m",
    inplace: bool = False
) -> pd.DataFrame:
    """
    Proyecta columnas de lat/lon (WGS84) a coordenadas en metros en un CRS local.

    Parameters
    ----------
    df : DataFrame con lat_col, lon_col
    center_lat, center_lon : centro del CRS local
    method : 'aeqd' | 'laea' | 'lcc'
    x_name, y_name : nombres de columnas a crear
    inplace : si True, modifica df; si False, retorna copia

    Returns
    -------
    DataFrame con columnas [x_name, y_name] en metros.

    Raises
    ------
    ImportError si pyproj no está disponible.
    AssertionError si faltan columnas o hay tipos incompatibles.
    """
    assert_required_columns(df, [lat_col, lon_col], context="project_to_local_meters")

    if not _PYPROJ_AVAILABLE:
        raise ImportError(
            "pyproj no está disponible. Instala con `pip install pyproj` para usar proyección local."
        )

    crs_src = CRS.from_epsg(4326)  # WGS84
    crs_dst = CRS.from_proj4(get_local_crs(center_lat, center_lon, method=method))
    transformer = Transformer.from_crs(crs_src, crs_dst, always_xy=True)

    # pyproj espera lon, lat
    xs, ys = transformer.transform(df[lon_col].values, df[lat_col].values)

    if inplace:
        df[x_name] = xs
        df[y_name] = ys
        return df
    else:
        out = df.copy()
        out[x_name] = xs
        out[y_name] = ys
        return out
    
# 2. Encontrar el K óptimo para K-Means
def search_kmeans_k(
    df: pd.DataFrame,
    x_col: str = "x_m",
    y_col: str = "y_m",
    feature_cols: Optional[List[str]] = None,
    k_list: List[int] = (8, 12, 16, 20, 24, 28, 32),
    use_minibatch: bool = True,
    random_state: int = 42,
    n_init: int | str = "auto",
    max_iter: int = 300,
    batch_size: int = 2048,
    silhouette_sample_size: Optional[int] = 10000,
    n_boot: int = 10,
    sample_frac: float = 0.8,
    weights: Dict[str, float] = None,
    no_scale_cols: Optional[List[str]] = None,   # ⭐ NUEVO
) -> Tuple[pd.DataFrame, int]:
    """
    Busca K óptimo para K-Means:
      - Construye X desde feature_cols o (x_col, y_col).
      - Escala con StandardScaler (solo columnas seleccionadas).
      - Calcula métricas internas y estabilidad por bootstrap.
      - Devuelve df_metrics y K recomendado.
    """
    if no_scale_cols is None:
        no_scale_cols = []

    # 1) Construcción de X y lista de columnas usadas
    if feature_cols is None:
        assert x_col in df.columns and y_col in df.columns, f"Faltan columnas {x_col}/{y_col}"
        used_cols = [x_col, y_col]
    else:
        missing = [c for c in feature_cols if c not in df.columns]
        assert len(missing) == 0, f"Faltan columnas en df: {missing}"
        used_cols = feature_cols

    X_raw = df[used_cols].to_numpy(dtype=float)

    # 2) Limpieza de filas con valores no finitos
    mask = np.isfinite(X_raw).all(axis=1)
    X_raw = X_raw[mask]

    # 3) Separar columnas a escalar vs NO escalar
    scale_mask = [col not in no_scale_cols for col in used_cols]
    noscale_mask = [col in no_scale_cols for col in used_cols]

    X_to_scale = X_raw[:, scale_mask]
    X_no_scale = X_raw[:, noscale_mask]

    # 4) Escalado SOLO en las columnas seleccionadas
    if X_to_scale.shape[1] > 0:
        scaler = StandardScaler().fit(X_to_scale)
        X_scaled = scaler.transform(X_to_scale)
    else:
        # por si, en algún caso raro, todas están en no_scale_cols
        X_scaled = np.empty((X_raw.shape[0], 0))

    # 5) Reconstruir matriz final: [scaled | no_scaled]
    if X_no_scale.shape[1] > 0:
        X = np.concatenate([X_scaled, X_no_scale], axis=1)
    else:
        X = X_scaled

    rng = check_random_state(random_state)

    rows = []
    for k in k_list:
        model, labels, _ = fit_kmeans(
            X, k,
            use_minibatch=use_minibatch,
            random_state=random_state,
            n_init=n_init,
            max_iter=max_iter,
            batch_size=batch_size,
        )
        m = compute_internal_metrics(
            X, labels,
            random_state=random_state,
            silhouette_sample_size=silhouette_sample_size
        )
        stab = bootstrap_kmeans_stability(
            X, k,
            n_boot=n_boot,
            sample_frac=sample_frac,
            random_state=random_state,
            use_minibatch=use_minibatch,
            n_init=n_init,
            max_iter=max_iter,
            batch_size=batch_size,
        )
        rows.append({
            "k": int(k),
            "silhouette": m["silhouette"],
            "dbi": m["dbi"],
            "chi": m["chi"],
            "mean_ari": stab["mean_ari"],
            "std_ari": stab["std_ari"],
        })

    df_metrics = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)
    best_k = select_best_k(df_metrics, weights=weights, add_column=True)
    return df_metrics, best_k

# 3. Entrenar K-Means final
def train_final_kmeans(
    df: pd.DataFrame,
    feature_cols: List[str],
    k: int,
    use_minibatch: bool = True,
    random_state: int = 42,
    n_init: int | str = "auto",
    max_iter: int = 300,
    batch_size: int = 2048,
    col_weights: Optional[Dict[str, float]] = None,
    no_scale_cols: Optional[List[str]] = None  
) -> Tuple[object, StandardScaler, np.ndarray, List[str]]:

    if no_scale_cols is None:
        no_scale_cols = []

    # -------------------------
    # 1) Construcción de matriz
    # -------------------------
    X_raw, used_cols = _build_matrix(df, feature_cols, col_weights=col_weights)

    # Limpieza de NaN
    mask = np.isfinite(X_raw).all(axis=1)
    X_raw = X_raw[mask]
    df_fit = df.loc[mask].copy()

    # ----------------------------------------------------
    # 2) Separar columnas a escalar vs. columnas sin escalar
    # ----------------------------------------------------
    scale_mask = [col not in no_scale_cols for col in used_cols]
    noscale_mask = [col in no_scale_cols for col in used_cols]

    X_to_scale = X_raw[:, scale_mask]
    X_no_scale = X_raw[:, noscale_mask]

    # -------------------------
    # 3) Ajustar scaler SOLO a las columnas seleccionadas
    # -------------------------
    scaler = StandardScaler().fit(X_to_scale)
    X_scaled = scaler.transform(X_to_scale)

    # ----------------------------------------------------
    # 4) Reconstruir matriz final: scaled + not scaled
    # ----------------------------------------------------
    X_final = np.concatenate([X_scaled, X_no_scale], axis=1)

    # -------------------------
    # 5) Entrenar modelo
    # -------------------------
    KM = MiniBatchKMeans if use_minibatch else KMeans
    model = KM(
        n_clusters=k,
        random_state=random_state,
        n_init=n_init,
        max_iter=max_iter,
        batch_size=batch_size if use_minibatch else None,
    ).fit(X_final)

    df.loc[df_fit.index, "cluster_id"] = model.labels_

    # -------------------------
    # 6) Centroides
    # -------------------------
    centroids = model.cluster_centers_
    return model, scaler, centroids, used_cols
    
# 4. Asignar clusters a nuevos datos
def assign_clusters(
    df: pd.DataFrame,
    model: object,
    scaler: StandardScaler,
    used_cols: List[str],
    col_weights: Optional[Dict[str, float]] = None,
    out_col: str = "cluster_id",
    no_scale_cols: Optional[List[str]] = None,   # ⭐ NUEVO
) -> pd.DataFrame:
    """
    Proyecta centroides aprendidos en TRAIN a un nuevo DF (p. ej., TEST).
    - Reconstruye la matriz de features igual que en TRAIN.
    - Aplica el mismo escalado (solo a columnas seleccionadas).
    Devuelve el mismo DF con la columna 'cluster_id' asignada.
    """
    if no_scale_cols is None:
        no_scale_cols = []

    # 1) Construir matriz X_raw con las mismas columnas usadas en TRAIN
    X_raw, _ = _build_matrix(df, used_cols, col_weights=col_weights)

    # 2) Filas válidas (sin NaN/inf)
    valid = np.isfinite(X_raw).all(axis=1)
    labels = np.full(len(df), fill_value=np.nan)

    if valid.any():
        X_valid = X_raw[valid]

        # 3) Separar columnas a escalar vs NO escalar, igual que en train_final_kmeans
        scale_mask = [col not in no_scale_cols for col in used_cols]
        noscale_mask = [col in no_scale_cols for col in used_cols]

        X_to_scale = X_valid[:, scale_mask]
        X_no_scale = X_valid[:, noscale_mask]

        # 4) Aplicar scaler SOLO a las columnas que fueron escaladas en TRAIN
        if X_to_scale.shape[1] > 0:
            X_scaled = scaler.transform(X_to_scale)
        else:
            X_scaled = np.empty((X_valid.shape[0], 0))

        # 5) Reconstruir la misma estructura [scaled | no_scaled]
        if X_no_scale.shape[1] > 0:
            X_final = np.concatenate([X_scaled, X_no_scale], axis=1)
        else:
            X_final = X_scaled

        # 6) Predecir clusters
        labels_valid = model.predict(X_final)
        labels[valid] = labels_valid

    df[out_col] = labels
    return df

# 7. Visualización de la selección de K
def plot_k_selection(
    df_metrics: pd.DataFrame,
    save_dir: str,
    filename_prefix: str = "k_selection"
) -> Dict[str, str]:
    """
    Produce 3 figuras:
      - silhouette_vs_k.png
      - dbi_vs_k.png
      - chi_vs_k.png
    Si existe 'composite_score' la grafica también (composite_vs_k.png).
    """
    os.makedirs(save_dir, exist_ok=True)
    paths = {}

    # Silhouette
    fig = plt.figure(figsize=(6,4))
    plt.plot(df_metrics["k"], df_metrics["silhouette"], marker="o")
    plt.xlabel("K"); plt.ylabel("Silhouette ↑"); plt.title("Silhouette vs K")
    out1 = os.path.join(save_dir, f"{filename_prefix}_silhouette_vs_k.png")
    fig.tight_layout(); fig.savefig(out1, dpi=140); plt.close(fig)
    paths["silhouette"] = out1

    # DBI
    fig = plt.figure(figsize=(6,4))
    plt.plot(df_metrics["k"], df_metrics["dbi"], marker="o")
    plt.xlabel("K"); plt.ylabel("Davies–Bouldin ↓"); plt.title("DBI vs K")
    out2 = os.path.join(save_dir, f"{filename_prefix}_dbi_vs_k.png")
    fig.tight_layout(); fig.savefig(out2, dpi=140); plt.close(fig)
    paths["dbi"] = out2

    # CH
    fig = plt.figure(figsize=(6,4))
    plt.plot(df_metrics["k"], df_metrics["chi"], marker="o")
    plt.xlabel("K"); plt.ylabel("Calinski–Harabasz ↑"); plt.title("CH vs K")
    out3 = os.path.join(save_dir, f"{filename_prefix}_chi_vs_k.png")
    fig.tight_layout(); fig.savefig(out3, dpi=140); plt.close(fig)
    paths["chi"] = out3

    # Composite (si existe)
    if "composite_score" in df_metrics.columns:
        fig = plt.figure(figsize=(6,4))
        plt.plot(df_metrics["k"], df_metrics["composite_score"], marker="o")
        plt.xlabel("K"); plt.ylabel("Score compuesto ↑"); plt.title("Score compuesto vs K")
        out4 = os.path.join(save_dir, f"{filename_prefix}_composite_vs_k.png")
        fig.tight_layout(); fig.savefig(out4, dpi=140); plt.close(fig)
        paths["composite"] = out4

    return paths

# 8. Evaluar consistencia temporal de clusters
def evaluate_temporal_consistency(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    cluster_col: str = "cluster_id",
    category_col: Optional[str] = None,
) -> Dict[str, float]:
    """
    Evalúa estabilidad básica de los clusters entre train y test:
      - Cambio en frecuencia relativa de clusters
      - (opcional) KL-divergence entre distribuciones de categorías por cluster
    """
    from scipy.stats import entropy

    # Distribución de clusters
    p_train = df_train[cluster_col].value_counts(normalize=True).sort_index()
    p_test = df_test[cluster_col].value_counts(normalize=True).reindex(p_train.index, fill_value=0)
    kl_clusters = float(entropy(p_train + 1e-9, p_test + 1e-9))

    out = {"kl_clusters": kl_clusters}

    # Distribución de categorías dentro de clusters (opcional)
    if category_col and category_col in df_train.columns and category_col in df_test.columns:
        kls = []
        for cid in sorted(df_train[cluster_col].unique()):
            p1 = (
                df_train.loc[df_train[cluster_col] == cid, category_col]
                .value_counts(normalize=True)
                .sort_index()
            )
            p2 = (
                df_test.loc[df_test[cluster_col] == cid, category_col]
                .value_counts(normalize=True)
                .reindex(p1.index, fill_value=0)
            )
            kls.append(entropy(p1 + 1e-9, p2 + 1e-9))
        out["kl_categories_mean"] = float(np.mean(kls))
        out["kl_categories_std"] = float(np.std(kls, ddof=1))
    return out


# 9. Visualización de perfiles de cluster
# 9.1 Distancia a centroide
def _compute_distance_to_centroid(
    df: pd.DataFrame,
    centroids_xy: np.ndarray,
    x_col: str = "x_m",
    y_col: str = "y_m",
    cluster_col: str = "cluster_id"
) -> pd.Series:
    """
    Distancia euclídea en metros de cada punto a su centroide asignado.
    """
    assert_required_columns(df, [x_col, y_col, cluster_col], context="_compute_distance_to_centroid")
    arr = df[[x_col, y_col]].to_numpy(float)
    cids = df[cluster_col].to_numpy(int)
    dists = np.linalg.norm(arr - centroids_xy[cids], axis=1)
    return pd.Series(dists, index=df.index, name="dist_to_centroid_m")

# 9.2 Plot de perfiles de cluster
def plot_cluster_profiles(
    df: pd.DataFrame,
    centroids_xy: np.ndarray,
    save_dir: str,
    cluster_col: str = "cluster_id",
    category_col: Optional[str] = None,
    filename_prefix: str = "cluster_profiles"
) -> Dict[str, str]:
    """
    Genera:
      - Boxplot de distancias a centroide por cluster
      - (Opcional) Barras apiladas de composición categórica por cluster
    """
    os.makedirs(save_dir, exist_ok=True)
    # Distancias
    dists = _compute_distance_to_centroid(df, centroids_xy, cluster_col=cluster_col)
    tmp = pd.concat([df[[cluster_col]], dists], axis=1)

    fig = plt.figure(figsize=(10,5))
    tmp.boxplot(column="dist_to_centroid_m", by=cluster_col, grid=False, showfliers=False)
    plt.suptitle(""); plt.title("Distancia a centroide por cluster (m)")
    plt.xlabel("cluster_id"); plt.ylabel("distancia (m)")
    out1 = os.path.join(save_dir, f"{filename_prefix}_distance_boxplot.png")
    fig.tight_layout(); fig.savefig(out1, dpi=150); plt.close(fig)

    paths = {"distance_boxplot": out1}

    # Composición categórica (si aplica)
    if category_col and category_col in df.columns:
        comp = (
            df.groupby(cluster_col)[category_col]
              .value_counts(normalize=True)
              .rename("prop")
              .reset_index()
        )
        # Pivot para barras apiladas
        pv = comp.pivot(index=cluster_col, columns=category_col, values="prop").fillna(0.0)
        ax = pv.plot(kind="bar", stacked=True, figsize=(10,5), legend=True)
        ax.set_xlabel("cluster_id"); ax.set_ylabel("proporción"); ax.set_title("Composición por categoría")
        fig = ax.get_figure()
        out2 = os.path.join(save_dir, f"{filename_prefix}_category_composition.png")
        fig.tight_layout(); fig.savefig(out2, dpi=150); plt.close(fig)
        paths["category_composition"] = out2

    return paths

# 10. Visualización de series temporales por cluster
def plot_cluster_timeseries_inline(
    df: pd.DataFrame,
    date_col: str,
    cluster_col: str = "cluster_id",
    freq: str = "W",
    start_year: int = 2016,
    top_n: int = 8
):
    """
    Agrega y visualiza las series temporales por cluster directamente en notebook.

    - Filtra los datos desde el año 'start_year' en adelante.
    - Muestra el gráfico inline (no guarda archivo).
    """
    assert_required_columns(df, [date_col, cluster_col], context="plot_cluster_timeseries_inline")

    # Asegurar tipo datetime
    if not np.issubdtype(df[date_col].dtype, np.datetime64):
        raise TypeError(f"{date_col} debe ser datetime64[ns]")

    # Filtro temporal
    df_f = df[df[date_col] >= pd.Timestamp(f"{start_year}-01-01")].copy()
    if df_f.empty:
        raise ValueError(f"No hay datos desde el año {start_year} en adelante.")

    # Agregación semanal
    ts_df = (
        df_f.set_index(date_col)
           .groupby(cluster_col)
           .resample(freq)
           .size()
           .rename("count")
           .reset_index()
           .pivot(index=date_col, columns=cluster_col, values="count")
           .fillna(0)
           .sort_index()
    )

    # Selección de clusters más activos
    means = ts_df.mean(axis=0).sort_values(ascending=False)
    top_cols = means.head(min(top_n, ts_df.shape[1])).index.tolist()

    # Plot inline
    fig, ax = plt.subplots(figsize=(10, 5))
    ts_df[top_cols].plot(ax=ax)
    ax.set_title(f"Series temporales semanales por cluster (top {len(top_cols)}) — desde {start_year}")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Conteo de eventos")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    return ts_df  # devuelve el DataFrame agregado para análisis posterior

# 11. Visualización de clusters y centroides en mapa
def plot_clusters_with_centroids_from_model(
    df: pd.DataFrame,
    scaler: StandardScaler,
    centroids_scaled: np.ndarray,
    feature_cols: List[str],
    cluster_labels: np.ndarray,
    lon_col: str = "x_m",
    lat_col: str = "y_m",
    title: str = "Clusters y centroides",
    no_scale_cols: Optional[List[str]] = None,   # ⭐ NUEVO
):
    """
    Visualiza los clusters y sus centroides en un mapa usando los centroides del modelo entrenado.
    Considera que solo algunas columnas fueron escaladas.
    """
    import pandas as pd
    import geopandas as gpd
    from shapely.geometry import Point

    if no_scale_cols is None:
        no_scale_cols = []

    # 1) Separar columnas escaladas vs no escaladas (mismo criterio que en train_final_kmeans)
    scale_cols   = [c for c in feature_cols if c not in no_scale_cols]
    noscale_cols = [c for c in feature_cols if c in no_scale_cols]

    n_scaled = len(scale_cols)

    # 2) Partir centroides: primero las escaladas, luego las no escaladas
    centroids_scaled_part = centroids_scaled[:, :n_scaled]
    centroids_noscale     = centroids_scaled[:, n_scaled:]

    # 3) Invertir solo la parte escalada
    if n_scaled > 0:
        centroids_scaled_inv = scaler.inverse_transform(centroids_scaled_part)
    else:
        centroids_scaled_inv = np.empty_like(centroids_scaled_part)

    # 4) Reconstruir centroides en espacio original
    if centroids_noscale.shape[1] > 0:
        centroids_orig = np.concatenate([centroids_scaled_inv, centroids_noscale], axis=1)
    else:
        centroids_orig = centroids_scaled_inv

    # 5) Crear DataFrame de centroides con columnas en el orden correcto
    df_centroids = pd.DataFrame(centroids_orig, columns=scale_cols + noscale_cols)
    df_centroids["cluster_id"] = range(len(df_centroids))

    # 6) Crear geometría de centroides
    geometry = [Point(xy) for xy in zip(df_centroids[lon_col], df_centroids[lat_col])]
    gdf_centroids = gpd.GeoDataFrame(df_centroids, geometry=geometry)

    # 7) Crear GeoDataFrame de puntos
    geometry_points = [Point(xy) for xy in zip(df[lon_col], df[lat_col])]
    gdf_points = gpd.GeoDataFrame(df.copy(), geometry=geometry_points)
    gdf_points["cluster_id"] = cluster_labels

    # 8) Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    gdf_points.plot(
        column="cluster_id",
        categorical=True,
        legend=True,
        cmap="tab10",
        markersize=50,
        ax=ax,
    )
    gdf_centroids.plot(
        color="black",
        marker="X",
        markersize=200,
        ax=ax,
        label="Centroides",
    )

    for idx, row in gdf_centroids.iterrows():
        ax.annotate(
            f"Cluster {row['cluster_id']}",
            xy=(row["geometry"].x, row["geometry"].y),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=9,
            color="black",
        )

    ax.set_title(title)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    plt.legend()
    plt.show()

# 12 Mapa folium con delitos y bares cercanos (dual: nocturno y finde+nocturno)
# 12.1  Función de proyección inversa
def inverse_project_to_latlon(
    df: pd.DataFrame,
    x_col: str = "x_m",
    y_col: str = "y_m",
    center_lat: float = 19.4326,
    center_lon: float = -99.1332,
    method: str = "aeqd",
    lat_name: str = "lat",
    lon_name: str = "lon",
    inplace: bool = False
) -> pd.DataFrame:
    """
    Convierte coordenadas en metros (CRS local) de vuelta a lat/lon (WGS84).
    Requiere pyproj.
    """
    if not _PYPROJ_AVAILABLE:
        raise ImportError("pyproj no está disponible para inverse_project_to_latlon.")
    assert_required_columns(df, [x_col, y_col], context="inverse_project_to_latlon")

    crs_src = CRS.from_proj4(get_local_crs(center_lat, center_lon, method=method))
    crs_dst = CRS.from_epsg(4326)
    transformer = Transformer.from_crs(crs_src, crs_dst, always_xy=True)

    lons, lats = transformer.transform(df[x_col].values, df[y_col].values)
    if inplace:
        df[lat_name] = lats
        df[lon_name] = lons
        return df
    out = df.copy()
    out[lat_name] = lats
    out[lon_name] = lons
    return out

# 12.2 Mapa folium dual: nocturno y finde+nocturno
def make_cluster_map_dual_weekend2(
    df_points: pd.DataFrame,
    centroids_xy: np.ndarray,
    center_lat: float = 19.4326,
    center_lon: float = -99.1332,
    crs_method: str = "aeqd",
    cluster_col: str = "cluster_id",
    lat_col_out: str = "lat",
    lon_col_out: str = "lon",
    max_points: int = 5000,
    random_state: int = 42,
    # ---- bares y radio ----
    df_bares: pd.DataFrame | None = None,
    bares_x_col: str = "x_m",
    bares_y_col: str = "y_m",
    bares_name_col: str = "Nombre",
    buffer_radius_m: float = 1000.0,
    # ---- columnas de info de delitos ----
    date_col: str = "fecha_hecho",
    hour_col: str = "hora_hecho",
    category_col: str = "categoria_delito",
    dist_bar_col: str = "distancia_bar_cercano_m",
    # ---- banderas nocturnas ----
    night_flag_col: str = "noche_00_06",          # nocturno general
    night_weekend_flag: str = "noche_finde_00_06" # nocturno + fin de semana
):
    assert_required_columns(
        df_points,
        ["x_m", "y_m", cluster_col, date_col, hour_col, category_col,
         dist_bar_col, night_flag_col, night_weekend_flag],
        context="make_cluster_map_dual_weekend2"
    )

    # 1) Qué delitos caen dentro de 1 km de algún centroide
    pts_xy = df_points[["x_m", "y_m"]].to_numpy()
    k = centroids_xy.shape[0]

    mask_points_in_any = np.zeros(len(df_points), dtype=bool)
    for i in range(k):
        cx, cy = centroids_xy[i]
        dist2 = (pts_xy[:, 0] - cx)**2 + (pts_xy[:, 1] - cy)**2
        mask_points_in_any |= dist2 <= buffer_radius_m**2

    df_points_in_zones = df_points.loc[mask_points_in_any].copy()

    # subconjuntos
    df_points_night = df_points_in_zones[df_points_in_zones[night_flag_col] > 0].copy()
    df_points_weekend_night = df_points_in_zones[df_points_in_zones[night_weekend_flag] > 0].copy()

    # 2) Bares dentro de zonas (opcional)
    if df_bares is not None:
        bares_xy = df_bares[[bares_x_col, bares_y_col]].to_numpy()
        mask_bares_in_any = np.zeros(len(df_bares), dtype=bool)
        for i in range(k):
            cx, cy = centroids_xy[i]
            dist2_b = (bares_xy[:, 0] - cx)**2 + (bares_xy[:, 1] - cy)**2
            mask_bares_in_any |= dist2_b <= buffer_radius_m**2
        df_bares_in_zones = df_bares.loc[mask_bares_in_any].copy()
    else:
        df_bares_in_zones = None

    # 3) Helper para convertir a lat/lon
    def to_latlon(df, add_cluster_col: bool = False):
        tmp = inverse_project_to_latlon(
            df, x_col="x_m", y_col="y_m",
            center_lat=center_lat, center_lon=center_lon, method=crs_method,
            lat_name=lat_col_out, lon_name=lon_col_out, inplace=False
        )
        if add_cluster_col and (cluster_col in df.columns):
            tmp[cluster_col] = df[cluster_col].values
        return tmp

    # muestreo para rendimiento
    df_pts_all = df_points_in_zones.copy()
    if len(df_pts_all) > max_points:
        df_pts_all = df_pts_all.sample(max_points, random_state=random_state)

    # convertir a lat/lon
    pts_all_latlon      = to_latlon(df_pts_all, add_cluster_col=True)
    pts_night_latlon    = to_latlon(df_points_night, add_cluster_col=True)
    pts_weekend_latlon  = to_latlon(df_points_weekend_night, add_cluster_col=True)
    cent_df             = to_latlon(pd.DataFrame(centroids_xy, columns=["x_m", "y_m"]), add_cluster_col=False)
    bares_latlon        = to_latlon(df_bares_in_zones, add_cluster_col=False) if df_bares_in_zones is not None else None

    # 4) Construir mapa folium
    try:
        import folium
        from folium.plugins import MarkerCluster

        fmap = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="CartoDB positron")

        # --- Delitos totales ---
        mc_all = MarkerCluster(name="Delitos en zonas (todos)")
        for _, r in pts_all_latlon.iterrows():
            fecha = r.get(date_col, "")
            hora  = r.get(hour_col, "")
            cat   = r.get(category_col, "")
            dist  = r.get(dist_bar_col, np.nan)
            popup = (
                f"<b>Cluster:</b> {r.get(cluster_col, '')}<br>"
                f"<b>Fecha:</b> {fecha}<br>"
                f"<b>Hora:</b> {hora}<br>"
                f"<b>Categoría:</b> {cat}<br>"
                f"<b>Dist. bar cercano:</b> {dist:.1f} m"
                if pd.notnull(dist) else
                f"<b>Cluster:</b> {r.get(cluster_col, '')}<br>"
                f"<b>Fecha:</b> {fecha}<br>"
                f"<b>Hora:</b> {hora}<br>"
                f"<b>Categoría:</b> {cat}"
            )
            folium.CircleMarker(
                location=[r[lat_col_out], r[lon_col_out]],
                radius=2, color="#666666", fill=True,
                fill_color="#666666", fill_opacity=0.5,
                popup=popup
            ).add_to(mc_all)
        mc_all.add_to(fmap)

        # --- Nocturnos (00–06) ---
        mc_night = MarkerCluster(name="Delitos nocturnos (00-06)")
        for _, r in pts_night_latlon.iterrows():
            fecha = r.get(date_col, "")
            hora  = r.get(hour_col, "")
            cat   = r.get(category_col, "")
            dist  = r.get(dist_bar_col, np.nan)
            popup = (
                f"<b>Cluster:</b> {r.get(cluster_col, '')}<br>"
                f"<b>Fecha:</b> {fecha}<br>"
                f"<b>Hora:</b> {hora}<br>"
                f"<b>Categoría:</b> {cat}<br>"
                f"<b>Nocturno:</b> Sí<br>"
                f"<b>Dist. bar cercano:</b> {dist:.1f} m"
            )
            folium.CircleMarker(
                location=[r[lat_col_out], r[lon_col_out]],
                radius=3, color="red", fill=True,
                fill_color="red", fill_opacity=0.7,
                popup=popup
            ).add_to(mc_night)
        mc_night.add_to(fmap)

        # --- Nocturnos fin de semana ---
        mc_weekend = MarkerCluster(name="Delitos nocturnos fin de semana")
        for _, r in pts_weekend_latlon.iterrows():
            fecha = r.get(date_col, "")
            hora  = r.get(hour_col, "")
            cat   = r.get(category_col, "")
            dist  = r.get(dist_bar_col, np.nan)
            popup = (
                f"<b>Cluster:</b> {r.get(cluster_col, '')}<br>"
                f"<b>Fecha:</b> {fecha}<br>"
                f"<b>Hora:</b> {hora}<br>"
                f"<b>Categoría:</b> {cat}<br>"
                f"<b>Nocturno (fin de semana):</b> Sí<br>"
                f"<b>Dist. bar cercano:</b> {dist:.1f} m"
            )
            folium.CircleMarker(
                location=[r[lat_col_out], r[lon_col_out]],
                radius=4, color="purple", fill=True,
                fill_color="purple", fill_opacity=0.7,
                popup=popup
            ).add_to(mc_weekend)
        mc_weekend.add_to(fmap)

        # --- Bares ---
        if bares_latlon is not None and not bares_latlon.empty:
            bares_layer = folium.FeatureGroup(name="Bares en zonas", show=True)
            for _, r in bares_latlon.iterrows():
                name_bar = r.get(bares_name_col, "Bar")
                popup_bar = f"<b>{name_bar}</b>"
                folium.CircleMarker(
                    location=[r[lat_col_out], r[lon_col_out]],
                    radius=4, color="blue", fill=True,
                    fill_color="blue", fill_opacity=0.7,
                    popup=popup_bar
                ).add_to(bares_layer)
            bares_layer.add_to(fmap)

        # --- Zonas (centroides + radio) ---
        zones_layer = folium.FeatureGroup(name="Zonas 1 km", show=True)
        for i, r in cent_df.iterrows():
            zona = f"Zona {i+1}"
            folium.Marker(
                location=[r[lat_col_out], r[lon_col_out]],
                tooltip=zona,
                icon=folium.Icon(color="black", icon="info-sign")
            ).add_to(zones_layer)
            folium.Circle(
                location=[r[lat_col_out], r[lon_col_out]],
                radius=buffer_radius_m,
                color="black", weight=1, fill=False, opacity=0.7,
                tooltip=zona
            ).add_to(zones_layer)
        zones_layer.add_to(fmap)

        folium.LayerControl().add_to(fmap)
        return fmap

    except Exception as e:
        print("⚠ Fallback a matplotlib por error:", e)
        return None


import os
import pandas as pd

def export_full_delitos_csv(
    df_train_final: pd.DataFrame,
    df_test_final: pd.DataFrame,
    base_dir: str,
    date_col: str = "fecha_hecho",
    filename: str = "delitos_cdmx_train_test_full.csv"
):
    """
    Exporta un único CSV que combina df_train_final y df_test_final en orden temporal.

    Parámetros
    ----------
    df_train_final : DataFrame
        Dataset de entrenamiento (2016–2023).
    df_test_final : DataFrame
        Dataset de prueba (2024–2025 o periodo usado).
    base_dir : str
        Directorio base del proyecto.
    date_col : str
        Columna de fecha para asegurar el orden cronológico.
    filename : str
        Nombre del archivo CSV resultante.

    Retorna
    -------
    full_path : str
        Ruta completa del archivo generado.
    """

    # -------------------------
    # Crear carpeta si no existe
    # -------------------------
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    # -------------------------
    # Combinar en orden temporal
    # -------------------------
    df_full = pd.concat([df_train_final, df_test_final], axis=0, ignore_index=True)

    # Asegurar tipos de fecha
    if not pd.api.types.is_datetime64_any_dtype(df_full[date_col]):
        df_full[date_col] = pd.to_datetime(df_full[date_col], errors="coerce")

    # Ordenar cronológicamente
    df_full = df_full.sort_values(by=date_col).reset_index(drop=True)

    # -------------------------
    # Guardar CSV
    # -------------------------
    full_path = os.path.join(data_dir, filename)
    df_full.to_csv(full_path, index=False)

    print(f"Archivo exportado correctamente:\n - {full_path}")
    print(f"Total de registros: {len(df_full):,}")
    return full_path


def export_clustering_artifacts(
    df_train_final: pd.DataFrame,
    final_model,
    centroids: np.ndarray,
    base_dir: str,
    sample_frac: float = 1,
    random_state: int = 42,
    feature_cols: list | None = None,
):
    """
    Genera y guarda los insumos finales del clustering para la etapa de predicción:

    1) CSV de delitos muestreados al 5% (por defecto):
       data/delitos_cdmx_sample_final_5percent.csv

    2) Modelo de clustering en formato joblib:
       results/geo_kmeans_final_model.joblib

    3) Centroides del modelo en CSV:
       results/geo_kmeans_final_centroids.csv

    Parámetros
    ----------
    df_train_final : DataFrame
        Dataset final de delitos (con cluster_id y todas las features).
    final_model : objeto
        Modelo final de KMeans / MiniBatchKMeans ya entrenado.
    centroids : np.ndarray
        Matriz de centroides (una fila por cluster).
    base_dir : str
        Carpeta base del proyecto (BASE_DIR).
    sample_frac : float
        Fracción de muestreo para el CSV de delitos (default 0.05 = 5%).
    random_state : int
        Semilla para el muestreo reproducible.
    feature_cols : list | None
        Nombres de columnas de los centroides, si se quieren etiquetar.
        Si es None, se generan columnas genéricas col_0, col_1, ...
    """

    # -----------------------
    # 1) Construir rutas
    # -----------------------
    data_dir    = os.path.join(base_dir, "data")
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    data_path        = os.path.join(data_dir,    "delitos_cdmx_sample_final.csv")
    model_path       = os.path.join(results_dir, "geo_kmeans_final_model.joblib")
    centroids_path   = os.path.join(results_dir, "geo_kmeans_final_centroids.csv")

    # -----------------------
    # 2) CSV de delitos (5%)
    # -----------------------
    df_sample = df_train_final.sample(frac=sample_frac, random_state=random_state)
    df_sample.to_csv(data_path, index=False)

    # -----------------------
    # 3) Guardar modelo KMeans
    # -----------------------
    joblib.dump(final_model, model_path)

    # -----------------------
    # 4) Guardar centroides
    # -----------------------
    if feature_cols is not None and len(feature_cols) == centroids.shape[1]:
        cent_df = pd.DataFrame(centroids, columns=feature_cols)
    else:
        cent_df = pd.DataFrame(
            centroids,
            columns=[f"col_{i}" for i in range(centroids.shape[1])]
        )

    # opcional: añadir id de cluster explícito
    cent_df.insert(0, "cluster_id", range(len(cent_df)))

    cent_df.to_csv(centroids_path, index=False)

    print("Archivos exportados correctamente:")
    print(f" - CSV delitos: {data_path}")
    print(f" - Modelo KMeans:    {model_path}")
    print(f" - Centroides CSV:   {centroids_path}")

    return {
        "data_path": data_path,
        "model_path": model_path,
        "centroids_path": centroids_path,
    }


# Analisis de PCA
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def run_pca_on_features(df, feature_cols, n_components=None):
    """
    Ejecuta PCA sobre un conjunto de columnas numéricas.

    Parámetros:
    - df: DataFrame con todos los datos.
    - feature_cols: lista de columnas numéricas usadas en PCA.
    - n_components: None = usar todas las componentes posibles.

    Devuelve:
    - pca_df: DataFrame con los componentes principales (PC1, PC2, ...).
    - pca: objeto PCA ya entrenado.
    - scaler: StandardScaler usado para escalar las features.
    - loadings: DataFrame con pesos de cada feature en cada PC.
    """

    # 1. Subset de features y manejo simple de NaNs
    X = df[feature_cols].copy().fillna(0)

    # 2. Escalado (muy importante para PCA)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. PCA
    pca = PCA(n_components=n_components)
    components = pca.fit_transform(X_scaled)

    # 4. DataFrame de componentes principales
    pca_cols = [f"PC{i+1}" for i in range(pca.n_components_)]
    pca_df = pd.DataFrame(components, columns=pca_cols, index=df.index)

    # 5. Loadings (importancia de cada feature en cada PC)
    loadings = pd.DataFrame(
        pca.components_.T,
        index=feature_cols,
        columns=pca_cols
    )

    return pca_df, pca, scaler, loadings
