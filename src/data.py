"""Descarga y limpieza de idealista18 (pisos en venta en Madrid, 2018).

Uso:
    python src/data.py            # descarga (si falta), limpia y guarda train/test
    python src/data.py --force    # vuelve a descargar los ficheros crudos

Salidas:
    data/raw/Madrid_Sale.csv           anuncios (Kaggle; si falla, .rda de GitHub)
    data/raw/Madrid_Polygons.rda       polígonos de los 135 barrios (GitHub paezha/idealista18)
    data/processed/train.parquet       80 % de los pisos
    data/processed/test.parquet        20 % de los pisos (ningún ASSETID en común con train)
    data/processed/distritos.geojson   polígonos de los 21 distritos (unión de barrios; para mapas)
    data/processed/resumen_limpieza.json  cifras de cada paso
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPolygon, Polygon
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

KAGGLE_DATASET = "tomstravis/georefrenced-spain-housing"
GITHUB_DATA = "https://raw.githubusercontent.com/paezha/idealista18/master/data/"

TARGET = "PRICE"
SEED = 42
TEST_SIZE = 0.20
CRS_METRIC = 25830  # ETRS89 / UTM 30N: distancias en metros para Madrid

# UNITPRICE = PRICE / CONSTRUCTEDAREA exactamente -> fuga del objetivo.
LEAKAGE_COLS = ["UNITPRICE"]
# Columnas descartadas tras revisarlas (decisión confirmada con el autor del proyecto):
DROP_COLS = {
    "CONSTRUCTIONYEAR": "59 % nulos y años imposibles; CADCONSTRUCTIONYEAR (Catastro) la sustituye",
    "ISPARKINGSPACEINCLUDEDINPRICE": "idéntica fila a fila a HASPARKINGSPACE",
    "PARKINGSPACEPRICE": "codificación poco clara (precio+1, 1 en el 98 %); es el precio de otro bien",
}
# Pisos con varios anuncios (mismo ASSETID): ver one_row_per_asset
MAX_DUP_PRICE_SPREAD = 0.10  # precio max/min - 1 > 10 % -> se quita el piso
MAX_DUP_AREA_SPREAD = 0.10   # metros max/min - 1 > 10 % -> no es el mismo piso
MAX_DUP_DIST_M = 500         # anuncios a más de 500 m entre sí -> no es el mismo piso
MIN_M2_PER_ROOM = 10     # menos de 10 m² por habitación = dato erróneo (p. ej. 93 hab. en 119 m²)
MAX_DIST_TO_DISTRITO_M = 1000  # pisos a más de 1 km de cualquier distrito = mal geolocalizados

# Los LOCATIONID de idealista18 siguen el código oficial del Ayuntamiento:
# 0-EU-ES-28-07-001-079-DD-BBB  (079 = municipio de Madrid, DD = distrito, BBB = barrio)
DISTRITOS = {
    "01": "Centro", "02": "Arganzuela", "03": "Retiro", "04": "Salamanca", "05": "Chamartín",
    "06": "Tetuán", "07": "Chamberí", "08": "Fuencarral-El Pardo", "09": "Moncloa-Aravaca",
    "10": "Latina", "11": "Carabanchel", "12": "Usera", "13": "Puente de Vallecas",
    "14": "Moratalaz", "15": "Ciudad Lineal", "16": "Hortaleza", "17": "Villaverde",
    "18": "Villa de Vallecas", "19": "Vicálvaro", "20": "San Blas-Canillejas", "21": "Barajas",
}


# --------------------------------------------------------------------------- descarga
def _download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def download_sale(force: bool = False) -> Path:
    """Madrid_Sale: primero CSV de Kaggle, si falla el .rda de GitHub."""
    csv_path = RAW / "Madrid_Sale.csv"
    rda_path = RAW / "Madrid_Sale.rda"
    if not force and csv_path.exists():
        return csv_path
    if not force and rda_path.exists():
        return rda_path
    try:
        import kagglehub

        src = Path(kagglehub.dataset_download(KAGGLE_DATASET)) / "Madrid_Sale.csv"
        RAW.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, csv_path)
        print(f"[descarga] Madrid_Sale.csv desde Kaggle ({KAGGLE_DATASET})")
        return csv_path
    except Exception as e:  # sin red, sin kagglehub, dataset retirado...
        print(f"[descarga] Kaggle falló ({type(e).__name__}: {e}); uso GitHub")
        _download_url(GITHUB_DATA + "Madrid_Sale.rda", rda_path)
        print("[descarga] Madrid_Sale.rda desde GitHub (paezha/idealista18)")
        return rda_path


def download_polygons(force: bool = False) -> Path:
    """Madrid_Polygons solo existe en el repo de GitHub (no está en Kaggle)."""
    path = RAW / "Madrid_Polygons.rda"
    if force or not path.exists():
        _download_url(GITHUB_DATA + "Madrid_Polygons.rda", path)
        print("[descarga] Madrid_Polygons.rda desde GitHub (paezha/idealista18)")
    return path


# --------------------------------------------------------------------------- lectura
def _read_rda(path: Path) -> pd.DataFrame:
    """Lee un .rda de idealista18.

    pyreadr no sabe leer objetos `sf` (la columna geometry es una lista de matrices) y
    no hay R instalado, así que se usa `rdata`, que lee cualquier objeto R en Python puro.
    """
    import warnings

    import rdata

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avisos de "clase sf/sfc sin constructor"
        parsed = rdata.parser.parse_file(path)
        obj = rdata.conversion.convert(parsed, default_encoding="utf8")
    (df,) = obj.values()
    return df


def load_sale(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype={"ASSETID": str})
    df = _read_rda(path).drop(columns="geometry")
    return df.reset_index(drop=True)


def _to_shapely(geom) -> Polygon | MultiPolygon:
    """sfg de R -> shapely. POLYGON = lista de anillos; MULTIPOLYGON = lista de POLYGON."""
    if all(isinstance(ring, np.ndarray) for ring in geom):
        return Polygon(geom[0], geom[1:])
    return MultiPolygon([Polygon(p[0], p[1:]) for p in geom])


def load_districts(path: Path) -> gpd.GeoDataFrame:
    """Lee los 135 polígonos de barrios y los une en los 21 distritos de Madrid.

    El distrito sale del propio código del barrio (LOCATIONID ...-079-DD-BBB), así que
    no hace falta ninguna tabla externa: se agrupan los barrios por DD y se unen sus
    polígonos (dissolve).
    """
    df = _read_rda(path)
    barrios = gpd.GeoDataFrame(
        {"LOCATIONID": df["LOCATIONID"].astype(str).to_numpy()},
        geometry=[_to_shapely(g) for g in df["geometry"]],
        crs="EPSG:4326",
    )
    parts = barrios["LOCATIONID"].str.split("-")
    assert (parts.str[6] == "079").all(), "hay polígonos fuera del municipio de Madrid"
    barrios["DISTRITO_ID"] = parts.str[7]
    distritos = barrios.dissolve(by="DISTRITO_ID", as_index=False)[["DISTRITO_ID", "geometry"]]
    # Los barrios no encajan al milímetro: al unirlos quedan rendijas finas entre ellos.
    # Se cierran expandiendo 25 m y volviendo a encoger 25 m (cierre morfológico).
    m = distritos.to_crs(CRS_METRIC)
    m["geometry"] = m.buffer(25).buffer(-25)
    distritos = m.to_crs("EPSG:4326")
    distritos["DISTRITO"] = distritos["DISTRITO_ID"].map(DISTRITOS)
    assert len(distritos) == 21 and distritos["DISTRITO"].notna().all()
    return distritos[["DISTRITO_ID", "DISTRITO", "geometry"]]


# --------------------------------------------------------------------------- limpieza
def _spread(s: pd.Series) -> pd.Series:
    """Variación relativa dentro de cada piso: max / min - 1."""
    return s.max() / s.min() - 1


def one_row_per_asset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Una fila por ASSETID.

    En idealista18 cada ASSETID está en un solo PERIOD (los autores ya eliminaron los
    trimestres repetidos), pero 13.829 pisos tienen varios anuncios dentro del MISMO
    trimestre. Para esos pisos:

    - Si los anuncios no describen el mismo piso (metros que difieren > 10 %, distinto
      nº de habitaciones o de baños, o anuncios a > 500 m entre sí) -> se quita el piso.
    - Si el precio difiere > 10 % entre anuncios -> se quita el piso (no sabemos cuál
      es el precio bueno).
    - Si no -> se conserva el anuncio más barato.
    """
    g = df.groupby("ASSETID")
    n_ads = g["PRICE"].transform("size")
    rep = df[n_ads > 1]
    gr = rep.groupby("ASSETID")

    lat0 = np.radians(40.42)
    dist_m = np.hypot(
        (gr["LATITUDE"].max() - gr["LATITUDE"].min()) * 111_320,
        (gr["LONGITUDE"].max() - gr["LONGITUDE"].min()) * 111_320 * np.cos(lat0),
    )
    feats = pd.DataFrame({
        "metros": gr["CONSTRUCTEDAREA"].agg(_spread) > MAX_DUP_AREA_SPREAD,
        "habitaciones": gr["ROOMNUMBER"].nunique() > 1,
        "banos": gr["BATHNUMBER"].nunique() > 1,
        "coordenadas": dist_m > MAX_DUP_DIST_M,
    })
    different_flat = feats.any(axis=1)
    price_bad = gr["PRICE"].agg(_spread) > MAX_DUP_PRICE_SPREAD
    drop_ids = different_flat.index[different_flat | price_bad]

    out = (
        df[~df["ASSETID"].isin(drop_ids)]
        .assign(_row=np.arange(len(df))[~df["ASSETID"].isin(drop_ids)])
        .sort_values(["PRICE", "_row"], kind="stable")
        .drop_duplicates("ASSETID", keep="first")  # el más barato
        .sort_values("_row")
        .drop(columns="_row")
        .reset_index(drop=True)
    )
    stats = {
        "pisos_repetidos": int(len(feats)),
        "quitados_por_ser_pisos_distintos": int(different_flat.sum()),
        "motivo_metros_>10%": int(feats["metros"].sum()),
        "motivo_habitaciones_distintas": int(feats["habitaciones"].sum()),
        "motivo_banos_distintos": int(feats["banos"].sum()),
        "motivo_anuncios_a_>500m": int(feats["coordenadas"].sum()),
        "quitados_por_precio_>10%": int((price_bad & ~different_flat).sum()),
        "quitados_total": int(len(drop_ids)),
        "conservados_con_el_precio_mas_bajo": int(len(feats) - len(drop_ids)),
    }
    return out, stats


def add_distrito(df: pd.DataFrame, distritos: gpd.GeoDataFrame) -> tuple[pd.DataFrame, dict]:
    """Asigna a cada piso su distrito cruzando coordenadas con los polígonos.

    1. Punto dentro o en el borde de un polígono -> ese distrito (si toca dos por
       solapes mínimos entre polígonos, el de DISTRITO_ID menor).
    2. Si no cae en ninguno (huecos entre polígonos), el distrito más cercano a <= 1 km.
    3. Más lejos de 1 km -> mal geolocalizado: se elimina.
    """
    pts = gpd.GeoDataFrame(
        df[["ASSETID"]],
        geometry=gpd.points_from_xy(df["LONGITUDE"], df["LATITUDE"]),
        crs="EPSG:4326",
    ).to_crs(CRS_METRIC)
    pol = distritos.to_crs(CRS_METRIC)

    inside = gpd.sjoin(pts, pol, how="inner", predicate="intersects")
    n_multi = int(inside.index.duplicated().sum())
    inside = inside.sort_values("DISTRITO_ID").loc[lambda d: ~d.index.duplicated()]

    rest = pts.loc[~pts.index.isin(inside.index)]
    near = gpd.sjoin_nearest(rest, pol, how="left", distance_col="dist_m")
    near = near.loc[~near.index.duplicated()]
    near_ok = near[near["dist_m"] <= MAX_DIST_TO_DISTRITO_M]
    far = near[near["dist_m"] > MAX_DIST_TO_DISTRITO_M]

    cols = ["DISTRITO_ID", "DISTRITO"]
    assign = pd.concat([inside[cols], near_ok[cols]])
    out = df.drop(index=far.index).join(assign)
    stats = {
        "dentro_de_un_poligono": int(len(inside)),
        "en_dos_poligonos_por_solape": n_multi,
        "asignados_al_mas_cercano": int(len(near_ok)),
        "distancia_max_asignada_m": round(float(near_ok["dist_m"].max()), 1) if len(near_ok) else 0.0,
        "eliminados_fuera_de_madrid": int(len(far)),
    }
    return out.reset_index(drop=True), stats


def report_nulls(df: pd.DataFrame) -> dict:
    n = df.isna().sum()
    return {c: int(v) for c, v in n[n > 0].items()}


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, groups=df["ASSETID"]))
    train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    assert not set(train["ASSETID"]) & set(test["ASSETID"]), "ASSETID en train y test"
    return train, test


# --------------------------------------------------------------------------- pipeline
def main(force: bool = False) -> dict:
    sale_path = download_sale(force)
    poly_path = download_polygons(force)
    raw = load_sale(sale_path)
    distritos = load_districts(poly_path)
    s: dict = {"fuente": sale_path.name, "inicial": {"filas": len(raw), "columnas": raw.shape[1]}}
    s["nulos_iniciales"] = report_nulls(raw)

    # 1. Repetidos
    vc = raw["ASSETID"].value_counts()
    s["repetidos"] = {
        "pisos_unicos": int(len(vc)),
        "pisos_con_mas_de_una_fila": int((vc > 1).sum()),
        "filas_sobrantes": int((vc - 1).sum()),
        "max_filas_mismo_piso": int(vc.max()),
        "pisos_en_varios_periodos": int((raw.groupby("ASSETID")["PERIOD"].nunique() > 1).sum()),
    }
    df, s["repetidos_decision"] = one_row_per_asset(raw)
    s["tras_repetidos"] = {"filas": len(df), "columnas": df.shape[1]}

    # 2. Columnas: fuga + descartadas
    assert np.allclose(df["UNITPRICE"], df[TARGET] / df["CONSTRUCTEDAREA"]), "UNITPRICE != PRICE/m²"
    df = df.drop(columns=LEAKAGE_COLS + list(DROP_COLS))
    s["columnas_quitadas"] = {"UNITPRICE": "fuga: PRICE / CONSTRUCTEDAREA", **DROP_COLS}

    # 3. Filas absurdas
    rooms_bad = (df["ROOMNUMBER"] > 0) & (df["CONSTRUCTEDAREA"] / df["ROOMNUMBER"] < MIN_M2_PER_ROOM)
    baths_bad = df["BATHNUMBER"] == 0
    s["filas_quitadas"] = {
        f"menos_de_{MIN_M2_PER_ROOM}_m2_por_habitacion": int(rooms_bad.sum()),
        "cero_banos": int((baths_bad & ~rooms_bad).sum()),
    }
    df = df[~(rooms_bad | baths_bad)].reset_index(drop=True)

    # 4. Distrito (y quita los mal geolocalizados)
    df, s["distritos_cruce"] = add_distrito(df, distritos)
    s["filas_quitadas"]["fuera_de_madrid_mas_de_1km"] = s["distritos_cruce"]["eliminados_fuera_de_madrid"]
    per_d = df["DISTRITO"].value_counts()
    s["distritos"] = {
        "poligonos": len(distritos),
        "con_pisos": int(per_d.size),
        "min": {"distrito": per_d.idxmin(), "pisos": int(per_d.min())},
        "max": {"distrito": per_d.idxmax(), "pisos": int(per_d.max())},
        "mediana_pisos": float(per_d.median()),
        "pisos_por_distrito": {k: int(v) for k, v in per_d.items()},
    }
    s["final"] = {"filas": len(df), "columnas": df.shape[1]}
    s["nulos_finales"] = report_nulls(df)  # se dejan: imputar después, solo con train

    # 5. Train / test
    train, test = split(df)
    s["split"] = {
        "train": {"filas": len(train), "mediana_precio": float(train[TARGET].median())},
        "test": {"filas": len(test), "mediana_precio": float(test[TARGET].median())},
        "assetid_compartidos": 0,
    }

    PROCESSED.mkdir(parents=True, exist_ok=True)
    train.to_parquet(PROCESSED / "train.parquet", index=False)
    test.to_parquet(PROCESSED / "test.parquet", index=False)
    distritos.to_file(PROCESSED / "distritos.geojson", driver="GeoJSON")
    with open(PROCESSED / "resumen_limpieza.json", "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="volver a descargar los datos crudos")
    summary = main(ap.parse_args().force)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
