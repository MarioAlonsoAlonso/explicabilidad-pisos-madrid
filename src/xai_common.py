"""Utilidades compartidas por explain.py, sanity.py, actions.py y el notebook."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator, TransformerMixin

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SEED = 42
NOT_FEATURES = ["ASSETID", "PRICE", "DISTRITO_ID"]

# Nombres legibles para las figuras
LABELS = {
    "CONSTRUCTEDAREA": "Metros construidos",
    "DISTRITO": "Distrito (precio medio)",
    "LATITUDE": "Latitud",
    "LONGITUDE": "Longitud",
    "DISTANCE_TO_CITY_CENTER": "Distancia a Sol",
    "DISTANCE_TO_CASTELLANA": "Distancia a la Castellana",
    "DISTANCE_TO_METRO": "Distancia al metro",
    "BATHNUMBER": "Baños",
    "ROOMNUMBER": "Habitaciones",
    "HASLIFT": "Ascensor",
    "FLOORCLEAN": "Planta",
    "BUILTTYPEID_1": "Obra nueva",
    "BUILTTYPEID_2": "A reformar",
    "BUILTTYPEID_3": "Segunda mano buen estado",
    "PERIOD": "Trimestre",
    "HASSWIMMINGPOOL": "Piscina",
    "CADASTRALQUALITYID": "Calidad catastral",
    "HASAIRCONDITIONING": "Aire acondicionado",
    "HASPARKINGSPACE": "Parking",
    "CADCONSTRUCTIONYEAR": "Año de construcción",
    "FLATLOCATIONID": "Exterior(1)/interior(2)",
    "CADDWELLINGCOUNT": "Viviendas en el edificio",
    "CADMAXBUILDINGFLOOR": "Plantas del edificio",
    "HASWARDROBE": "Armarios empotrados",
    "HASTERRACE": "Terraza",
    "HASDOORMAN": "Portero",
    "HASBOXROOM": "Trastero",
    "HASGARDEN": "Jardín",
    "AMENITYID": "Equipamiento (1-3)",
    "ISSTUDIO": "Estudio",
    "ISDUPLEX": "Dúplex",
    "ISINTOPFLOOR": "Ático",
    "HASNORTHORIENTATION": "Orientación norte",
    "HASSOUTHORIENTATION": "Orientación sur",
    "HASEASTORIENTATION": "Orientación este",
    "HASWESTORIENTATION": "Orientación oeste",
}
LOCATION = ["DISTRITO", "LATITUDE", "LONGITUDE", "DISTANCE_TO_CITY_CENTER",
            "DISTANCE_TO_CASTELLANA", "DISTANCE_TO_METRO"]


class DistritoPrep(BaseEstimator, TransformerMixin):
    """Preprocesado del modelo mejorado de actions.py.

    - drop: variables que se quitan.
    El distrito se codifica con TargetEncoder (precio medio, con validación cruzada interna,
    para que el precio de un piso no se use al codificar su propio distrito).
    """

    def __init__(self, drop=()):
        self.drop = drop

    def fit_transform(self, X, y):
        from sklearn.preprocessing import TargetEncoder

        self.te_ = TargetEncoder(target_type="continuous", random_state=SEED)
        enc = self.te_.fit_transform(X[["DISTRITO"]], np.asarray(y))[:, 0]
        return self._assemble(X, enc)

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        return self._assemble(X, self.te_.transform(X[["DISTRITO"]])[:, 0])

    def _assemble(self, X, enc):
        out = X.drop(columns=["DISTRITO", *[c for c in self.drop if c != "DISTRITO"]])
        if "DISTRITO" not in self.drop:
            out.insert(0, "DISTRITO", enc)
        return out


def label(c: str) -> str:
    return LABELS.get(c, c)


def load_model(name: str = "model.joblib"):
    return joblib.load(MODELS / name)


def load_split(split: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """(X sin transformar, y = log(precio), df completo)."""
    df = pd.read_parquet(PROCESSED / f"{split}.parquet")
    return df.drop(columns=NOT_FEATURES), np.log(df["PRICE"]), df


def shap_values(model, Xt: pd.DataFrame) -> tuple[np.ndarray, float]:
    """SHAP exacto para árboles (TreeExplainer), en escala log(precio).

    Un valor SHAP de +0,10 significa que esa variable multiplica el precio
    predicho por e^0,10 = 1,105 (+10,5 %) respecto al piso medio.
    """
    ex = shap.TreeExplainer(model)
    return ex.shap_values(Xt), float(ex.expected_value)


def pct(phi: float | np.ndarray) -> float | np.ndarray:
    """Valor SHAP en log -> efecto porcentual sobre el precio."""
    return 100 * (np.exp(phi) - 1)


def eur(x: float) -> str:
    return f"{x:,.0f} €".replace(",", ".")
