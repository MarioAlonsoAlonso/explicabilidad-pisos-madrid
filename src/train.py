"""Entrenamiento y evaluación del modelo de precio de venta (idealista18 Madrid).

Uso (después de src/data.py):
    python src/train.py

Modelo: LightGBM que predice log(PRICE). El distrito se convierte en número con
TargetEncoder (precio medio del distrito, calculado con validación cruzada interna para que
el precio de un piso no se use al codificar su propio distrito).

Referencia (baseline): regresión lineal sobre log(PRICE) con las mismas variables, para
comprobar que un modelo complejo aporta algo.

Se entrena con todo train y se evalúa UNA vez en test.

Salidas:
    models/model.joblib               pipeline (codificación del distrito + LightGBM)
    reports/metrics.json              métricas en train y en test, y error por tramo de precio
    data/processed/test_predictions.parquet
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

SEED = 42
TARGET = "PRICE"
# ASSETID es un identificador; DISTRITO_ID duplica a DISTRITO.
NOT_FEATURES = ["ASSETID", TARGET, "DISTRITO_ID"]
CAT = ["DISTRITO"]

# Hiperparámetros de LightGBM
PARAMS = {
    "n_estimators": 2222,
    "learning_rate": 0.01693550554929793,
    "num_leaves": 100,
    "min_child_samples": 36,
    "subsample": 0.8497416192535173,
    "subsample_freq": 1,
    "colsample_bytree": 0.8533306831258292,
    "reg_lambda": 3.3256102959751903,
}


# --------------------------------------------------------------------------- datos
def load(split: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_parquet(PROCESSED / f"{split}.parquet")
    X = df.drop(columns=NOT_FEATURES)
    y = np.log(df[TARGET])  # el modelo predice log(precio): errores relativos, no absolutos
    return X, y


# --------------------------------------------------------------------------- métricas
def metrics(y_log: np.ndarray, pred_log: np.ndarray) -> dict:
    y, p = np.exp(y_log), np.exp(pred_log)
    ape = np.abs(p - y) / y
    return {
        "MAE_eur": float(mean_absolute_error(y, p)),
        "MAPE_%": float(100 * ape.mean()),
        "MdAPE_%": float(100 * np.median(ape)),
        "dentro_10%_%": float(100 * (ape <= 0.10).mean()),
        "R2_log": float(r2_score(y_log, pred_log)),
        "R2_eur": float(r2_score(y, p)),
    }


# --------------------------------------------------------------------------- modelo
def _tree_prep(X: pd.DataFrame) -> ColumnTransformer:
    """DISTRITO -> media de log(precio) del distrito (TargetEncoder con validación cruzada
    interna, así que no hay fuga). El resto pasa tal cual; los NaN los gestiona el árbol."""
    return ColumnTransformer(
        [("distrito", TargetEncoder(target_type="continuous", random_state=SEED), CAT)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def lgbm_pipeline(X: pd.DataFrame, params: dict = PARAMS) -> Pipeline:
    return Pipeline([
        ("prep", _tree_prep(X)),
        ("model", LGBMRegressor(**params, random_state=SEED, n_jobs=-1, verbose=-1)),
    ])


def linear_baseline(X: pd.DataFrame) -> Pipeline:
    """Referencia: regresión lineal sobre log(precio).
    DISTRITO -> one-hot; numéricas -> NaN rellenados con la mediana (más una columna 0/1 que
    indica si faltaba) y estandarizadas."""
    num = [c for c in X.columns if c not in CAT]
    prep = ColumnTransformer([
        ("distrito", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("esc", StandardScaler())]), num),
    ])
    return Pipeline([("prep", prep), ("model", LinearRegression())])


def main() -> None:
    X, y = load("train")
    X_te, y_te = load("test")
    print(f"train {X.shape}, test {X_te.shape}; {X.shape[1]} variables")
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    # Referencia (baseline): ¿hace falta un modelo complejo?
    lin = linear_baseline(X).fit(X, y)
    m_lin_train = metrics(y.to_numpy(), lin.predict(X))
    m_lin_test = metrics(y_te.to_numpy(), lin.predict(X_te))

    model = lgbm_pipeline(X).fit(X, y)
    pred = model.predict(X_te)
    m_train = metrics(y.to_numpy(), model.predict(X))
    m_test = metrics(y_te.to_numpy(), pred)

    # Error por tramo de precio en test (dónde se equivoca más)
    price = np.exp(y_te)
    bands = pd.cut(price, [0, 150e3, 300e3, 600e3, 1.2e6, np.inf],
                   labels=["<150k", "150-300k", "300-600k", "600k-1,2M", ">1,2M"])
    ape = np.abs(np.exp(pred) - price) / price
    by_band = (pd.DataFrame({"tramo": bands, "ape": ape}).groupby("tramo", observed=True)["ape"]
               .agg(pisos="size", MAPE_pct=lambda s: 100 * s.mean(),
                    MdAPE_pct=lambda s: 100 * s.median()).round(2))

    joblib.dump(model, MODELS / "model.joblib")
    out = pd.read_parquet(PROCESSED / "test.parquet")[["ASSETID", "DISTRITO", TARGET]]
    out["PRED"] = np.exp(pred)
    out.to_parquet(PROCESSED / "test_predictions.parquet", index=False)
    summary = {
        "modelo": "LightGBM sobre log(PRICE); DISTRITO con TargetEncoder",
        "hiperparametros": PARAMS,
        "variables": list(model.named_steps["prep"].get_feature_names_out()),
        "train": m_train,
        "test": m_test,
        "baseline_lineal": {"train": m_lin_train, "test": m_lin_test},
        "test_por_tramo_precio": by_band.reset_index().to_dict(orient="records"),
    }
    with open(REPORTS / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print(json.dumps({k: summary[k] for k in ("baseline_lineal", "train", "test")},
                     ensure_ascii=False, indent=2))
    print(by_band.to_string())


if __name__ == "__main__":
    main()
