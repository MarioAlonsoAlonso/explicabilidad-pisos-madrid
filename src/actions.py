"""Uso accionable de las explicaciones (apartado 4 del enunciado).

Uso (después de src/explain.py):
    python src/actions.py

4.1 Mejora del modelo
    a) Auditoría de coherencia: a cada piso de test se le cambia UNA característica cuyo
       efecto tiene una dirección obvia y se cuenta en cuántos pisos el modelo BAJA el precio.
       - Acciones (reformar, ascensor, aire acondicionado, armarios): las mismas de los
         contrafactuales de explain.py -> recomendaciones incoherentes.
       - Comparaciones (terraza, parking, trastero): no se pueden añadir, pero un piso con
         ellas no debería valer menos que uno igual sin ellas -> valoraciones incoherentes.
    b) Modelo mejorado, con dos cambios sacados de las explicaciones:
       - Restricciones monótonas en LightGBM (corrige lo que detecta la auditoría).
       - Sin las 10 variables con |SHAP| casi nulo (orientaciones, estudio, dúplex, ático,
         equipamiento, jardín y BUILTTYPEID_3, redundante con BUILTTYPEID_1 y _2).
       Antes/después: incoherencias y error en test.

4.2 Recomendaciones de negocio (con el modelo mejorado, que es coherente)
    a) Vendedores: cuánto sube el precio predicho al reformar o instalar ascensor, en cada
       distrito.
    b) Compradores: ¿a qué podría renunciar para pagar menos?
       - Concesiones: a un piso concreto se le quita una característica (parking, terraza...)
         y se busca la combinación mínima que lo abarata un 10 %. También el ahorro mediano
         de cada concesión en todos los pisos de test.
       - Cambio de zona: el mismo piso se coloca en 200 ubicaciones REALES de cada distrito
         (las 6 variables de ubicación se copian juntas de pisos de train, así que el modelo
         nunca ve una combinación imposible) y se resume el precio con mediana y P10-P90.

Salidas: reports/actions_results.json, reports/figures/acciones_*.png,
         models/model_monotono.joblib (modelo mejorado)
"""

from __future__ import annotations

import itertools
import json
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from explain import NEG, POS, savefig  # noqa: E402
from train import PARAMS, metrics  # noqa: E402
from xai_common import (LOCATION, MODELS, REPORTS, SEED, DistritoPrep, eur,  # noqa: E402
                        load_model, load_split)

warnings.filterwarnings("ignore")

# Restricciones monótonas: +1 = solo puede subir el precio, -1 = solo puede bajarlo.
# Características sí/no con dirección obvia: tanto las acciones (reformar, ascensor, aire,
# armarios) como las que solo sirven para comparar pisos (terraza, parking, trastero,
# piscina, portero, jardín). Probado:
#   todas + metros + baños:  CV 13,20 % (+0,46)  -> metros y baños cuestan 2/3 del error extra
#   solo características sí/no: CV 12,88 % (+0,14) -> arregla acciones y comparaciones
# Los metros no se restringen: no son una acción (no se pueden añadir m²) y la incoherencia
# solo afectaba al 2 % de los pisos. Tampoco se restringen:
#   ROOMNUMBER: con los mismos metros, más habitaciones = habitaciones más pequeñas.
#   CADASTRALQUALITYID: el código 0 no sigue la escala (sus pisos tienen SHAP muy negativo).
#   FLOORCLEAN, CADCONSTRUCTIONYEAR...: efectos no monótonos reales (año en forma de U).
# (HASGARDEN y BUILTTYPEID_3 se quitan en el modelo mejorado; su restricción no aplica.)
MONOTONE = {
    "HASLIFT": 1, "HASAIRCONDITIONING": 1, "HASPARKINGSPACE": 1, "HASTERRACE": 1,
    "HASWARDROBE": 1, "HASBOXROOM": 1, "HASSWIMMINGPOOL": 1, "HASDOORMAN": 1, "HASGARDEN": 1,
    "BUILTTYPEID_1": 1, "BUILTTYPEID_2": -1, "BUILTTYPEID_3": 1,
}

# Auditoría: (nombre, tipo, pisos a los que aplica, cambio)
#   "Acción": algo que el dueño o la comunidad PUEDE hacer (son los contrafactuales de
#       explain.py). Si el modelo baja el precio, la RECOMENDACIÓN es incoherente.
#   "Comparación": algo que no se puede añadir (terraza, parking, trastero), pero sí comparar:
#       dos pisos iguales salvo esa característica. Si el modelo valora menos el que la tiene,
#       la VALORACIÓN (y su explicación SHAP) es incoherente. No se recomienda nada.
#   "No restringida": referencia; su efecto no tiene por qué ser siempre positivo.
AUDIT = [
    ("Acción: reformar", "Acción", lambda X: X["BUILTTYPEID_2"] == 1,
     lambda x: x.assign(BUILTTYPEID_2=0, BUILTTYPEID_3=1)),
    ("Acción: instalar ascensor", "Acción", lambda X: X["HASLIFT"] == 0,
     lambda x: x.assign(HASLIFT=1)),
    ("Acción: poner aire acondicionado", "Acción", lambda X: X["HASAIRCONDITIONING"] == 0,
     lambda x: x.assign(HASAIRCONDITIONING=1)),
    ("Acción: poner armarios empotrados", "Acción", lambda X: X["HASWARDROBE"] == 0,
     lambda x: x.assign(HASWARDROBE=1)),
    ("Comparación: con parking vs. sin", "Comparación", lambda X: X["HASPARKINGSPACE"] == 0,
     lambda x: x.assign(HASPARKINGSPACE=1)),
    ("Comparación: con terraza vs. sin", "Comparación", lambda X: X["HASTERRACE"] == 0,
     lambda x: x.assign(HASTERRACE=1)),
    ("Comparación: con trastero vs. sin", "Comparación", lambda X: X["HASBOXROOM"] == 0,
     lambda x: x.assign(HASBOXROOM=1)),
    ("No restringida: +1 habitación (mismos m²)", "No restringida", lambda X: X["ROOMNUMBER"] >= 0,
     lambda x: x.assign(ROOMNUMBER=x["ROOMNUMBER"] + 1)),
]
MIN_N = 30      # mínimo de pisos para fiarse de una celda de la tabla por distrito
# Variables con |SHAP| medio casi nulo (explain.py): se quitan en el modelo mejorado.
LOW_SHAP = ["HASNORTHORIENTATION", "HASSOUTHORIENTATION", "HASEASTORIENTATION",
            "HASWESTORIENTATION", "ISSTUDIO", "ISDUPLEX", "ISINTOPFLOOR", "AMENITYID",
            "HASGARDEN", "BUILTTYPEID_3"]

# Comprador: cosas a las que puede renunciar al elegir otro piso parecido.
# (nombre, ¿se puede renunciar en este piso?, cambio). Todas, salvo los metros, tienen
# restricción monótona en el modelo mejorado: renunciar nunca sube el precio.
CONCESSIONS = [
    ("Sin parking", lambda X: X["HASPARKINGSPACE"] == 1, lambda x: x.assign(HASPARKINGSPACE=0)),
    ("Sin terraza", lambda X: X["HASTERRACE"] == 1, lambda x: x.assign(HASTERRACE=0)),
    ("Sin piscina", lambda X: X["HASSWIMMINGPOOL"] == 1, lambda x: x.assign(HASSWIMMINGPOOL=0)),
    ("Sin trastero", lambda X: X["HASBOXROOM"] == 1, lambda x: x.assign(HASBOXROOM=0)),
    ("Sin portero", lambda X: X["HASDOORMAN"] == 1, lambda x: x.assign(HASDOORMAN=0)),
    ("Sin aire acondicionado", lambda X: X["HASAIRCONDITIONING"] == 1,
     lambda x: x.assign(HASAIRCONDITIONING=0)),
    ("Sin armarios empotrados", lambda X: X["HASWARDROBE"] == 1, lambda x: x.assign(HASWARDROBE=0)),
    ("Sin ascensor", lambda X: X["HASLIFT"] == 1, lambda x: x.assign(HASLIFT=0)),
    ("A reformar", lambda X: X["BUILTTYPEID_2"] == 0,
     lambda x: x.assign(BUILTTYPEID_1=0, BUILTTYPEID_2=1, BUILTTYPEID_3=0)),
    ("10 % menos de metros", lambda X: X["CONSTRUCTEDAREA"] > 0,
     lambda x: x.assign(CONSTRUCTEDAREA=x["CONSTRUCTEDAREA"] * 0.9)),
]
BUYER_TARGET = 0.10   # objetivo del comprador: un piso parecido al menos un 10 % más barato
N_LOC = 200           # ubicaciones reales por distrito al "trasladar" el piso


# =========================================================================== modelo
def mono_model(X, y, drop=LOW_SHAP) -> Pipeline:
    """Modelo mejorado: distrito codificado + LightGBM con restricciones monótonas,
    sin las variables de `drop`. Mismos hiperparámetros que el modelo original."""
    cols = list(DistritoPrep(drop=list(drop)).fit_transform(X.head(500), y.head(500)).columns)
    vec = [MONOTONE.get(c, 0) for c in cols]
    return Pipeline([
        ("prep", DistritoPrep(drop=list(drop))),
        ("model", LGBMRegressor(**PARAMS, monotone_constraints=vec,
                                monotone_constraints_method="advanced",
                                random_state=SEED, n_jobs=-1, verbose=-1)),
    ])


# =========================================================================== 4.1 auditoría
def audit(pipe, X: pd.DataFrame) -> pd.DataFrame:
    p0 = pipe.predict(X)
    rows = []
    for name, kind, sel, change in AUDIT:
        m = sel(X).to_numpy()
        dp = pipe.predict(change(X[m].copy())) - p0[m]
        rows.append({"cambio": name, "tipo": kind, "pisos": int(m.sum()),
                     "baja_el_precio_%": round(100 * float((dp < -1e-9).mean()), 2),
                     "peor_caso_%": round(100 * float(np.exp(dp.min()) - 1), 1),
                     "cambio_mediano_%": round(100 * float(np.exp(np.median(dp)) - 1), 1)})
    return pd.DataFrame(rows)


# =========================================================================== 4.2
def value_by_district(pipe, X: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    p0 = np.exp(pipe.predict(X))
    acts = {
        "Reformar": (X["BUILTTYPEID_2"] == 1, lambda x: x.assign(BUILTTYPEID_2=0, BUILTTYPEID_3=1)),
        "Ascensor (planta ≥ 2)": ((X["HASLIFT"] == 0) & (X["FLOORCLEAN"] >= 2),
                                  lambda x: x.assign(HASLIFT=1)),
    }
    rows = []
    for act, (m, change) in acts.items():
        m = m.to_numpy()
        p1 = np.exp(pipe.predict(change(X[m].copy())))
        g = pd.DataFrame({"distrito": d["DISTRITO"].to_numpy()[m],
                          "pct": 100 * (p1 / p0[m] - 1), "eur": p1 - p0[m]})
        for dist, s in g.groupby("distrito"):
            rows.append({"accion": act, "distrito": dist, "pisos": len(s),
                         "subida_mediana_%": round(float(s["pct"].median()), 1),
                         "subida_mediana_eur": round(float(s["eur"].median()))})
    return pd.DataFrame(rows)


# =========================================================================== 4.2 comprador
def pick_buyer_case(pipe, X: pd.DataFrame, d: pd.DataFrame) -> int:
    """Piso de ejemplo, elegido con una regla fija: bien predicho (error < 5 %), con parking,
    ascensor y terraza, y precio lo más cercano a 400.000 €."""
    price = d["PRICE"].to_numpy()
    err = np.abs(np.exp(pipe.predict(X)) / price - 1)
    ok = ((err < 0.05) & (X["HASPARKINGSPACE"] == 1) & (X["HASLIFT"] == 1)
          & (X["HASTERRACE"] == 1)).to_numpy()
    idx = np.flatnonzero(ok)
    return int(idx[np.argmin(np.abs(price[idx] - 400e3))])


def buyer_concessions(pipe, row: pd.DataFrame) -> dict:
    """Ahorro de cada concesión y combinación mínima que abarata el piso un 10 %.
    Búsqueda exhaustiva: como mucho 2^10 - 1 = 1.023 combinaciones, en una sola predicción."""
    p0 = float(np.exp(pipe.predict(row))[0])
    avail = [(n, ch) for n, ok, ch in CONCESSIONS if bool(ok(row).iloc[0])]
    combos, xs = [], []
    for r in range(1, len(avail) + 1):
        for combo in itertools.combinations(avail, r):
            x = row.copy()
            for _, ch in combo:
                x = ch(x)
            combos.append(" + ".join(n for n, _ in combo))
            xs.append(x)
    p = np.exp(pipe.predict(pd.concat(xs, ignore_index=True)))
    tab = pd.DataFrame({"concesiones": combos, "n": [c.count(" + ") + 1 for c in combos],
                        "precio": p.round(), "_ahorro": 1 - p / p0})
    tab["ahorro_eur"] = (p0 - p).round()
    tab["ahorro_%"] = (100 * tab["_ahorro"]).round(2)
    tab = tab.sort_values(["n", "_ahorro"], ascending=[True, False])
    reach = tab[tab["_ahorro"] >= BUYER_TARGET]  # comparación sin redondear
    clean = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}  # noqa: E731
    return {
        "precio_predicho": round(p0),
        "concesiones_posibles": [n for n, _ in avail],
        "individuales": [clean(r) for r in tab[tab["n"] == 1].to_dict(orient="records")],
        "objetivo_%": 100 * BUYER_TARGET,
        "minima": clean(reach.iloc[0].to_dict()) if len(reach) else None,
        "maximo_ahorro": clean(tab.loc[tab["_ahorro"].idxmax()].to_dict()),
    }


def concessions_population(pipe, X: pd.DataFrame) -> pd.DataFrame:
    """Ahorro mediano de cada concesión en todos los pisos de test que la tienen."""
    p0 = np.exp(pipe.predict(X))
    rows = []
    for name, ok, change in CONCESSIONS:
        m = ok(X).to_numpy()
        p1 = np.exp(pipe.predict(change(X[m].copy())))
        s = 1 - p1 / p0[m]
        rows.append({"concesion": name, "pisos": int(m.sum()),
                     "ahorro_mediano_%": round(100 * float(np.median(s)), 1),
                     "ahorro_mediano_eur": round(float(np.median(p0[m] - p1))),
                     "encarece_%_pisos": round(100 * float((s < -1e-9).mean()), 2)})
    return pd.DataFrame(rows).sort_values("ahorro_mediano_%", ascending=False)


def relocate(pipe, row: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """El mismo piso en N_LOC ubicaciones reales de cada distrito.
    Las 6 variables de ubicación se copian JUNTAS de pisos reales (pool = train), así que cada
    combinación existe; el resto del piso no cambia."""
    p0 = float(np.exp(pipe.predict(row))[0])
    rows = []
    for dist, g in pool.groupby("DISTRITO"):
        locs = g[LOCATION].sample(min(N_LOC, len(g)), random_state=SEED).reset_index(drop=True)
        x = pd.concat([row] * len(locs), ignore_index=True)
        x[LOCATION] = locs.to_numpy()
        x = x.astype(row.dtypes.to_dict())
        p = np.exp(pipe.predict(x))
        p10, p50, p90 = np.percentile(p, [10, 50, 90])
        rows.append({"distrito": dist, "ubicaciones": len(locs),
                     "precio_p10": round(p10), "precio_mediano": round(p50),
                     "precio_p90": round(p90),
                     "ahorro_mediano_%": round(100 * (1 - p50 / p0), 1)})
    return pd.DataFrame(rows).sort_values("precio_mediano")


# =========================================================================== figuras
def fig_buyer(case: dict, reloc: pd.DataFrame, own: str) -> None:
    fs = 12
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1, 1.1]})
    p0 = case["precio_predicho"]
    ind = pd.DataFrame(case["individuales"]).sort_values("ahorro_%")
    names, vals, eurs = list(ind["concesiones"]), list(ind["ahorro_%"]), list(ind["ahorro_eur"])
    colors = ["#7f8c8d"] * len(names)
    mini = case["minima"]
    if mini and mini["n"] == 1:      # basta con una concesión: se resalta su barra
        colors[names.index(mini["concesiones"])] = NEG
    elif mini:                       # hace falta combinar: barra aparte
        names.append(f"MÍNIMO para −{case['objetivo_%']:.0f} %:\n{mini['concesiones']}")
        vals.append(mini["ahorro_%"])
        eurs.append(mini["ahorro_eur"])
        colors.append(NEG)
    a1.barh(names, vals, color=colors)
    for y_, (v, e) in enumerate(zip(vals, eurs)):
        a1.text(v + 0.2, y_, f"−{eur(e)}", va="center", fontsize=fs - 2)
    a1.axvline(100 * BUYER_TARGET, color="k", ls="--", lw=0.8)
    a1.set_xlabel("Ahorro sobre el precio predicho (%)", fontsize=fs)
    a1.tick_params(labelsize=fs)
    a1.set_xlim(0, max(vals) * 1.3)
    a1.set_title(f"¿A qué renunciar? Piso de {own}, predicho {eur(p0)}", fontsize=fs)

    r = reloc.reset_index(drop=True)
    yy = np.arange(len(r))
    is_own = (r["distrito"] == own).to_numpy()
    a2.hlines(yy, r["precio_p10"] / 1e3, r["precio_p90"] / 1e3, color="#bbb", lw=3,
              label="P10–P90 dentro del distrito")
    a2.scatter(r["precio_mediano"] / 1e3, yy, color=np.where(is_own, POS, NEG), zorder=3,
               label="Mediana")
    a2.axvline(p0 / 1e3, color=POS, ls="--", lw=0.8, label="Precio predicho en su ubicación")
    a2.set_yticks(yy, [f"{d}  ({s:+.0f} %)" if d != own else f"{d}  (su distrito)"
                       for d, s in zip(r["distrito"], -r["ahorro_mediano_%"])])
    a2.set_xlabel("Precio predicho del MISMO piso (miles de €)", fontsize=fs)
    a2.tick_params(labelsize=fs - 1)
    a2.set_title(f"El mismo piso en {N_LOC} ubicaciones reales de cada distrito\n"
                 "(entre paréntesis: cambio de la mediana frente a su precio actual)", fontsize=fs)
    a2.legend(loc="lower right", fontsize=fs - 2)
    fig.tight_layout()
    savefig(fig, "acciones_comprador.png")


def fig_audit(before: pd.DataFrame) -> None:
    """Auditoría del modelo original (las cifras del mejorado están en el JSON)."""
    tab = before
    fs = 12
    fig, ax = plt.subplots(figsize=(10, 4.2))
    yy = np.arange(len(tab))[::-1]
    ax.barh(yy, tab["baja_el_precio_%"], 0.6, color=NEG)
    for y_, v in zip(yy, tab["baja_el_precio_%"]):
        ax.text(v + 0.3, y_, f"{v:.1f} %".replace(".", ","), va="center", fontsize=fs - 1)
    ax.set_yticks(yy, tab["cambio"], fontsize=fs)
    ax.tick_params(axis="x", labelsize=fs - 1)
    ax.set_xlim(0, tab["baja_el_precio_%"].max() * 1.12)
    ax.set_xlabel("% de pisos de test en los que el cambio BAJA el precio predicho (modelo original)",
                  fontsize=fs - 1)
    savefig(fig, "acciones_monotonia.png")


# Distritos de la figura: centro y norte caros frente a periferia, y los extremos del ascensor
FIG_DISTRICTS = ["Salamanca", "Chamberí", "Chamartín", "Centro", "Fuencarral-El Pardo",
                 "San Blas-Canillejas", "Vicálvaro", "Puente de Vallecas", "Villaverde"]
FIG_ACTIONS = ["Reformar", "Ascensor (planta ≥ 2)"]


def fig_districts(tab: pd.DataFrame) -> None:
    """Acciones en filas y distritos seleccionados en columnas (ordenados por ganancia en euros)."""
    tab = tab[tab["accion"].isin(FIG_ACTIONS) & tab["distrito"].isin(FIG_DISTRICTS)]
    piv = {k: tab.pivot(index="accion", columns="distrito", values=v).loc[FIG_ACTIONS]
           for k, v in [("pct", "subida_mediana_%"), ("eur", "subida_mediana_eur"), ("n", "pisos")]}
    cols = piv["eur"].mean().sort_values(ascending=False).index
    pv, pe, pn = (piv[k][cols] for k in ("pct", "eur", "n"))
    fs = 12
    fig, ax = plt.subplots(figsize=(14, 3.6))
    im = ax.imshow(pv.to_numpy(), cmap="Greens", aspect="auto", vmin=0)
    vmax = np.nanmax(pv.to_numpy())
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v, e, n = pv.iat[i, j], pe.iat[i, j], pn.iat[i, j]
            ax.text(j, i, f"{v:+.1f} %\n{eur(e)}".replace(".", ",", 1) + (" *" if n < MIN_N else ""),
                    ha="center", va="center", fontsize=fs,
                    color="white" if v > 0.6 * vmax else "black")
    ax.set_xticks(range(pv.shape[1]), [c.replace("-", "-\n").replace("Puente de ", "Puente de\n")
                                       for c in cols], fontsize=fs)
    ax.set_yticks(range(pv.shape[0]), ["Reformar", "Ascensor\n(planta ≥ 2)"], fontsize=fs)
    ax.xaxis.tick_top()
    ax.text(0, -0.04, f"Distritos ordenados por la subida media en euros.   "
            f"* menos de {MIN_N} pisos de test: cifra poco fiable",
            transform=ax.transAxes, fontsize=fs - 1, va="top")
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label("Subida mediana (%)", fontsize=fs - 1)
    savefig(fig, "acciones_valor_distrito.png")


# =========================================================================== MAIN
def buyer(model, Xtr: pd.DataFrame, Xte: pd.DataFrame, dte: pd.DataFrame) -> dict:
    i = pick_buyer_case(model, Xte, dte)
    row = Xte.iloc[[i]].reset_index(drop=True)
    own = dte["DISTRITO"].iloc[i]
    case = buyer_concessions(model, row)
    reloc = relocate(model, row, Xtr)
    pop = concessions_population(model, Xte)
    fig_buyer(case, reloc, own)
    print(pd.DataFrame(case["individuales"]).to_string(index=False))
    print("mínima:", case["minima"])
    print(reloc.to_string(index=False))
    print(pop.to_string(index=False))
    return {
        "piso": {"ASSETID": dte["ASSETID"].iloc[i], "distrito": own,
                 "precio_real": float(dte["PRICE"].iloc[i]),
                 "metros": float(dte["CONSTRUCTEDAREA"].iloc[i]),
                 "habitaciones": int(dte["ROOMNUMBER"].iloc[i]),
                 "banos": int(dte["BATHNUMBER"].iloc[i])},
        "concesiones": case,
        "cambio_de_zona": reloc.to_dict(orient="records"),
        "concesiones_poblacion": pop.to_dict(orient="records"),
    }


def main() -> None:
    base = load_model()
    Xtr, ytr, _ = load_split("train")
    Xte, yte, dte = load_split("test")

    print("[4.1] Auditoría de coherencia y modelo mejorado (monótono, sin 10 variables)")
    before = audit(base, Xte)
    model = mono_model(Xtr, ytr).fit(Xtr, ytr)
    joblib.dump(model, MODELS / "model_monotono.joblib")
    after = audit(model, Xte)
    print(pd.concat([before.set_index("cambio")["baja_el_precio_%"].rename("antes"),
                     after.set_index("cambio")["baja_el_precio_%"].rename("despues")], axis=1))
    res = {
        "restricciones_monotonas": dict(MONOTONE),
        "variables_quitadas": LOW_SHAP,
        "auditoria_antes": before.to_dict(orient="records"),
        "auditoria_despues": after.to_dict(orient="records"),
        "metricas": {
            "test_original": metrics(yte.to_numpy(), base.predict(Xte)),
            "test_mejorado": metrics(yte.to_numpy(), model.predict(Xte)),
        },
    }
    for k, v in res["metricas"].items():
        print(f"  {k:15s} MAPE {v['MAPE_%']:.3f} %  MdAPE {v['MdAPE_%']:.3f} %")
    fig_audit(before)

    print("[4.2] Valor de cada mejora por distrito (modelo mejorado)")
    tab = value_by_district(model, Xte, dte)
    res["valor_por_distrito"] = tab.to_dict(orient="records")
    fig_districts(tab)

    print("[4.2] Compradores: concesiones y cambio de zona (modelo mejorado)")
    res["comprador"] = buyer(model, Xtr, Xte, dte)

    with open(REPORTS / "actions_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=str)


if __name__ == "__main__":
    main()
