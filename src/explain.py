"""Explicaciones del modelo de precio: globales, locales y contrafactuales.

Uso (después de src/train.py):
    python src/explain.py

Técnicas:
    GLOBAL  - SHAP (TreeExplainer): importancia por variable y por grupo, beeswarm, efecto
              del año de construcción y del trimestre, y mapa del efecto de la ubicación.
            - Importancia por permutación (independiente del modelo) para contrastar.
    LOCAL   - SHAP y LIME para 3 pisos concretos de test.
    ACCIÓN  - Contrafactuales / what-if: qué cambios realistas (reformar, ascensor,
              aire acondicionado, armarios) suben el precio predicho y cuánto.

Salidas: reports/figures/*.png, reports/xai_results.json.
"""

from __future__ import annotations

import itertools
import json
import re
import warnings

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from lime.lime_tabular import LimeTabularExplainer  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from xai_common import (FIGURES, LOCATION, PROCESSED, REPORTS, SEED, eur, label,  # noqa: E402
                        load_model, load_split, pct, shap_values)

warnings.filterwarnings("ignore")
POS, NEG = "#c0392b", "#2e86c1"
N_SHAP = 2000

GROUPS = {
    "Ubicación": LOCATION,
    "Tamaño": ["CONSTRUCTEDAREA", "ROOMNUMBER", "BATHNUMBER", "ISSTUDIO"],
    "Estado y calidad": ["BUILTTYPEID_1", "BUILTTYPEID_2", "BUILTTYPEID_3",
                         "CADASTRALQUALITYID", "CADCONSTRUCTIONYEAR", "AMENITYID"],
    "Edificio": ["HASLIFT", "HASDOORMAN", "HASSWIMMINGPOOL", "CADDWELLINGCOUNT",
                 "CADMAXBUILDINGFLOOR", "HASGARDEN"],
    "Planta y orientación": ["FLOORCLEAN", "FLATLOCATIONID", "ISINTOPFLOOR", "ISDUPLEX",
                             "HASNORTHORIENTATION", "HASSOUTHORIENTATION",
                             "HASEASTORIENTATION", "HASWESTORIENTATION"],
    "Extras del piso": ["HASAIRCONDITIONING", "HASPARKINGSPACE", "HASTERRACE",
                        "HASWARDROBE", "HASBOXROOM"],
    "Fecha del anuncio": ["PERIOD"],
}

# Cambios que un propietario o la comunidad pueden hacer de verdad (para contrafactuales)
ACTIONS = {
    "Reformar": {"BUILTTYPEID_2": 0, "BUILTTYPEID_3": 1},
    "Instalar ascensor": {"HASLIFT": 1},
    "Poner aire acondicionado": {"HASAIRCONDITIONING": 1},
    "Poner armarios empotrados": {"HASWARDROBE": 1},
}


CF_TARGET = 0.10  # objetivo del contrafactual: subir el precio predicho al menos un 10 %
# Pisos de la figura SHAP vs LIME. El "Piso típico" no se dibuja, pero se explica primero:
# LIME arrastra su estado aleatorio de un piso al siguiente, y quitarlo cambiaría la figura.
FIG_CASES = ["Piso de lujo", "Posible sobreprecio", "Piso a reformar"]


def savefig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =========================================================================== GLOBAL
def importance_beeswarm(sv: np.ndarray, Xs: pd.DataFrame, imp: pd.Series) -> None:
    """Figura de la memoria: importancia por variable (izq.) y beeswarm (dcha.), mismas 15 variables."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.05})
    top = imp.head(15)[::-1]
    a1.barh([label(c) for c in top.index], pct(top.values), color=POS)
    a1.set_xlabel("Efecto medio sobre el precio (|SHAP|, en % del precio)")
    a1.set_title("Importancia global por variable (SHAP, 2.000 pisos de test)")
    plt.sca(a2)  # summary_plot dibuja sobre los ejes actuales
    shap.summary_plot(sv, Xs.rename(columns=label), max_display=15, show=False,
                      plot_size=None, color_bar_label="Valor de la variable", rng=SEED)
    a2.set_title("Efecto en cada piso (color = valor de la variable)")
    a2.set_xlabel("Valor SHAP (impacto en el log del precio)", fontsize=10)
    a2.tick_params(axis="y", labelleft=False)  # mismas variables y orden que a la izquierda
    a2.tick_params(axis="x", labelsize=10)
    a2.set_ylim(a1.get_ylim())                 # alinear las filas de ambos paneles
    cbar = fig.axes[-1]
    cbar.set_yticklabels(["Bajo", "Alto"])
    cbar.set_ylabel("Valor de la variable", fontsize=10)
    savefig(fig, "shap_importancia_beeswarm.png")


def global_importance(sv: np.ndarray, Xs: pd.DataFrame, pipe, Xte, yte) -> dict:
    imp = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)

    # Importancia agrupada: por aditividad de SHAP se pueden sumar las columnas de un grupo
    grp = pd.Series({g: np.abs(sv[:, [Xs.columns.get_loc(c) for c in cols]].sum(1)).mean()
                     for g, cols in GROUPS.items()}).sort_values(ascending=False)

    importance_beeswarm(sv, Xs, imp)

    # Importancia por permutación: cuánto empeora el error si desordeno una variable.
    sub = Xte.sample(4000, random_state=SEED)
    pi = permutation_importance(pipe, sub, yte.loc[sub.index], scoring="neg_mean_absolute_error",
                                n_repeats=5, random_state=SEED, n_jobs=1)
    pimp = pd.Series(pi.importances_mean, index=sub.columns).reindex(imp.index)
    rho = spearmanr(imp.values, pimp.values).statistic
    top15 = imp.head(15).index
    rho15 = spearmanr(imp[top15], pimp[top15]).statistic

    fig, ax = plt.subplots(figsize=(10, 6.5))
    yy = np.arange(len(top15))[::-1]
    ax.barh(yy + 0.2, imp[top15] / imp.max(), 0.4, color=POS, label="SHAP (|valor| medio)")
    ax.barh(yy - 0.2, pimp[top15] / pimp.max(), 0.4, color="#7f8c8d",
            label="Permutación (aumento del error)")
    ax.set_yticks(yy, [label(c) for c in top15])
    ax.set_xlabel("Importancia relativa (1 = la más importante)")
    ax.set_title(f"SHAP vs permutación  —  correlación de rangos ρ = {rho:.2f} (top 15: {rho15:.2f})")
    ax.legend()
    savefig(fig, "shap_vs_permutacion.png")

    return {
        "shap_media_abs_pct": pct(imp).round(2).to_dict(),
        "permutacion_aumento_MAE_log": pimp.round(4).to_dict(),
        "spearman_shap_vs_permutacion": round(float(rho), 3),
        "spearman_top15": round(float(rho15), 3),
        "grupos_pct": pct(grp).round(2).to_dict(),
    }


def year_period_map(sv: np.ndarray, Xs: pd.DataFrame) -> None:
    """Figura de la memoria: año de construcción, trimestre y mapa de la ubicación, en una fila."""
    fs = 12
    col = {c: i for i, c in enumerate(Xs.columns)}
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 0.75, 0.95]})

    a1.scatter(Xs["CADCONSTRUCTIONYEAR"], pct(sv[:, col["CADCONSTRUCTIONYEAR"]]), s=5, alpha=0.4, color=POS)
    a1.set_xlim(1850, 2020)
    a1.set_xlabel("Año de construcción", fontsize=fs)
    a1.set_title("Año de construcción", fontsize=fs)

    per = Xs["PERIOD"].astype(str)
    a2.boxplot([pct(sv[per == p, col["PERIOD"]]) for p in sorted(per.unique())],
               tick_labels=["T1", "T2", "T3", "T4"], showfliers=False)
    a2.set_xlabel("Trimestre de 2018", fontsize=fs)
    a2.set_title("Fecha del anuncio", fontsize=fs)
    for ax in (a1, a2):
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel("Efecto en el precio (%)", fontsize=fs)
        ax.tick_params(labelsize=fs - 1)

    loc = pct(sv[:, [col[c] for c in LOCATION]].sum(1))
    gpd.read_file(PROCESSED / "distritos.geojson").plot(ax=a3, facecolor="#f4f4f4", edgecolor="#999", lw=0.4)
    lim = np.percentile(np.abs(loc), 98)
    sc = a3.scatter(Xs["LONGITUDE"], Xs["LATITUDE"], c=np.clip(loc, -lim, lim), cmap="RdBu_r",
                    vmin=-lim, vmax=lim, s=5)
    cb = fig.colorbar(sc, ax=a3, fraction=0.04, pad=0.02)
    cb.set_label("Efecto de la ubicación (%)", fontsize=fs - 1)
    cb.ax.tick_params(labelsize=fs - 2)
    a3.set_aspect(1 / np.cos(np.radians(40.42)))
    a3.set_xlim(-3.80, -3.55)
    a3.set_ylim(40.33, 40.52)
    a3.set_xticks([]), a3.set_yticks([])
    a3.set_xlabel(""), a3.set_ylabel("")
    a3.set_title("Ubicación (6 variables sumadas)", fontsize=fs)
    fig.tight_layout()
    savefig(fig, "shap_anio_trimestre_mapa.png")


# =========================================================================== LOCAL
def pick_cases(df: pd.DataFrame, pred_log: np.ndarray) -> dict[str, int]:
    """Elige 4 pisos de test de forma reproducible (índices posicionales)."""
    price = df["PRICE"].to_numpy()
    ratio = price / np.exp(pred_log)
    err = np.abs(ratio - 1)
    idx = np.arange(len(df))
    lux = idx[(price > 1.5e6) & (err < 0.10)]
    lux = lux[np.argsort(price[lux])[len(lux) // 2]]
    ok = err < 0.05
    typical = idx[ok][np.argmin(np.abs(np.log(price[ok]) - np.median(np.log(price))))]
    mid = (price > 150e3) & (price < 1e6)
    over = idx[mid][np.argmin(np.abs(ratio[mid] - np.quantile(ratio[mid], 0.99)))]
    ref = idx[(df["BUILTTYPEID_2"].to_numpy() == 1) & (err < 0.10)]
    ref = ref[np.argmin(np.abs(price[ref] - np.median(price[df["BUILTTYPEID_2"] == 1])))]
    return {"Piso típico": int(typical), "Piso de lujo": int(lux),
            "Posible sobreprecio": int(over), "Piso a reformar": int(ref)}


def fmt_value(c: str, v) -> str:
    if pd.isna(v):
        return "?"
    if c == "DISTRITO":
        return ""
    if c.startswith(("HAS", "IS", "BUILTTYPEID")):
        return "sí" if v == 1 else "no"
    if c in ("LATITUDE", "LONGITUDE"):
        return f"{v:.3f}".replace(".", ",")
    if c.startswith("DISTANCE"):
        return f"{v:.1f} km".replace(".", ",")
    return f"{v:g}"


def lime_explainer(Xt_train: pd.DataFrame) -> tuple[LimeTabularExplainer, pd.Series]:
    """LIME no admite NaN: relleno con la mediana de train (solo para LIME)."""
    med = Xt_train.median()
    bins = [i for i, c in enumerate(Xt_train.columns) if c.startswith(("HAS", "IS", "BUILTTYPEID"))]
    ex = LimeTabularExplainer(Xt_train.fillna(med).to_numpy(), feature_names=list(Xt_train.columns),
                              categorical_features=bins, mode="regression",
                              discretize_continuous=True, random_state=SEED)
    return ex, med


def lime_weights(ex, med, lgbm, row: pd.Series, n_features=10, seed=SEED, num_samples=5000):
    ex.random_state = np.random.RandomState(seed)
    exp = ex.explain_instance(row.fillna(med).to_numpy(), lgbm.predict,
                              num_features=n_features, num_samples=num_samples)
    names = row.index
    w = pd.Series({names[i]: v for i, v in exp.as_map()[1]})
    # as_map() y as_list() vienen en el mismo orden: (índice, peso) y (regla en texto, peso)
    rules = {names[i]: short_rule(r, names[i])
             for (i, _), (r, _) in zip(exp.as_map()[1], exp.as_list())}
    return w, rules, exp.score


SHORT = {"CONSTRUCTEDAREA": "Superficie", "DISTRITO": "Distrito", "DISTANCE_TO_CITY_CENTER": "Dist. Sol",
         "DISTANCE_TO_CASTELLANA": "Dist. Castellana", "DISTANCE_TO_METRO": "Dist. metro",
         "CADDWELLINGCOUNT": "Viviendas edif.", "CADMAXBUILDINGFLOOR": "Plantas edif.",
         "CADCONSTRUCTIONYEAR": "Año constr.", "CADASTRALQUALITYID": "Calidad catastral",
         "FLATLOCATIONID": "Ext./int.", "HASAIRCONDITIONING": "Aire acond.", "HASWARDROBE": "Armarios",
         "BUILTTYPEID_3": "Buen estado"}


def short(c: str) -> str:
    return SHORT.get(c, label(c))


def _short_num(c: str, v: float) -> str:
    """Número corto para las etiquetas de la figura local."""
    if c == "DISTRITO":  # log(precio medio) -> miles de €
        return f"{np.exp(v) / 1000:.0f} k€"
    if c == "CONSTRUCTEDAREA":
        return f"{v:.0f} m²"
    if c.startswith("DISTANCE"):
        return f"{v:.1f} km".replace(".", ",")
    return f"{v:.2f}".replace(".", ",") if abs(v - round(v)) > 1e-9 else f"{v:.0f}"


def short_rule(rule: str, c: str) -> str:
    """Regla de LIME en forma corta: 'Superficie 62–82 m²', 'Distrito ≤ 173 k€', 'Ascensor sí'."""
    if c.startswith(("HAS", "IS", "BUILTTYPEID")):
        return f"{short(c)} {'sí' if float(rule.split('=')[-1]) == 1 else 'no'}"
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", rule.replace(c, ""))]
    if len(nums) == 2:  # a < X <= b
        lo, hi = (_short_num(c, n) for n in nums)
        unit = next((u for u in (" k€", " m²", " km") if lo.endswith(u)), "")
        return f"{short(c)} {lo.removesuffix(unit)}–{hi}"
    op = "≤" if "<=" in rule else ">" if ">" in rule else "<"
    return f"{short(c)} {op} {_short_num(c, nums[0])}"


def local_explanations(pipe, Xte, dfte, Xt_train) -> tuple[dict, dict]:
    prep, lgbm = pipe.named_steps["prep"], pipe.named_steps["model"]
    pred = pipe.predict(Xte)
    cases = pick_cases(dfte, pred)
    Xt = prep.transform(Xte.iloc[list(cases.values())])
    sv, base = shap_values(lgbm, Xt)
    ex, med = lime_explainer(Xt_train)
    out = {}
    # 2 filas (SHAP arriba, LIME abajo) x 1 columna por piso
    fs = 13  # letra grande: la figura se reduce mucho al ancho de página
    fig, axs = plt.subplots(2, len(FIG_CASES), figsize=(5.2 * len(FIG_CASES), 9.5))
    for k, (name, i) in enumerate(cases.items()):
        row, phi = Xt.iloc[k], pd.Series(sv[k], index=Xt.columns)
        top = phi.abs().sort_values(ascending=False).index[:10]
        rest = phi.drop(top).sum()
        real, p = float(dfte["PRICE"].iloc[i]), float(np.exp(pred[i]))
        w, rules, r2 = lime_weights(ex, med, lgbm, row)
        top5_s, top5_l = set(phi.abs().nlargest(5).index), set(w.abs().nlargest(5).index)
        common = list(set(phi.abs().nlargest(10).index) & set(w.index))
        out[name] = {
            "ASSETID": dfte["ASSETID"].iloc[i], "distrito": dfte["DISTRITO"].iloc[i],
            "precio_real": real, "precio_predicho": round(p), "real/predicho": round(real / p, 3),
            "metros": int(dfte["CONSTRUCTEDAREA"].iloc[i]),
            "shap_top_pct": {label(c): round(float(pct(phi[c])), 1) for c in top},
            "lime_top_pct": {rules.get(c, c): round(float(pct(w[c])), 1) for c in w.index},
            "lime_r2_local": round(float(r2), 3),
            "solape_top5_shap_lime": len(top5_s & top5_l),
            "mismo_signo_en_comunes_%": round(100 * float(np.mean(
                [np.sign(phi[c]) == np.sign(w[c]) for c in common])), 0) if common else None,
        }
        if name not in FIG_CASES:
            continue
        ax = axs[0, FIG_CASES.index(name)]
        vals = list(pct(phi[top].values)) + [pct(rest)]
        labs = [f"{short(c)} {fmt_value(c, Xte[c].iloc[i] if c in Xte else row[c])}"
                f"{' m²' if c == 'CONSTRUCTEDAREA' else ''}".strip()
                for c in top] + [f"otras {len(phi) - 10}"]
        if "DISTRITO" in top:
            labs[list(top).index("DISTRITO")] = dfte["DISTRITO"].iloc[i].replace("Puente de ", "P. ")
        ax.barh(labs[::-1], vals[::-1], color=[POS if v > 0 else NEG for v in vals[::-1]])
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(f"{name} — SHAP\nreal {eur(real)} · pred. {eur(p)}", fontsize=fs)
        ax.set_xlabel("Efecto sobre el precio (%)", fontsize=fs)
        ax.tick_params(labelsize=fs)

        ax = axs[1, FIG_CASES.index(name)]
        wl = w.reindex(w.abs().sort_values().index)
        ax.barh([rules[c] for c in wl.index], pct(wl.values),
                color=[POS if v > 0 else NEG for v in wl.values])
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(f"{name} — LIME\nR² del modelo local = {r2:.2f}".replace(".", ","), fontsize=fs)
        ax.set_xlabel("Peso en el modelo lineal local (%)", fontsize=fs)
        ax.tick_params(labelsize=fs)
    fig.tight_layout(w_pad=1.0, h_pad=1.5)
    savefig(fig, "local_shap_vs_lime.png")
    return out, cases


# =========================================================================== CONTRAFACTUALES
def counterfactuals(pipe, Xte, dfte, case_idx: int) -> dict:
    """Contrafactual mínimo: el menor conjunto de acciones que sube el precio >= 10 %."""
    base_row = Xte.iloc[[case_idx]]
    p0 = float(np.exp(pipe.predict(base_row))[0])
    avail = [a for a, ch in ACTIONS.items() if any(base_row[c].iloc[0] != v for c, v in ch.items())]
    rows = []
    for r in range(1, len(avail) + 1):
        for combo in itertools.combinations(avail, r):
            x = base_row.copy()
            for a in combo:
                for c, v in ACTIONS[a].items():
                    x[c] = v
            p = float(np.exp(pipe.predict(x))[0])
            rows.append({"acciones": " + ".join(combo), "n": r, "precio": round(p),
                         "subida_eur": round(p - p0), "_subida": p / p0 - 1})
    tab = pd.DataFrame(rows).sort_values(["n", "_subida"], ascending=[True, False])
    # Se compara con la subida SIN redondear (antes, +9,96 % se redondeaba a 10,0 y "pasaba")
    reach = tab[tab["_subida"] >= CF_TARGET]
    tab["subida_%"] = (100 * tab["_subida"]).round(2)
    tab = tab.drop(columns="_subida")
    best = tab.loc[tab["subida_%"].idxmax()].to_dict()
    minimal = tab.loc[reach.index[0]].to_dict() if len(reach) else None
    return {"precio_actual_predicho": round(p0), "acciones_posibles": avail,
            "todas": tab.to_dict(orient="records"),
            "objetivo_%": 100 * CF_TARGET,
            "contrafactual_minimo": minimal,
            "objetivo_alcanzable": minimal is not None,
            "maxima_subida_posible": best}


def what_if_population(pipe, Xte, dfte) -> dict:
    """Efecto medio de reformar y de instalar ascensor sobre todos los pisos de test elegibles."""
    out = {}
    # Reformar: pisos marcados como 'a reformar'
    m = Xte["BUILTTYPEID_2"] == 1
    x0 = Xte[m]
    x1 = x0.assign(BUILTTYPEID_2=0, BUILTTYPEID_3=1)
    p0, p1 = np.exp(pipe.predict(x0)), np.exp(pipe.predict(x1))
    g = pd.DataFrame({"gain_pct": 100 * (p1 / p0 - 1), "gain_eur": p1 - p0,
                      "zona": pd.cut(x0["DISTANCE_TO_CITY_CENTER"], [0, 2, 4, 7, 20],
                                     labels=["<2 km de Sol", "2-4 km", "4-7 km", ">7 km"])})
    out["reformar"] = {
        "pisos": int(m.sum()),
        "subida_mediana_%": round(float(g["gain_pct"].median()), 1),
        "subida_mediana_eur": round(float(g["gain_eur"].median())),
        "por_zona": g.groupby("zona", observed=True).agg(
            pisos=("gain_pct", "size"), subida_mediana_pct=("gain_pct", "median"),
            subida_mediana_eur=("gain_eur", "median")).round(1).reset_index().to_dict(orient="records"),
    }
    # Ascensor: pisos sin ascensor, por planta
    m = (Xte["HASLIFT"] == 0) & Xte["FLOORCLEAN"].notna()
    x0 = Xte[m]
    p0, p1 = np.exp(pipe.predict(x0)), np.exp(pipe.predict(x0.assign(HASLIFT=1)))
    planta = pd.cut(x0["FLOORCLEAN"], [-2, 0, 1, 2, 3, 20], labels=["bajo/sótano", "1ª", "2ª", "3ª", "4ª+"])
    lift = pd.DataFrame({"planta": planta, "gain_pct": 100 * (p1 / p0 - 1), "gain_eur": p1 - p0})
    out["ascensor"] = {
        "pisos": int(m.sum()),
        "por_planta": lift.groupby("planta", observed=True).agg(
            pisos=("gain_pct", "size"), subida_mediana_pct=("gain_pct", "median"),
            subida_mediana_eur=("gain_eur", "median")).round(1).reset_index().to_dict(orient="records"),
    }
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    rz = pd.DataFrame(out["reformar"]["por_zona"])
    a1.bar(rz["zona"].astype(str), rz["subida_mediana_pct"], color="#27ae60")
    for i, r in rz.iterrows():
        a1.text(i, r["subida_mediana_pct"] + 0.3, eur(r["subida_mediana_eur"]), ha="center")
    a1.set_ylabel("Subida mediana del precio predicho (%)")
    a1.set_title(f"Qué pasaría si se reforma ({out['reformar']['pisos']} pisos 'a reformar' de test)")
    lp = pd.DataFrame(out["ascensor"]["por_planta"])
    a2.bar(lp["planta"].astype(str), lp["subida_mediana_pct"], color="#8e44ad")
    for i, r in lp.iterrows():
        a2.text(i, r["subida_mediana_pct"] + 0.3, eur(r["subida_mediana_eur"]), ha="center")
    a2.set_ylabel("Subida mediana del precio predicho (%)")
    a2.set_title(f"Qué pasaría si se instala ascensor ({out['ascensor']['pisos']} pisos sin ascensor)")
    a1.margins(y=0.12)
    a2.margins(y=0.12)
    savefig(fig, "whatif_reforma_ascensor.png")
    return out


# =========================================================================== MAIN
def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    pipe = load_model()
    prep, lgbm = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xtr, ytr, _ = load_split("train")
    Xte, yte, dfte = load_split("test")
    Xt_te = prep.transform(Xte)
    Xt_tr = prep.transform(Xtr.sample(5000, random_state=SEED))

    print("[1] SHAP global")
    sidx = np.random.default_rng(SEED).choice(len(Xte), N_SHAP, replace=False)
    Xs = Xt_te.iloc[sidx]
    sv, base = shap_values(lgbm, Xs)
    err = np.abs(sv.sum(1) + base - lgbm.predict(Xs)).max()
    res = {"shap_base_log": base, "shap_base_eur": float(np.exp(base)),
           "shap_error_aditividad_max": float(err), "n_shap": N_SHAP}
    res["global"] = global_importance(sv, Xs, pipe, Xte, yte)
    year_period_map(sv, Xs)

    print("[2] Explicaciones locales (SHAP + LIME)")
    res["locales"], cases = local_explanations(pipe, Xte, dfte, Xt_tr)

    print("[3] Contrafactuales y what-if")
    res["contrafactual_piso_a_reformar"] = counterfactuals(pipe, Xte, dfte, cases["Piso a reformar"])
    res["what_if"] = what_if_population(pipe, Xte, dfte)

    with open(REPORTS / "xai_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
