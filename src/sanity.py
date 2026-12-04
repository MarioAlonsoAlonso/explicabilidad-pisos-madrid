"""Evaluación y sanity checks de las explicaciones.

Uso (después de src/explain.py):
    python src/sanity.py

Comprobaciones:
    1. Aleatorización de etiquetas (Adebayo et al., 2018): si se entrena con precios
       desordenados, las explicaciones SHAP deberían colapsar.
    2. Fidelidad por borrado: desordenar las variables que SHAP dice que importan debe
       empeorar el modelo más que desordenar variables al azar o las menos importantes.
       Incluye la prueba por grupos para ver el efecto de las variables redundantes.
    3. Acuerdo SHAP vs LIME en 100 pisos y estabilidad de LIME con distintas semillas.
    4. Estabilidad de SHAP al reentrenar el modelo con 5 semillas distintas.

Salidas: reports/figures/sanity_*.png, reports/sanity_results.json
"""

from __future__ import annotations

import itertools
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

from explain import POS, NEG, lime_explainer, lime_weights, savefig  # noqa: E402
from xai_common import (FIGURES, LOCATION, REPORTS, SEED, label, load_model,  # noqa: E402
                        load_split, pct, shap_values)

warnings.filterwarnings("ignore")
N_EXPLAIN = 500     # pisos de test explicados en las pruebas de reentrenamiento
N_DELETE = 4000     # pisos de test para la prueba de borrado


def mape(y_log, p_log) -> float:
    y, p = np.exp(y_log), np.exp(p_log)
    return float(100 * np.mean(np.abs(p - y) / y))


# --------------------------------------------------------------------------- 1
def label_randomization(pipe, Xtr, ytr, Xte, yte, sv_real, idx) -> dict:
    rnd = clone(pipe)
    y_shuf = pd.Series(np.random.default_rng(SEED).permutation(ytr.to_numpy()), index=ytr.index)
    rnd.fit(Xtr, y_shuf)
    Xs = rnd.named_steps["prep"].transform(Xte.iloc[idx])
    sv_rnd, _ = shap_values(rnd.named_steps["model"], Xs)
    real = pd.Series(np.abs(sv_real).mean(0), index=Xs.columns)
    fake = pd.Series(np.abs(sv_rnd).mean(0), index=Xs.columns)
    rho = spearmanr(real, fake).statistic
    per_inst = np.nanmean([np.corrcoef(a, b)[0, 1] for a, b in zip(sv_real, sv_rnd)])
    label_randomization.imps = (real, fake)  # para la figura de aleatorización y estabilidad
    return {
        "r2_test_modelo_aleatorio": round(float(r2_score(yte, rnd.predict(Xte))), 4),
        "magnitud_shap_aleatorio_vs_real": round(float(fake.sum() / real.sum()), 3),
        "spearman_importancia_real_vs_aleatorio": round(float(rho), 3),
        "correlacion_media_por_piso": round(float(per_inst), 3),
    }


# --------------------------------------------------------------------------- 2
def deletion(pipe, Xte, yte, order: list[str], k_max: int = 10) -> dict:
    rng = np.random.default_rng(SEED)
    sub = Xte.sample(N_DELETE, random_state=SEED)
    ys = yte.loc[sub.index].to_numpy()
    base = mape(ys, pipe.predict(sub))

    def curve(feats):
        out, x = [base], sub.copy()
        for c in feats[:k_max]:
            x[c] = rng.permutation(x[c].to_numpy())
            out.append(mape(ys, pipe.predict(x)))
        return out

    shap_c = curve(order)
    least_c = curve(order[::-1])
    rand_cs = [curve(list(rng.permutation(order))) for _ in range(5)]
    rand_c = list(np.mean(rand_cs, axis=0))

    # Redundancia: cada variable de ubicación por separado vs el grupo entero
    single = {}
    for c in LOCATION:
        x = sub.copy()
        x[c] = rng.permutation(x[c].to_numpy())
        single[c] = mape(ys, pipe.predict(x)) - base
    x = sub.copy()
    perm = rng.permutation(len(x))
    for c in LOCATION:  # se desordenan juntas (misma permutación) para romper solo la ubicación
        x[c] = x[c].to_numpy()[perm]
    group = mape(ys, pipe.predict(x)) - base

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5))
    ks = range(k_max + 1)
    a1.plot(ks, shap_c, "o-", color=POS, label="Orden SHAP (más importante primero)")
    a1.plot(ks, rand_c, "s--", color="#7f8c8d", label="Orden aleatorio (media de 5)")
    a1.plot(ks, least_c, "^:", color=NEG, label="Orden SHAP inverso (menos importante primero)")
    a1.set_xlabel("Nº de variables desordenadas")
    a1.set_ylabel("Error medio del modelo en test (MAPE, %)")
    a1.set_title("Fidelidad: desordenar lo que SHAP dice que importa rompe el modelo")
    a1.legend()
    names = [label(c) for c in LOCATION] + ["LAS 6 JUNTAS"]
    vals = [single[c] for c in LOCATION] + [group]
    a2.barh(names[::-1], vals[::-1], color=["#7d3c98"] + ["#bb8fce"] * len(LOCATION))
    a2.set_xlabel("Aumento del MAPE al desordenar (puntos)")
    a2.set_title(f"Redundancia: por separado suman {sum(single.values()):.1f} puntos; "
                 f"juntas, {group:.1f}")
    savefig(fig, "sanity_borrado.png")
    return {
        "mape_base": round(base, 2),
        "curva_orden_shap": [round(v, 2) for v in shap_c],
        "curva_aleatoria": [round(v, 2) for v in rand_c],
        "curva_orden_inverso": [round(v, 2) for v in least_c],
        "area_bajo_curva": {"shap": round(float(np.trapezoid(shap_c)), 1),
                            "aleatoria": round(float(np.trapezoid(rand_c)), 1),
                            "inversa": round(float(np.trapezoid(least_c)), 1)},
        "ubicacion_individual_aumento_mape": {label(c): round(v, 2) for c, v in single.items()},
        "ubicacion_suma_individuales": round(float(sum(single.values())), 2),
        "ubicacion_grupo_aumento_mape": round(group, 2),
    }


# --------------------------------------------------------------------------- 3
def shap_vs_lime(pipe, Xtr, Xte) -> dict:
    prep, lgbm = pipe.named_steps["prep"], pipe.named_steps["model"]
    ex, med = lime_explainer(prep.transform(Xtr.sample(5000, random_state=SEED)))
    sub = prep.transform(Xte.sample(100, random_state=SEED + 1))
    sv, _ = shap_values(lgbm, sub)
    overlap, sign, r2s = [], [], []
    for k in range(len(sub)):
        phi = pd.Series(sv[k], index=sub.columns)
        w, _, r2 = lime_weights(ex, med, lgbm, sub.iloc[k], num_samples=3000)
        overlap.append(len(set(phi.abs().nlargest(5).index) & set(w.abs().nlargest(5).index)) / 5)
        common = [c for c in w.index if c in phi.abs().nlargest(10).index]
        sign.extend(np.sign(phi[common]) == np.sign(w[common]))
        r2s.append(r2)

    # Estabilidad de LIME: mismo piso, 10 semillas
    row = sub.iloc[0]
    runs = [lime_weights(ex, med, lgbm, row, seed=s, num_samples=3000)[0] for s in range(10)]
    tops = [set(w.abs().nlargest(5).index) for w in runs]
    jac = np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(tops, 2)])
    W = pd.DataFrame(runs).fillna(0)
    sv_row = pd.Series(shap_values(lgbm, sub.iloc[[0]])[0][0], index=sub.columns)
    cv = (W.std() / W.abs().mean()).replace([np.inf], np.nan)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5))
    a1.hist(r2s, bins=20, color="#7f8c8d")
    a1.axvline(np.median(r2s), color=POS, ls="--", label=f"mediana {np.median(r2s):.2f}")
    a1.set_xlabel("R² del modelo lineal local de LIME")
    a1.set_ylabel("Nº de pisos")
    a1.set_title("LIME aproxima mal al modelo en la mayoría de pisos")
    a1.legend()
    cols = W.abs().mean().sort_values(ascending=False).index[:10]
    a2.boxplot([pct(W[c]) for c in cols], vert=False, tick_labels=[label(c) for c in cols],
               showfliers=True)
    a2.scatter(pct(sv_row[cols]), range(1, len(cols) + 1), color=POS, zorder=3,
               label="SHAP (exacto, siempre igual)")
    a2.axvline(0, color="k", lw=0.6)
    a2.set_xlabel("Peso (%)")
    a2.set_title(f"Mismo piso, 10 semillas de LIME (Jaccard top-5 medio = {jac:.2f})")
    a2.legend()
    savefig(fig, "sanity_shap_vs_lime.png")
    return {
        "pisos": len(sub),
        "solape_top5_medio_%": round(100 * float(np.mean(overlap)), 1),
        "mismo_signo_%": round(100 * float(np.mean(sign)), 1),
        "lime_r2_mediana": round(float(np.median(r2s)), 3),
        "lime_r2_p10_p90": [round(float(np.percentile(r2s, 10)), 3),
                            round(float(np.percentile(r2s, 90)), 3)],
        "lime_estabilidad_jaccard_top5_10_semillas": round(float(jac), 3),
        "lime_coef_variacion_mediano_pesos": round(float(cv[cols].median()), 3),
    }


# --------------------------------------------------------------------------- 4
def fig_randomization_stability(real: pd.Series, fake: pd.Series, stab: pd.Series) -> None:
    """Aleatorización de etiquetas (izq.) y estabilidad de SHAP entre
    semillas (dcha.), con las mismas 12 variables más importantes y en el mismo orden."""
    fs = 12
    top = real.sort_values(ascending=False).index[:12][::-1]
    names = [label(c) for c in top]
    yy = np.arange(len(top))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True,
                                 gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.06})
    a1.barh(yy + 0.2, pct(real[top]), 0.4, color=POS, label="Modelo real")
    a1.barh(yy - 0.2, pct(fake[top]), 0.4, color="#7f8c8d", label="Precios desordenados")
    a1.set_yticks(yy, names, fontsize=fs)
    a1.set_xlabel("|SHAP| medio (% del precio)", fontsize=fs)
    a1.set_title("Aleatorización de etiquetas", fontsize=fs)
    a1.legend(fontsize=fs - 1, loc="lower right")
    v = stab[top].to_numpy()
    a2.barh(yy, v, 0.6, color=POS)
    for y_, x_ in zip(yy, v):
        a2.text(x_ - 0.002, y_, f"{x_:.3f}".replace(".", ","), va="center", ha="right",
                color="white", fontsize=fs - 1)
    a2.set_xlim(0.9, 1.0)
    ticks = np.linspace(0.9, 1.0, 6)
    a2.set_xticks(ticks, [f"{t:.2f}".replace(".", ",") for t in ticks])
    a2.set_xlabel("Correlación de SHAP por piso entre 5 modelos", fontsize=fs)
    a2.set_title("Estabilidad al reentrenar con otra semilla", fontsize=fs)
    for ax in (a1, a2):
        ax.tick_params(axis="x", labelsize=fs - 1)
    savefig(fig, "sanity_aleatorizacion_estabilidad.png")


def shap_stability(pipe, Xtr, ytr, Xte, idx, n_models: int = 5, top=()) -> dict:
    svs, imps = [], []
    for s in range(n_models):
        m = clone(pipe).set_params(model__random_state=SEED + 100 + s)
        m.fit(Xtr, ytr)
        Xs = m.named_steps["prep"].transform(Xte.iloc[idx])
        sv, _ = shap_values(m.named_steps["model"], Xs)
        svs.append(pd.DataFrame(sv, columns=Xs.columns))
        imps.append(svs[-1].abs().mean())
    rho = [spearmanr(a, b).statistic for a, b in itertools.combinations(imps, 2)]

    def pair_corr(get):
        return float(np.mean([np.corrcoef(get(a), get(b))[0, 1]
                              for a, b in itertools.combinations(svs, 2)]))

    shap_stability.top = pd.Series({c: pair_corr(lambda d, c=c: d[c]) for c in top})
    return {
        "spearman_importancia_global_entre_semillas": round(float(np.mean(rho)), 3),
    }


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    pipe = load_model()
    Xtr, ytr, _ = load_split("train")
    Xte, yte, _ = load_split("test")
    prep, lgbm = pipe.named_steps["prep"], pipe.named_steps["model"]
    idx = np.random.default_rng(SEED).choice(len(Xte), N_EXPLAIN, replace=False)
    Xs = prep.transform(Xte.iloc[idx])  # mismas columnas que Xte, pero DISTRITO va primero
    sv_real, _ = shap_values(lgbm, Xs)
    order = list(pd.Series(np.abs(sv_real).mean(0), index=Xs.columns)
                 .sort_values(ascending=False).index)

    res = {}
    print("[1] Aleatorización de etiquetas")
    res["aleatorizacion_etiquetas"] = label_randomization(pipe, Xtr, ytr, Xte, yte, sv_real, idx)
    print("[2] Fidelidad por borrado")
    res["borrado"] = deletion(pipe, Xte, yte, order)
    print("[3] SHAP vs LIME y estabilidad de LIME")
    res["shap_vs_lime"] = shap_vs_lime(pipe, Xtr, Xte)
    print("[4] Estabilidad de SHAP al reentrenar")
    res["estabilidad_shap"] = shap_stability(pipe, Xtr, ytr, Xte, idx, top=order[:12])
    res["estabilidad_shap"]["correlacion_shap_top12"] = {
        label(c): round(float(v), 3) for c, v in shap_stability.top.items()}
    fig_randomization_stability(*label_randomization.imps, shap_stability.top)
    with open(REPORTS / "sanity_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
