"""
CHART PLANNER

Choisit les graphiques et calcule les KPIs avec des RÈGLES (en Python), pas avec l'IA.

Pourquoi : un LLM laissé libre choisit presque toujours des barres, et peut se tromper de
chiffre. Ici :
- le TYPE de graphique découle de la forme des données (règles ci-dessous) ;
- les DONNÉES des graphiques et les VALEURS des KPIs sont calculées par Pandas ;
- l'IA raisonne sur le problème métier, CHOISIT dans ce catalogue valide et écrit les textes ; Python
  vérifie son choix (ids valides, pas deux graphiques sur les mêmes données, types variés).

Règles de type de graphique :
- évolution dans le temps (≥ 4 périodes)            → line
- part d'un total (mesure additive, 2 à 6 groupes)  → doughnut (4-6) / pie (2-3)
- classement / comparaison de groupes               → bar (10 groupes max, triés)
- relation entre deux mesures (|r| ≥ 0,4, n ≥ 10)   → scatter
- répartition d'une note / d'un taux / d'une durée  → bar (histogramme)
Un seul graphique par couple (dimension, mesure), pénalité si le même type revient,
plafond par type : le rapport est donc toujours varié quand les données le permettent.
"""

import re
import warnings
from typing import Optional

import numpy as np
import pandas as pd

from app.services.openai_service import (
    _role, _metric_for, _fmt, _pct, _tokens, _slope_rel, _even_sample,
)

MAX_CHARTS = 4
MAX_KPIS = 5
MAX_POOL_CHARTS = 14      # taille du catalogue de graphiques proposé à l'IA
_RATIO_NUM_TOKENS = {"marge", "margin", "profit", "benefice", "cout", "cost", "depense", "charge", "remise", "discount", "frais"}
MIN_SCORE = 0.3          # sous ce score, un graphique n'est pas ajouté (au-delà de 2)
REPEAT_PENALTY = 0.6      # score × 0,6 par graphique du même type déjà retenu
SAME_MEASURE_PENALTY = 0.8
BOUND_BONUS = 0.35        # priorité aux analyses choisies par l'utilisateur
TYPE_CAP = {"bar": 2, "line": 2, "pie": 2, "scatter": 1}   # pie et doughnut partagent « pie »

_UNIT_BY_ROLE = {"montant": "money", "prix_unitaire": "money", "quantite": "qty",
                 "taux": "pct", "note": "score", "duree": "duration"}
_ROLE_ORDER = {"montant": 0, "quantite": 2, "prix_unitaire": 3, "note": 4, "taux": 5, "duree": 6}


# ============================================================================
# OUTILS
# ============================================================================

def _f(v, nd: int = 2) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return 0.0
    if x != x or x in (float("inf"), float("-inf")):
        return 0.0
    return round(x, nd)


def _c(x, nd: int = 1) -> str:
    """Nombre à virgule décimale française."""
    return f"{x:.{nd}f}".replace(".", ",")


def _signed_pct(x: float) -> str:
    return f"{x:+.1f}".replace(".", ",") + " %"


def _detect_currency(columns) -> str:
    toks = set()
    for col in columns:
        toks.update(_tokens(col))
    blob = " ".join(str(c) for c in columns)
    if "€" in blob or toks & {"eur", "euro", "euros"}:
        return "€"
    if "$" in blob or toks & {"usd", "dollar", "dollars"}:
        return "$"
    if "£" in blob or toks & {"gbp"}:
        return "£"
    return "FCFA"


def _is_identifier(df: pd.DataFrame, col: str) -> bool:
    if _role(col) == "identifiant":
        return True
    s = df[col].dropna()
    return bool(pd.api.types.is_integer_dtype(df[col]) and len(s) >= 20 and s.nunique() == len(s))


def _mean_label(label: str) -> str:
    return label if label.lower().startswith("moyenne") else f"Moyenne de {label}"


def _cap_family(ctype: str) -> str:
    return "pie" if ctype in ("pie", "doughnut") else ctype


# ============================================================================
# CONTEXTE : mesures, dimensions, date, devise
# ============================================================================

class _Ctx:
    def __init__(self, df: pd.DataFrame, metadata: dict):
        self.df = df
        self.meta = metadata or {}
        self.n = len(df)
        self.currency = _detect_currency(df.columns)
        self.specs = self._make_specs()
        self.date_col, self.dates = self._pick_date()
        self.dims = self._make_dims()

    # — mesures —
    def _make_specs(self) -> dict:
        num_cols = [c for c in (self.meta.get("numeric_columns") or []) if c in self.df.columns]
        if not num_cols:
            num_cols = self.df.select_dtypes(include="number").columns.tolist()
        specs = {}
        for col in num_cols:
            if _is_identifier(self.df, col):
                continue
            s = pd.to_numeric(self.df[col], errors="coerce")
            if s.notna().sum() == 0:
                continue
            role = _role(col)
            specs[col] = {"name": col, "label": col, "col": col, "series": s, "role": role,
                          "metric": _metric_for(col), "estimate": False}

        # Pas de colonne montant : CA estimé ligne par ligne = quantité × prix unitaire
        if not any(sp["role"] == "montant" for sp in specs.values()):
            q = next((c for c, sp in specs.items() if sp["role"] == "quantite"), None)
            p = next((c for c, sp in specs.items() if sp["role"] == "prix_unitaire"), None)
            if q and p:
                specs["CA estimé"] = {"name": "CA estimé", "label": "CA estimé (estimation)", "col": None,
                                      "series": specs[q]["series"] * specs[p]["series"], "role": "montant",
                                      "metric": "sum", "estimate": True, "from": (q, p)}

        for sp in specs.values():
            sp["unit_kind"] = _UNIT_BY_ROLE.get(sp["role"], "number")
            mx = sp["series"].max()
            sp["pct_scale"] = 100 if (sp["unit_kind"] == "pct" and mx <= 1) else 1
            if sp["unit_kind"] == "pct" and mx > 100:
                sp["unit_kind"] = "number"

        ordered = sorted(specs.values(), key=lambda s: (
            _ROLE_ORDER.get(s["role"], 9) + (0.5 if s["estimate"] else 0)))
        return {s["name"]: s for s in ordered[:5]}

    # — date —
    def _pick_date(self):
        for c in (self.meta.get("date_columns") or []):
            if c not in self.df.columns:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(self.df[c], errors="coerce")
            if parsed.notna().mean() >= 0.8:
                return c, parsed
        return None, None

    # — dimensions (catégories) —
    def _make_dims(self) -> dict:
        cols = (self.meta.get("categorical_columns") or []) + (self.meta.get("text_columns") or [])
        cols += [c for c in self.df.columns
                 if pd.api.types.is_object_dtype(self.df[c]) or pd.api.types.is_string_dtype(self.df[c])]
        out, seen = {}, set()
        for c in cols:
            if c in seen or c not in self.df.columns or c == self.date_col or c in self.specs:
                continue
            seen.add(c)
            if _role(c) == "identifiant":
                continue
            s = self.df[c].dropna()
            k = int(s.nunique())
            if k < 2 or k > 200:
                continue
            if len(s) >= 30 and k > 0.5 * len(s):   # presque unique par ligne : identifiant / texte libre
                continue
            out[c] = k
        return dict(sorted(out.items(), key=lambda kv: (0 if 3 <= kv[1] <= 12 else 1, kv[1])))

    # — formatage —
    def fv(self, spec: dict, v) -> str:
        k = spec["unit_kind"]
        if k == "money":
            return f"{_fmt(v)} {self.currency}"
        if k == "pct":
            return f"{_fmt(v * spec['pct_scale'])} %"
        return _fmt(v)

    def dim_ok(self, col: str) -> bool:
        if col not in self.df.columns or col in self.specs or col == self.date_col:
            return False
        k = self.df[col].dropna().nunique()
        return 2 <= k <= 200

    def agg_name(self, spec) -> str:
        return "total" if spec["metric"] == "sum" else "moyenne"

    def ds_label(self, spec) -> str:
        return f"{'Total' if spec['metric'] == 'sum' else 'Moyenne'} {spec['label']}"


# ============================================================================
# AGRÉGATIONS
# ============================================================================

def _group(ctx: _Ctx, dim: str, spec: dict) -> Optional[pd.DataFrame]:
    d = pd.DataFrame({"g": ctx.df[dim], "v": spec["series"]}).dropna()
    if d.empty:
        return None
    d["g"] = d["g"].astype(str)
    grp = d.groupby("g")["v"].agg(["sum", "mean", "count"])
    return grp.sort_values(spec["metric"], ascending=False)


def _trend_info(vals: list):
    """(libellé, variation % début → fin) — même règle que le résumé de faits."""
    n = len(vals)
    if n < 4:
        return "PEU DE POINTS", None
    first, last = vals[0], vals[-1]
    s = _slope_rel(vals)
    if abs(s) > 0.10 and (last - first) * s < 0:
        label = "IRRÉGULIÈRE"
    else:
        label = "HAUSSE" if s > 0.10 else "BAISSE" if s < -0.10 else "STABLE"
    pct = (last - first) / abs(first) * 100 if first else None
    return label, pct


def _time_series(ctx: _Ctx, spec: dict) -> Optional[dict]:
    if ctx.dates is None:
        return None
    d = pd.DataFrame({"d": ctx.dates, "v": spec["series"]}).dropna()
    if len(d) < 4:
        return None
    dmin, dmax = d["d"].min().normalize(), d["d"].max().normalize()
    span = (dmax - dmin).days
    if span > 180:
        gran, freq = "mensuelle", "M"
    elif span > 45:
        gran, freq = "hebdomadaire", "W"
    else:
        gran, freq = "journalière", "D"

    per = d["d"].dt.normalize() if freq == "D" else d["d"].dt.to_period(freq)
    agg = d.groupby(per)["v"].agg("sum" if spec["metric"] == "sum" else "mean")
    if len(agg) < 4:
        return None

    labels, inc_first, inc_last = [], False, False
    for i, p in enumerate(agg.index):
        if freq == "D":
            labels.append(p.date().isoformat())
        elif freq == "W":
            labels.append(p.start_time.date().isoformat())
        else:
            labels.append(str(p))
        if freq != "D":
            if i == 0 and p.start_time.normalize() < dmin:
                inc_first = True
            if i == len(agg) - 1 and p.end_time.normalize() > dmax:
                inc_last = True
    values = [_f(v) for v in agg.values.tolist()]

    if len(values) > 36:                      # on garde les périodes les PLUS RÉCENTES
        cut = len(values) - 36
        values, labels = values[cut:], labels[cut:]
        inc_first = False
    return {"labels": labels, "values": values, "gran": gran,
            "inc_first": inc_first, "inc_last": inc_last}


def _complete_values(ts: dict, spec: dict):
    """Périodes comparables : pour un total, on écarte les périodes tronquées (début / fin)."""
    labels, vals = list(ts["labels"]), list(ts["values"])
    if spec["metric"] == "sum":
        if ts["inc_last"] and len(vals) > 1:
            labels, vals = labels[:-1], vals[:-1]
        if ts["inc_first"] and len(vals) > 1:
            labels, vals = labels[1:], vals[1:]
    return labels, vals


# ============================================================================
# CANDIDATS DE GRAPHIQUES
# ============================================================================

def _candidate(family, ctype, group, measure, dim, score, chart, facts, title, desc, decision, bound=None):
    return {"family": family, "type": ctype, "group": group, "measure": measure, "dim": dim,
            "score": score, "bound": bound, "chart": chart, "facts": facts,
            "title": title, "description": desc, "decision": decision}


def _rank_facts(ctx, dim, spec, grp):
    key = spec["metric"]
    vals, labs, k = grp[key], list(grp.index), len(grp)
    top = f"{spec['label']} par {dim} ({ctx.agg_name(spec)}, {k} modalités) : n°1 {labs[0]} = {ctx.fv(spec, vals.iloc[0])}"
    additive = key == "sum" and (vals >= 0).all() and vals.sum() > 0
    if additive:
        top += f" ({_pct(vals.iloc[0], vals.sum())} du total)"
    if k >= 2:
        top += f" ; n°2 {labs[1]} = {ctx.fv(spec, vals.iloc[1])}"
    top += f" ; dernier {labs[-1]} = {ctx.fv(spec, vals.iloc[-1])}"
    if vals.iloc[-1] > 0 and vals.iloc[0] > 0 and k >= 3:
        top += f" ; écart n°1/dernier ×{_c(vals.iloc[0] / vals.iloc[-1])}"
    top += f" ; n°1 = {int(grp['count'].iloc[0])} lignes"
    lines = [top + "."]
    if additive and k >= 4:
        lines.append(f"Les 3 premiers ({', '.join(labs[:3])}) pèsent {_pct(vals.iloc[:3].sum(), vals.sum())} du total.")
    return lines


def _cand_group(ctx: _Ctx, dim: str, spec: dict, bound=None) -> list:
    """Candidats « part du total » (doughnut/pie) et « classement » (bar) pour (dim, mesure)."""
    grp = _group(ctx, dim, spec)
    if grp is None or len(grp) < 2:
        return []
    key, k = spec["metric"], len(grp)
    vals = grp[key]
    facts = _rank_facts(ctx, dim, spec, grp)
    group_key = (dim, spec["name"])
    additive = key == "sum" and (vals >= 0).all() and vals.sum() > 0
    importance = 0.15 if spec["role"] == "montant" else 0.05 if spec["role"] == "quantite" else 0.0
    out = []
    labs = list(grp.index)

    top_share = float(vals.iloc[0] / vals.sum()) if additive else 0.0
    best_txt = f"{labs[0]} = {ctx.fv(spec, vals.iloc[0])}"

    if additive and (k <= 6 or top_share >= 0.4):
        if k > 6:
            l = labs[:5] + ["Autres"]
            v = [_f(x) for x in vals.iloc[:5]] + [_f(vals.iloc[5:].sum())]
            facts = facts + [f"Graphique : 5 premiers + « Autres » ({k - 5} modalités regroupées)."]
        else:
            l, v = labs, [_f(x) for x in vals]
        ctype = "pie" if len(l) <= 3 else "doughnut"
        chart = {"type": ctype, "data": {"labels": l, "datasets": [{"data": v}]},
                 "options": {"show_legend": True, "stacked": False}}
        score = 0.9 + importance + (0.1 if top_share >= 0.4 else 0.0)
        if k >= 4 and top_share < 0.35:
            score -= 0.2          # répartition quasi uniforme : le classement (bar) est plus parlant
        out.append(_candidate(
            "share", ctype, group_key, spec["name"], dim, score, chart, facts,
            f"{labs[0]} pèse {_pct(vals.iloc[0], vals.sum())} du {spec['label']}",
            f"{spec['label']} par {dim} : {best_txt}.", "", bound))

    # classement (bar) : toujours proposé ; sert de repli si le quota de camemberts est atteint
    top = grp.iloc[:10]
    tv = top[key]
    spread = float(tv.iloc[0] / tv.iloc[-1]) if (tv.iloc[-1] > 0 and tv.iloc[0] > 0) else 2.0
    score = 0.7 + importance
    if key == "mean" and spread < 1.15:
        score *= 0.6                                   # écarts faibles : peu informatif
    chart = {"type": "bar",
             "data": {"labels": list(top.index),
                      "datasets": [{"label": ctx.ds_label(spec), "data": [_f(x) for x in tv]}]},
             "options": {"x_label": dim, "y_label": ctx.ds_label(spec), "show_legend": True, "stacked": False}}
    f2 = facts + ([f"Graphique : 10 premiers sur {k} modalités."] if k > 10 else [])
    out.append(_candidate(
        "ranking", "bar", group_key, spec["name"], dim, score, chart, f2,
        f"{labs[0]} arrive en tête du {spec['label']} par {dim}",
        f"{spec['label']} par {dim} : {best_txt}.", "", bound))
    return out


def _cand_time(ctx: _Ctx, spec: dict, bound=None) -> list:
    ts = _time_series(ctx, spec)
    if ts is None:
        return []
    labels, vals = _complete_values(ts, spec)
    trend, pct = _trend_info(vals)
    n = len(ts["values"])
    facts = []
    t = (f"Évolution {spec['label']} ({'total' if spec['metric'] == 'sum' else 'MOYENNE par ligne'} par période, "
         f"{ts['gran']}, {n} points, {ts['labels'][0]} → {ts['labels'][-1]})")
    if pct is not None:
        t += f" : {ctx.fv(spec, vals[0])} → {ctx.fv(spec, vals[-1])} ({_signed_pct(pct)}, périodes complètes)"
    pi, ti = int(np.argmax(vals)), int(np.argmin(vals))
    t += f" ; pic {labels[pi]} = {ctx.fv(spec, vals[pi])} ; creux {labels[ti]} = {ctx.fv(spec, vals[ti])}"
    t += f" ; tendance : {trend}"
    if len(vals) >= 2 and vals[-2]:
        t += f" ; dernière période vs précédente : {_signed_pct((vals[-1] - vals[-2]) / abs(vals[-2]) * 100)}"
    facts.append(t + ".")
    if spec["metric"] == "sum" and (ts["inc_last"] or ts["inc_first"]):
        which = "dernière" if ts["inc_last"] else "première"
        facts.append(f"ATTENTION : la {which} période du graphique est INCOMPLÈTE (données partielles) : "
                     f"son total est plus bas et ne signale pas une baisse ; elle est exclue du calcul de tendance.")
    if spec["estimate"]:
        facts.append("Cette courbe porte sur le CA ESTIMÉ (quantité × prix par ligne) : toujours écrire « estimation ».")

    chart = {"type": "line",
             "data": {"labels": ts["labels"], "datasets": [{"label": ctx.ds_label(spec), "data": ts["values"]}]},
             "options": {"x_label": f"Période ({ts['gran']})", "y_label": ctx.ds_label(spec),
                         "show_legend": True, "stacked": False}}
    importance = 0.15 if spec["role"] == "montant" else 0.05 if spec["role"] == "quantite" else 0.0
    score = (1.0 if len(vals) >= 6 else 0.8) + importance
    word = {"HAUSSE": "en hausse", "BAISSE": "en baisse", "STABLE": "stable"}.get(trend, "irrégulier")
    return [_candidate("time", "line", ("time", spec["name"]), spec["name"], None, score, chart, facts,
                       f"{spec['label']} {word} sur la période",
                       f"Évolution {ts['gran']} du {spec['label']}.", "", bound)]


def _cand_relation(ctx: _Ctx, c1: str, c2: str, bound=None, force_facts=False):
    s1, s2 = ctx.specs.get(c1), ctx.specs.get(c2)
    if not s1 or not s2 or s1["estimate"] or s2["estimate"]:
        return None, []
    d = pd.DataFrame({"x": s1["series"], "y": s2["series"]}).dropna()
    n = len(d)
    if n < 3 or d["x"].std() == 0 or d["y"].std() == 0:
        return None, []
    r = float(d["x"].corr(d["y"]))
    if r != r:
        return None, []
    txt = f"Relation {c1} ↔ {c2} : r = {_c(r, 2)} sur {n} lignes"
    if n < 10:
        txt += " → FIABILITÉ TRÈS FAIBLE (moins de 10 points), aucune conclusion"
    elif n < 30:
        txt += " → fiabilité limitée (moins de 30 points)"
    if abs(r) < 0.3:
        txt += " ; pas de lien linéaire exploitable"
    facts = [txt + ". Une corrélation ne prouve pas une causalité."]
    if abs(r) >= 0.4 and n >= 10:
        slope = float(np.polyfit(d["x"], d["y"], 1)[0])
        facts.append(f"Pente indicative : +1 {c1} ↔ {f'{slope:+.2f}'.replace('.', ',')} {c2} en moyenne.")
    if abs(r) < 0.4 or n < 10:
        return None, facts
    pts = d.assign(i=range(n)).iloc[[int(i * n / min(n, 60)) for i in range(min(n, 60))]]
    chart = {"type": "scatter",
             "data": {"datasets": [{"label": f"{c2} selon {c1}",
                                    "data": [{"x": _f(a), "y": _f(b)} for a, b in zip(pts["x"], pts["y"])]}]},
             "options": {"x_label": c1, "y_label": c2, "show_legend": True, "stacked": False}}
    direction = "augmente avec" if r > 0 else "baisse quand monte"
    cand = _candidate("relation", "scatter", ("rel", c1, c2), c2, c1, 0.55 + 0.4 * abs(r), chart, facts,
                      f"{c2} {direction} {c1} (r = {_c(r, 2)})",
                      f"Relation entre {c1} et {c2} sur {n} lignes (r = {_c(r, 2)}).", "", bound)
    return cand, facts


def _cand_hist(ctx: _Ctx, spec: dict, bound=None, base: float = 0.5):
    s = spec["series"].dropna()
    if len(s) < 8 or s.nunique() < 4:
        return None, []
    counts, edges = np.histogram(s, bins=8)
    labels = [f"{_fmt(edges[i])}–{_fmt(edges[i + 1])}" for i in range(len(counts))]
    mi = int(np.argmax(counts))
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    facts = [f"Répartition {spec['label']} ({len(s)} lignes) : tranche la plus fréquente {labels[mi]} "
             f"({int(counts[mi])} lignes, {_pct(counts[mi], len(s))}) ; médiane {ctx.fv(spec, med)} ; "
             f"50 % des lignes entre {ctx.fv(spec, q1)} et {ctx.fv(spec, q3)} ; min {ctx.fv(spec, s.min())}, max {ctx.fv(spec, s.max())}."]
    chart = {"type": "bar",
             "data": {"labels": labels, "datasets": [{"label": "Nombre de lignes", "data": [int(x) for x in counts]}]},
             "options": {"x_label": spec["label"], "y_label": "Nombre de lignes", "show_legend": True, "stacked": False}}
    score = base + (0.15 if spec["role"] in ("note", "taux", "duree") else 0.0)
    return _candidate("distribution", "bar", ("hist", spec["name"]), spec["name"], None, score, chart, facts,
                      f"{_pct(counts[mi], len(s))} des lignes ont un {spec['label']} entre {labels[mi]}",
                      f"Répartition du {spec['label']}.", "", bound), facts


def _cand_count(ctx: _Ctx, dim: str, bound=None, base: float = 0.3):
    vc = ctx.df[dim].dropna().astype(str).value_counts()
    k, total = len(vc), int(vc.sum())
    if k < 2:
        return None, []
    top = ", ".join(f"{vc.index[i]} {_pct(vc.iloc[i], total)}" for i in range(min(4, k)))
    facts = [f"Répartition des lignes par {dim} ({total} lignes, {k} modalités) : {top} ; "
             f"plus petite : {vc.index[-1]} {_pct(vc.iloc[-1], total)}."]
    if vc.iloc[0] / total >= 0.5:
        facts.append(f"CONCENTRATION : {vc.index[0]} pèse à lui seul {_pct(vc.iloc[0], total)}.")
    if k <= 6:
        l, v = list(vc.index), [int(x) for x in vc.values]
        ctype = "pie" if k <= 3 else "doughnut"
        chart = {"type": ctype, "data": {"labels": l, "datasets": [{"data": v}]},
                 "options": {"show_legend": True, "stacked": False}}
    else:
        ctype = "bar"
        top10 = vc.iloc[:10]
        chart = {"type": "bar",
                 "data": {"labels": list(top10.index),
                          "datasets": [{"label": "Nombre de lignes", "data": [int(x) for x in top10.values]}]},
                 "options": {"x_label": dim, "y_label": "Nombre de lignes", "show_legend": True, "stacked": False}}
    return _candidate("count", ctype, ("count", dim), None, dim, base, chart, facts,
                      f"{vc.index[0]} représente {_pct(vc.iloc[0], total)} des lignes ({dim})",
                      f"Répartition des lignes par {dim}.", "", bound), facts


# ============================================================================
# ANALYSES CHOISIES PAR L'UTILISATEUR → faits + graphique associé
# ============================================================================

def _measure_facts(ctx: _Ctx, spec: dict) -> str:
    s = spec["series"].dropna()
    if s.empty:
        return ""
    t = f"{spec['label']} : "
    if spec["metric"] == "sum":
        t += f"total {ctx.fv(spec, s.sum())}, moyenne par ligne {ctx.fv(spec, s.mean())}, "
    else:
        t += f"moyenne {ctx.fv(spec, s.mean())}, "
    t += f"médiane {ctx.fv(spec, s.median())}, min {ctx.fv(spec, s.min())}, max {ctx.fv(spec, s.max())} ({len(s)} lignes)"
    notes = []
    if s.mean() and abs(s.std()) > abs(s.mean()):
        notes.append("dispersion très forte : la moyenne est peu représentative, préférer la médiane")
    if s.mean() > 0 and s.max() > 5 * s.mean():
        notes.append(f"le maximum vaut {_c(s.max() / s.mean())} × la moyenne : valeur(s) extrême(s) à vérifier")
    return t + (" ; " + " ; ".join(notes) if notes else "") + "."


def _anomaly_facts(ctx: _Ctx, spec: dict) -> list:
    s = spec["series"]
    ok = s.dropna()
    if len(ok) < 8:
        return [f"Anomalies {spec['label']} : trop peu de lignes ({len(ok)}) pour une détection fiable."]
    thr = ok.mean() + 2 * ok.std()
    out = ok[ok > thr]
    t = (f"Anomalies {spec['label']} : {len(out)} valeur(s) au-dessus du seuil {ctx.fv(spec, thr)} "
         f"(moyenne + 2 écarts-types ; {_pct(len(out), len(ok))} des lignes ; moyenne {ctx.fv(spec, ok.mean())})")
    if len(out) == 0:
        return [t + " — aucune valeur extrême détectée par cette méthode."]
    label_col = next(iter(ctx.dims), None)
    top = out.sort_values(ascending=False).head(3)
    parts = []
    for idx, v in top.items():
        who = f"{ctx.df.at[idx, label_col]} " if label_col is not None and pd.notna(ctx.df.at[idx, label_col]) else ""
        parts.append(f"{who}{ctx.fv(spec, v)}")
    return [t + " ; plus fortes : " + " ; ".join(parts) + "."]


def _analyze_insight(ctx: _Ctx, ins: dict):
    """Retourne (faits, candidats graphique) pour une analyse choisie."""
    iid = ins.get("id")
    cols = [c for c in (ins.get("required_columns") or []) if c in ctx.df.columns]
    itype = ins.get("type", "comparison")
    date_requested = any(c in (ctx.meta.get("date_columns") or []) for c in cols)
    meas = [c for c in cols if c in ctx.specs]
    dims = [c for c in cols if ctx.dim_ok(c)]
    facts, cands = [], []

    if not cols:
        return ["Données insuffisantes : les colonnes de cette analyse n'existent pas dans le fichier."], []

    if (date_requested or itype == "trend") and ctx.dates is not None and meas:
        for m in meas[:2]:
            cands += _cand_time(ctx, ctx.specs[m], bound=iid)
        if not cands:
            facts.append(f"Évolution {meas[0]} : moins de 4 périodes distinctes, tendance NON calculable.")
        for c in cands:
            facts += c["facts"]
    elif dims and meas:
        for m in meas[:2]:
            cs = _cand_group(ctx, dims[0], ctx.specs[m], bound=iid)
            cands += cs
            if cs:
                facts += cs[0]["facts"]
        if itype == "anomaly":
            facts += _anomaly_facts(ctx, ctx.specs[meas[0]])
    elif len(meas) >= 2:
        cand, f = _cand_relation(ctx, meas[0], meas[1], bound=iid)
        facts += f
        if cand:
            cands.append(cand)
    elif dims:
        cand, f = _cand_count(ctx, dims[0], bound=iid, base=0.6)
        facts += f
        if cand:
            cands.append(cand)
    elif meas:
        sp = ctx.specs[meas[0]]
        facts.append(_measure_facts(ctx, sp))
        if itype == "anomaly":
            facts += _anomaly_facts(ctx, sp)
        cand, f = _cand_hist(ctx, sp, bound=iid, base=0.35 if itype == "anomaly" else 0.45)
        if cand:
            cands.append(cand)
            facts += f
    if not facts:
        facts = ["Données insuffisantes : cette analyse ne peut pas être calculée avec les colonnes fournies."]
    for c in cands:
        c["score"] += BOUND_BONUS
    return [x for x in facts if x], cands


# ============================================================================
# SÉLECTION DIVERSIFIÉE
# ============================================================================

def _select_charts(cands: list) -> list:
    chosen, used_groups = [], set()
    type_count, measure_count = {}, {}
    pool = list(cands)

    def run(extra_cap: int):
        while pool and len(chosen) < MAX_CHARTS:
            best, best_s = None, 0.0
            for c in pool:
                if c["group"] in used_groups:
                    continue
                fam = _cap_family(c["type"])
                n_same = type_count.get(fam, 0)
                if n_same >= TYPE_CAP[fam] + extra_cap:
                    continue
                s = c["score"] * (REPEAT_PENALTY ** n_same)
                if c["measure"]:
                    s *= SAME_MEASURE_PENALTY ** measure_count.get(c["measure"], 0)
                if s > best_s:
                    best, best_s = c, s
            if best is None or (best_s < MIN_SCORE and len(chosen) >= 2):
                return
            chosen.append(best)
            pool.remove(best)
            used_groups.add(best["group"])
            fam = _cap_family(best["type"])
            type_count[fam] = type_count.get(fam, 0) + 1
            if best["measure"]:
                measure_count[best["measure"]] = measure_count.get(best["measure"], 0) + 1

    run(0)
    if len(chosen) < 3:     # peu de candidats : on relâche le plafond par type plutôt que d'avoir un rapport vide
        run(1)
    return chosen


# ============================================================================
# KPIs (valeurs calculées en Python, figées)
# ============================================================================

_ICONS = {"money": "euro", "qty": "package", "pct": "percent", "score": "star",
          "duration": "clock", "number": "chart"}


def _kpi(kind, label, value, raw, icon, facts, trend=None, trend_value=None, description=""):
    return {"kind": kind, "label": label, "value": value, "raw_value": raw, "unit": "",
            "trend": trend, "trend_value": trend_value, "description": description,
            "icon": icon, "_facts": facts}


def _kpi_trend(ctx: _Ctx, spec: dict):
    ts = _time_series(ctx, spec)
    if ts is None:
        return None, None
    labels, vals = _complete_values(ts, spec)
    label, pct = _trend_info(vals)
    if pct is None or label in ("PEU DE POINTS", "IRRÉGULIÈRE"):
        return None, None
    direction = {"HAUSSE": "up", "BAISSE": "down", "STABLE": "stable"}[label]
    return direction, f"{_signed_pct(pct)} ({labels[0]} → {labels[-1]})"


def _kpi_candidates(ctx: _Ctx) -> list:
    specs = list(ctx.specs.values())
    kpis = []
    if not specs:
        return [_kpi("count", "Nombre de lignes", _fmt(ctx.n), ctx.n, "users",
                     f"{ctx.n} lignes dans le fichier.")]

    sums = [s for s in specs if s["metric"] == "sum"]
    means = [s for s in specs if s["metric"] == "mean"]
    main = sums[0] if sums else None

    # 1) le total principal (CA, volume...) avec son évolution
    if main:
        s = main["series"].dropna()
        trend, tv = _kpi_trend(ctx, main)
        facts = _measure_facts(ctx, main)
        if main["estimate"]:
            facts += f" ESTIMATION : somme ligne par ligne de {main['from'][0]} × {main['from'][1]} (le fichier n'a pas de colonne montant)."
        kpis.append(_kpi(f"total:{main['name']}", f"Total {main['label']}", ctx.fv(main, s.sum()), _f(s.sum()),
                         _ICONS[main["unit_kind"]], facts, trend, tv))

    # 2) un second total distinct, sinon le montant moyen par ligne
    if len(sums) >= 2:
        sp = sums[1]
        s = sp["series"].dropna()
        trend, tv = _kpi_trend(ctx, sp)
        kpis.append(_kpi(f"total:{sp['name']}", f"Total {sp['label']}", ctx.fv(sp, s.sum()), _f(s.sum()),
                         _ICONS[sp["unit_kind"]], _measure_facts(ctx, sp), trend, tv))
    elif main and ctx.n >= 2:
        s = main["series"].dropna()
        kpis.append(_kpi(f"avg:{main['name']}", f"{main['label']} moyen par ligne", ctx.fv(main, s.mean()),
                         _f(s.mean()), _ICONS[main["unit_kind"]],
                         f"{main['label']} par ligne : moyenne {ctx.fv(main, s.mean())}, médiane {ctx.fv(main, s.median())}, "
                         f"max {ctx.fv(main, s.max())}."))

    # 3) concentration : part du n°1 (mesure additive)
    if main:
        for dim in ctx.dims:
            grp = _group(ctx, dim, main)
            if grp is None or len(grp) < 3:
                continue
            vals = grp["sum"]
            if (vals < 0).any() or vals.sum() <= 0:
                continue
            share = float(vals.iloc[0] / vals.sum()) * 100
            facts = (f"{main['label']} par {dim} : n°1 {grp.index[0]} = {ctx.fv(main, vals.iloc[0])} ({_c(share)} %) ; "
                     f"n°2 {grp.index[1]} = {ctx.fv(main, vals.iloc[1])} ({_pct(vals.iloc[1], vals.sum())}) ; "
                     f"dernier {grp.index[-1]} = {ctx.fv(main, vals.iloc[-1])} ({_pct(vals.iloc[-1], vals.sum())}) ; "
                     f"{len(grp)} modalités.")
            kpis.append(_kpi(f"share:{dim}", f"Part du n°1 ({dim})", f"{_c(share)} %", _f(share), "target", facts))
            break

    # 4) un indicateur de niveau : note / taux / durée (+ écart entre groupes), sinon valeur par unité vendue
    levels = [s for s in means if s["role"] in ("note", "taux", "duree")]
    level = levels[0] if levels else None
    qty = next((s for s in sums if s["role"] == "quantite"), None)
    if level:
        for sp in levels[:2]:
            s = sp["series"].dropna()
            trend, tv = _kpi_trend(ctx, sp)
            kpis.append(_kpi(f"mean:{sp['name']}", _mean_label(sp['label']), ctx.fv(sp, s.mean()), _f(s.mean()),
                             _ICONS[sp["unit_kind"]], _measure_facts(ctx, sp), trend, tv))
        sp = level
        s = sp["series"].dropna()
        for dim in ctx.dims:
            grp = _group(ctx, dim, sp)
            if grp is None or len(grp) < 3:
                continue
            m = grp["mean"]
            gap = float(m.iloc[0] - m.iloc[-1])
            if gap <= 0:
                continue
            facts = (f"{sp['label']} par {dim} (moyenne) : meilleur {grp.index[0]} = {ctx.fv(sp, m.iloc[0])} ; "
                     f"moins bon {grp.index[-1]} = {ctx.fv(sp, m.iloc[-1])} ; écart = {ctx.fv(sp, gap)} ; "
                     f"moyenne générale {ctx.fv(sp, s.mean())}.")
            kpis.append(_kpi(f"gap:{sp['name']}:{dim}", f"Écart meilleur / moins bon ({dim})",
                             ctx.fv(sp, gap), _f(gap), "target", facts))
            break
    elif main and main["unit_kind"] == "money" and qty is not None:
        tq = qty["series"].dropna().sum()
        tm = main["series"].dropna().sum()
        if tq > 0:
            per_unit = tm / tq
            facts = (f"{main['label']} total {ctx.fv(main, tm)} ÷ {qty['label']} total {_fmt(tq)} = {ctx.fv(main, per_unit)} par unité "
                     f"(prix moyen RÉEL pondéré par les quantités ; une moyenne simple des prix mélange des produits de prix très différents)."
                     + (" ESTIMATION." if main["estimate"] else ""))
            kpis.append(_kpi("unit_value", "Valeur moyenne par unité vendue", ctx.fv(main, per_unit), _f(per_unit),
                             "euro", facts))
    else:
        sp = next((s for s in means), None)
        if sp is not None:
            s = sp["series"].dropna()
            trend, tv = _kpi_trend(ctx, sp)
            kpis.append(_kpi(f"mean:{sp['name']}", _mean_label(sp['label']), ctx.fv(sp, s.mean()), _f(s.mean()),
                             _ICONS[sp["unit_kind"]], _measure_facts(ctx, sp), trend, tv))

    # 5) volume d'activité
    kpis.append(_kpi("count", "Nombre de lignes", _fmt(ctx.n), ctx.n, "users", f"{ctx.n} lignes analysées."))

    # 6) candidats supplémentaires, proposés à l'IA (placés après les KPIs recommandés par les règles)
    real_sums = [sp for sp in sums if not sp["estimate"]]
    den = next((sp for sp in real_sums if sp["role"] == "montant"
                and not (set(_tokens(sp["name"])) & _RATIO_NUM_TOKENS)), None)
    nums = [sp for sp in real_sums if set(_tokens(sp["name"])) & _RATIO_NUM_TOKENS]
    if den is not None:
        tden = den["series"].dropna().sum()
        for sp in nums[:2]:
            tnum = sp["series"].dropna().sum()
            if tden > 0:
                ratio = tnum / tden * 100
                kpis.append(_kpi(f"ratio:{sp['name']}", f"{sp['label']} en % de {den['label']}",
                                 f"{_c(ratio)} %", _f(ratio), "percent",
                                 f"{sp['label']} total {ctx.fv(sp, tnum)} pour {den['label']} total {ctx.fv(den, tden)} "
                                 f"= {_c(ratio)} % (taux calculé sur les totaux)."))

    if main:
        ts = _time_series(ctx, main)
        if ts is not None:
            labels, vals = _complete_values(ts, main)
            if len(vals) >= 3 and vals[-2]:
                g = (vals[-1] - vals[-2]) / abs(vals[-2]) * 100
                direction = "stable" if abs(g) < 2 else ("up" if g > 0 else "down")
                kpis.append(_kpi(f"growth:{main['name']}", f"{main['label']} : dernière période vs précédente",
                                 _signed_pct(g), _f(g), "trending-up" if g >= 0 else "trending-down",
                                 f"{main['label']} ({ts['gran']}) : {labels[-2]} = {ctx.fv(main, vals[-2])} → "
                                 f"{labels[-1]} = {ctx.fv(main, vals[-1])} ({_signed_pct(g)}) ; "
                                 f"{len(vals)} périodes complètes disponibles.", direction))
        for dim in list(ctx.dims)[:3]:
            grp = _group(ctx, dim, main)
            if grp is None or len(grp) < 5:
                continue
            vals = grp["sum"]
            if (vals < 0).any() or vals.sum() <= 0:
                continue
            top3 = float(vals.iloc[:3].sum() / vals.sum()) * 100
            kpis.append(_kpi(f"top3:{dim}", f"Part des 3 premiers ({dim})", f"{_c(top3)} %", _f(top3), "target",
                             f"{main['label']} par {dim} : les 3 premiers ({', '.join(grp.index[:3])}) pèsent "
                             f"{_c(top3)} % du total sur {len(grp)} modalités."))
            break

    for dim in list(ctx.dims)[:2]:
        k = int(ctx.df[dim].dropna().nunique())
        if k >= 2:
            kpis.append(_kpi(f"distinct:{dim}", f"Nombre de {dim} distincts", _fmt(k), k, "users",
                             f"{k} {dim} distincts sur {ctx.n} lignes (en moyenne {_c(ctx.n / k)} lignes par {dim})."))

    # dédoublonnage par clé (pas de limite : l'IA choisit dans le catalogue)
    seen, out = set(), []
    for k in kpis:
        if k["kind"] in seen:
            continue
        seen.add(k["kind"])
        out.append(k)
    return out


# ============================================================================
# POINT D'ENTRÉE
# ============================================================================

def build_plan(df: pd.DataFrame, metadata: dict, selected_insights: list) -> dict:
    """
    Retourne :
    {
      "charts": CATALOGUE de graphiques valides (≤ 14) ; « recommended » = choix des règles statistiques,
                {id, type, data, options, facts, family, group, cap_family, default_title, ..., recommended},
      "kpis":   CATALOGUE de KPIs aux valeurs figées ; « recommended » = choix des règles,
                {id, label, value, raw_value, unit, trend, trend_value, description, icon, kind, _facts, recommended},
      "insight_facts": { insight_id: [faits] },
      "notes": [...]
    }
    """
    ctx = _Ctx(df, metadata)
    cands, insight_facts = [], {}

    # 1) analyses choisies par l'utilisateur (prioritaires)
    for ins in selected_insights or []:
        facts, cs = _analyze_insight(ctx, ins)
        insight_facts[ins.get("id")] = facts
        cands += cs

    # 2) candidats généraux (diversité)
    measures = list(ctx.specs.values())
    dims = list(ctx.dims)[:4]
    for spec in measures[:4]:
        if spec["role"] != "prix_unitaire":      # une moyenne de prix dans le temps dépend du mix produits : trompeur
            cands += _cand_time(ctx, spec)
        for dim in dims:
            cands += _cand_group(ctx, dim, spec)
    names = [s["name"] for s in measures if not s["estimate"]]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            cand, _ = _cand_relation(ctx, names[i], names[j])
            if cand:
                cands.append(cand)
    for spec in measures:
        if not spec["estimate"]:
            cand, _ = _cand_hist(ctx, spec, base=0.5 if spec["role"] in ("note", "taux", "duree") else 0.3)
            if cand:
                cands.append(cand)
    for dim in dims[:2]:
        cand, _ = _cand_count(ctx, dim)
        if cand:
            cands.append(cand)

    chosen = _select_charts(cands)              # recommandation des règles (types variés)
    chosen_ids = {id(c) for c in chosen}
    pool, seen = list(chosen), {(c["group"], c["type"]) for c in chosen}
    for c in sorted((c for c in cands if id(c) not in chosen_ids), key=lambda c: -c["score"]):
        key = (c["group"], c["type"])
        if key in seen:
            continue
        seen.add(key)
        pool.append(c)
        if len(pool) >= MAX_POOL_CHARTS:
            break

    charts = []
    for i, c in enumerate(pool):
        ch = c["chart"]
        data_label = " × ".join(str(x) for x in (c["dim"], c["measure"]) if x) or str(c["group"][-1])
        if c["family"] == "time":
            data_label = f"{c['measure']} dans le temps"
        charts.append({
            "id": f"chart_{i + 1}", "type": ch["type"], "data": ch["data"], "options": ch["options"],
            "facts": c["facts"], "family": c["family"], "data_label": data_label,
            "group": "|".join(str(x) for x in c["group"]), "cap_family": _cap_family(ch["type"]),
            "default_title": c["title"], "default_description": c["description"],
            "insight_id": c["bound"], "recommended": i < len(chosen),
        })

    kpis = _kpi_candidates(ctx)
    for i, k in enumerate(kpis):
        k["id"] = f"kpi_{i + 1}"
        k["recommended"] = i < MAX_KPIS

    notes = []
    est = next((s for s in ctx.specs.values() if s["estimate"]), None)
    if est:
        notes.append(f"CA ESTIMÉ = somme ligne par ligne de {est['from'][0]} × {est['from'][1]} ; le fichier n'a pas de "
                     f"colonne montant : toujours écrire « estimation » et recommander d'ajouter une colonne Montant/CA.")
    notes.append(f"Devise des montants : {ctx.currency}.")
    return {"charts": charts, "kpis": kpis, "insight_facts": insight_facts, "notes": notes,
            "type_cap": dict(TYPE_CAP), "max_charts": MAX_CHARTS, "max_kpis": MAX_KPIS}