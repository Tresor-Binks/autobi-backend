"""
OPENAI SERVICE

1. get_analysis_instructions(sample)  — pendant l'upload → suggestions d'insights métier
2. generate_final_report(...)         — après /confirm → rapport JSON complet

Principe : Python calcule les chiffres, choisit les types de graphiques et fige les KPIs
(chart_planner) ; l'IA n'écrit que les textes métier (libellés, lectures, décisions)
à partir de ces faits. Un audit vérifie qu'elle n'invente aucun chiffre.
"""

import json
import os
import re
import unicodedata

import numpy as np
from openai import OpenAI

MODEL = "gpt-4o-mini"


def get_openai_client() -> OpenAI:
    api_key = None
    try:
        from app.core.config import settings
        api_key = getattr(settings, "OPENAI_API_KEY", None)
    except Exception:
        pass
    if not api_key:
        api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY manquante — ajoutez-la dans votre fichier .env")
    return OpenAI(api_key=api_key, timeout=180.0)


# ============================================================================
# OUTILS : rôles des colonnes (déduits des noms, accents ignorés)
# ============================================================================

def _norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return s.lower()


def _tokens(col) -> list:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(col))  # IdClient → Id Client
    return [t for t in re.split(r"[^a-z0-9]+", _norm(spaced)) if t]


# (rôle, mots exacts, fragments longs)
_ROLE_RULES = [
    ("identifiant", {"id", "ref", "code", "matricule", "sku", "numero", "num", "uuid"}, ["identifiant", "reference"]),
    ("taux", {"taux", "rate", "ratio", "pct", "percent"}, ["pourcentage", "percent", "satisfaction"]),
    ("note", {"note", "score", "gpa", "grade", "moyenne", "index", "indice", "evaluation", "age"}, []),
    ("montant", {"montant", "amount", "ca", "vente", "sale", "revenu", "revenue", "total", "cout", "cost",
                 "budget", "salaire", "salary", "wage", "frais", "fee", "marge", "margin", "benefice",
                 "profit", "depense", "charge", "paiement", "recette"},
     ["chiffre", "revenu", "montant", "salaire"]),
    ("prix_unitaire", {"prix", "price", "tarif", "pu"}, ["unitaire"]),
    ("quantite", {"quantite", "quantity", "qte", "qty", "volume", "stock", "nombre", "nb", "unite", "unit"}, ["quantit"]),
    ("duree", {"duree", "delai", "delay", "duration", "jours"}, []),
]

_ROLE_LABELS = {
    "identifiant": "identifiant — ne jamais additionner ni moyenner, ne pas analyser",
    "taux": "taux / pourcentage — MOYENNE",
    "note": "note / score / âge — MOYENNE",
    "montant": "montant — SOMME (total)",
    "prix_unitaire": "prix unitaire probable — MOYENNE, jamais additionné",
    "quantite": "quantité / volume — SOMME (total)",
    "duree": "durée / délai — MOYENNE",
}


def _role(col):
    toks = _tokens(col)
    n = _norm(col)
    for role, words, stems in _ROLE_RULES:
        if any(t in words or (t.endswith("s") and t[:-1] in words) for t in toks):
            return role
        if any(s in n for s in stems):
            return role
    return None


def _metric_for(col, recommended="mean") -> str:
    """'sum' ou 'mean' selon la NATURE de la colonne (prime sur la recommandation par mots-clés)."""
    r = _role(col)
    if r in ("montant", "quantite"):
        return "sum"
    if r in ("taux", "note", "prix_unitaire", "duree"):
        return "mean"
    return recommended if recommended in ("mean", "sum") else "mean"


def _column_hints(columns, numeric_cols) -> str:
    lines = []
    for c in columns:
        r = _role(c)
        if r and (r == "identifiant" or c in numeric_cols):
            lines.append(f"  {c} → {_ROLE_LABELS[r]}")
    return "\n".join(lines)


def _best_aggregation_label(col: str) -> str:
    r = _role(col)
    if r == "identifiant":
        return "IDENTIFIANT — ignorer"
    return "SOMME" if _metric_for(col) == "sum" else "MOYENNE"


# ============================================================================
# OUTILS : formatage et faits calculés par Python
# ============================================================================

def _fmt(v) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if x != x:
        return "n/a"
    if abs(x) >= 1000:
        return f"{x:,.0f}".replace(",", " ")
    if abs(x) >= 100:
        return f"{x:.1f}".rstrip("0").rstrip(".").replace(".", ",")
    return f"{x:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def _pct(part, total) -> str:
    if not total:
        return "n/a"
    return f"{part / total * 100:.1f}".replace(".", ",") + " %"


def _slope_rel(vals) -> float:
    """Variation totale approximée par la régression linéaire, relative à l'ordre de grandeur de la série."""
    n = len(vals)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2
    my = sum(vals) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den == 0:
        return 0.0
    slope = sum((x - mx) * (v - my) for x, v in zip(range(n), vals)) / den
    scale = (sum(abs(v) for v in vals) / n) or 1.0
    return slope * (n - 1) / scale


def _build_facts_digest(aggregated_data: dict, metadata: dict) -> str:
    """Faits chiffrés, calculés en Python (parts, écarts, tendances, fiabilité). L'IA les cite, ne les recalcule pas."""
    lines = []
    meta = metadata or {}
    agg = aggregated_data or {}
    gk = agg.get("global_kpis") or {}

    # — Contexte du fichier —
    n_rows = meta.get("row_count") or 0
    if n_rows:
        lines.append(f"- Volume : {n_rows} lignes." + (
            " PETIT ÉCHANTILLON (< 30 lignes) : conclusions à confirmer sur plus de données." if n_rows < 30 else ""))
    for col, st in (meta.get("statistics") or {}).items():
        if isinstance(st, dict) and st.get("type") == "date" and st.get("min_date"):
            lines.append(f"- Période couverte ({col}) : du {str(st['min_date'])[:10]} au {str(st.get('max_date'))[:10]}"
                         f" ({st.get('range_days')} jours).")

    # — Indicateurs globaux —
    for col, k in gk.items():
        try:
            r = _role(col)
            if r == "identifiant":
                continue
            total_txt = f"total {_fmt(k['sum'])}, " if _metric_for(col) == "sum" else ""  # un total de prix/taux/notes n'a pas de sens
            part = (f"- {col} [{_best_aggregation_label(col)}] : {total_txt}moyenne {_fmt(k['mean'])}, "
                    f"médiane {_fmt(k['median'])}, min {_fmt(k['min'])}, max {_fmt(k['max'])} ({k['count']} lignes)")
            notes = []
            if k.get("mean") and k.get("std") is not None and abs(k["std"]) > abs(k["mean"]):
                notes.append("dispersion très forte (écart-type > moyenne) : la moyenne est peu représentative, "
                             "préférer la médiane")
            if k.get("mean") and k["mean"] > 0 and k.get("max") and k["max"] > 5 * k["mean"]:
                notes.append(f"le maximum vaut {k['max'] / k['mean']:.1f} × la moyenne : valeur(s) extrême(s) à vérifier")
            lines.append(part + (" ; " + " ; ".join(notes) if notes else "") + ".")
        except Exception:
            pass

    # — Comparaisons par catégorie —
    gb_lines = []
    for key, g in (agg.get("groupby") or {}).items():
        try:
            xcol, ycol = g.get("x_col"), g.get("y_col")
            labels = g.get("labels") or []
            role = _role(ycol)
            if role == "identifiant" or len(labels) < 2:
                continue
            sums, means = g.get("sum_values") or [], g.get("mean_values") or []
            counts = g.get("count_values") or []
            metric = _metric_for(ycol, g.get("recommended_aggregation", "mean"))
            vals = sums if metric == "sum" else means
            if len(vals) != len(labels):
                continue
            order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)
            i1, il = order[0], order[-1]
            name = "total" if metric == "sum" else "moyenne"
            txt = f"- {ycol} par {xcol} ({name}) : n°1 {labels[i1]} = {_fmt(vals[i1])}"
            if metric == "sum" and sum(vals):
                txt += f" ({_pct(vals[i1], sum(vals))} du total)"
            if len(order) > 2:
                i2 = order[1]
                txt += f" ; n°2 {labels[i2]} = {_fmt(vals[i2])}"
            txt += f" ; dernier {labels[il]} = {_fmt(vals[il])}"
            if vals[il] and vals[il] > 0 and vals[i1] > 0:
                txt += f" ; écart n°1/dernier ×{vals[i1] / vals[il]:.1f}"
            if counts and len(counts) == len(labels):
                ci = max(range(len(counts)), key=lambda i: counts[i])
                txt += f" ; le plus d'opérations : {labels[ci]} ({counts[ci]})"
            if len(labels) >= 15:
                txt += f" (parmi les {len(labels)} premières modalités)"
            gb_lines.append(txt + ".")
        except Exception:
            pass
    lines.extend(gb_lines[:14])

    # — Répartitions —
    for col, d in (agg.get("distributions") or {}).items():
        try:
            labels, counts, pcts = d.get("labels") or [], d.get("counts") or [], d.get("percentages") or []
            if len(labels) < 2 or _role(col) == "identifiant":
                continue
            top = ", ".join(f"{labels[i]} {str(pcts[i]).replace('.', ',')} %" for i in range(min(4, len(labels))))
            txt = f"- Répartition {col} ({d.get('total')} lignes, {len(labels)} modalités) : {top} ; " \
                  f"plus petite : {labels[-1]} {str(pcts[-1]).replace('.', ',')} %"
            if pcts[0] >= 50:
                txt += f" ; CONCENTRATION : {labels[0]} pèse à lui seul {str(pcts[0]).replace('.', ',')} %"
            lines.append(txt + ".")
        except Exception:
            pass

    # — Relations entre colonnes —
    for key, c in (agg.get("correlations") or {}).items():
        try:
            r = c.get("correlation")
            if r is None or r != r:
                continue
            c1, c2 = c.get("col1"), c.get("col2")
            if "identifiant" in (_role(c1), _role(c2)):
                continue
            n = len(c.get("scatter_points") or [])
            txt = f"- Relation {c1} ↔ {c2} : r = {str(r).replace('.', ',')} sur {n} lignes"
            if n < 10:
                txt += " → FIABILITÉ TRÈS FAIBLE (moins de 10 points), ne pas en tirer de conclusion"
            elif n < 30:
                txt += " → fiabilité limitée (moins de 30 points)"
            if abs(r) < 0.3:
                txt += " ; pas de lien linéaire exploitable"
            lines.append(txt + ". Une corrélation ne prouve pas une causalité.")
        except Exception:
            pass

    # — Anomalies —
    for iid, d in (agg.get("insights_data") or {}).items():
        try:
            if "anomaly_count" in d:
                cols = ", ".join(d.get("columns") or [])
                txt = (f"- Anomalies {cols} : {d['anomaly_count']} valeur(s) au-dessus du seuil {_fmt(d['threshold_high'])} "
                       f"({str(d['anomaly_pct']).replace('.', ',')} % des lignes ; moyenne {_fmt(d['mean'])})")
                if d["anomaly_count"] == 0:
                    txt += " — aucune valeur extrême détectée par cette méthode (peu sensible sur petit échantillon)"
                lines.append(txt + ".")
        except Exception:
            pass

    return "\n".join(lines) or "(aucun fait calculable)"


def _even_sample(points: list, n: int) -> list:
    if len(points) <= n:
        return points
    step = len(points) / n
    return [points[int(i * step)] for i in range(n)]


def _chat_json(client, system: str, user: str, temperature: float, max_tokens: int) -> dict:
    """Appel JSON robuste : mode json_object + une relance si la réponse est invalide ou tronquée."""
    last_err = None
    for attempt in range(2):
        content = user if attempt == 0 else (
            user + "\n\nLa réponse précédente était invalide ou tronquée : sois plus concis "
                   "(textes courts) et renvoie un JSON complet et valide.")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        kwargs = dict(model=MODEL, messages=messages, temperature=temperature, max_tokens=max_tokens)
        try:
            resp = client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
        except Exception as e:
            if e.__class__.__name__ == "BadRequestError" and "response_format" in str(e):
                resp = client.chat.completions.create(**kwargs)
            else:
                raise
        try:
            return _parse_json(resp.choices[0].message.content.strip())
        except ValueError as e:
            last_err = e
    raise ValueError(f"Réponse IA invalide après 2 essais : {last_err}")


# ============================================================================
# APPEL 1 — SUGGESTIONS D'INSIGHTS (pendant l'upload)
# ============================================================================

SUGGEST_SYSTEM_PROMPT = """Tu es un analyste BI senior. Tu prépares une analyse pour le dirigeant d'une PME qui n'a pas de data analyst.
Tu reçois la structure d'un fichier (colonnes, types, statistiques, 10 lignes). Tu proposes les analyses qui l'aideront à DÉCIDER.

ÉTAPE 1 — Déduis le contexte métier (ventes, stock, RH, scolarité, finance, logistique, santé...) à partir des noms de colonnes et des valeurs, puis adopte le vocabulaire de ce métier.

ÉTAPE 2 — Propose 4 à 6 insights. Chacun répond à UNE question de gestion concrète que le dirigeant se pose
(ex. : « Quels produits portent mon chiffre d'affaires ? », « Quelle ville sous-performe ? », « Quelle filière décroche ? »),
jamais à une description générique.
- Varie les angles et les types : classement/comparaison (dimension + mesure), total, concentration/répartition, relation entre deux mesures numériques (type "comparison" avec 2 colonnes numériques), valeurs atypiques ; "trend" UNIQUEMENT s'il existe une colonne date ; "anomaly" UNIQUEMENT s'il existe une colonne numérique pertinente. Au moins 3 types différents quand les colonnes le permettent.
- Utilise UNIQUEMENT des colonnes qui existent, avec leur nom EXACT. required_columns : 1 à 3 colonnes (une dimension + une mesure, ou une date + une mesure).
- N'utilise JAMAIS un identifiant (id, référence, code, matricule) comme mesure.
- Ne propose pas ce que les données ne permettent pas (marge sans coût, évolution sans date...).
- feasibility : "high" = colonnes présentes et exploitables ; "medium" = possible mais limité (peu de lignes ou de modalités, valeurs manquantes) ; "low" = partiel.
- title : 8 mots max, formulé comme un constat à vérifier (pas une généralité).
- description (1-2 phrases) : la question métier + ce qui sera calculé + la décision que cela éclaire.
- Pas de doublon : deux insights n'ont pas le même couple de colonnes pour la même question.

SUMMARY (3 à 5 phrases) :
1) ce que contient le fichier, avec des chiffres (nombre de lignes, entités principales) ;
2) 1 à 2 faits marquants visibles dans les statistiques fournies (valeur, écart) ;
3) les limites des données qui pèsent sur l'analyse (peu de lignes, absence de colonne date/coût/montant...) et la colonne à ajouter pour l'améliorer.
N'annonce AUCUNE tendance ni cause que les données fournies ne montrent pas. Aucun conseil générique.

RÈGLES DE FORME :
- Réponds UNIQUEMENT avec un JSON valide — zéro texte, zéro markdown, zéro backtick.

STRUCTURE :
{
  "insights": [
    {
      "id": "insight_1",
      "title": "Titre court (max 8 mots)",
      "description": "Question métier + ce qui sera calculé + décision éclairée (1-2 phrases).",
      "type": "trend|comparison|total|anomaly|distribution",
      "feasibility": "high|medium|low",
      "required_columns": ["col1", "col2"]
    }
  ],
  "summary": "Paragraphe de 3-5 phrases."
}"""


def _clean_suggested_insights(insights: list, sample: dict) -> list:
    """Cohérence avec le fichier : colonnes existantes, ids uniques, types compatibles, maximum 6."""
    columns = sample.get("columns", []) or []
    by_norm = {_norm(c): c for c in columns}
    numeric = set(sample.get("numeric_columns", []) or [])
    dates = set(sample.get("date_columns", []) or [])
    cleaned, seen_ids = [], set()

    for ins in insights:
        if not isinstance(ins, dict):
            continue
        req = []
        for c in ins.get("required_columns", []) or []:
            real = c if c in columns else by_norm.get(_norm(c))
            if real and real not in req:
                req.append(real)
        if not req:
            continue  # insight sur des colonnes inexistantes → inexploitable
        ins["required_columns"] = req
        if ins.get("type") == "trend" and not any(c in dates for c in req):
            ins["type"] = "comparison"
        if ins.get("type") == "anomaly" and not any(c in numeric for c in req):
            ins["type"] = "comparison"
        iid = ins.get("id")
        if not iid or iid in seen_ids:
            iid = f"insight_{len(cleaned) + 1}"
        ins["id"] = iid
        seen_ids.add(iid)
        cleaned.append(ins)
    return cleaned[:6]


def get_analysis_instructions(sample: dict) -> dict:
    client = get_openai_client()
    stats_lines = []
    for col, stat in sample.get("stats_summary", {}).items():
        if isinstance(stat, dict):
            if "mean" in stat:
                stats_lines.append(
                    f"  {col}: moyenne={stat.get('mean')}, médiane={stat.get('median')}, "
                    f"min={stat.get('min')}, max={stat.get('max')}")
            elif "top_values" in stat:
                top = stat.get("top_values", [])[:3]
                stats_lines.append(f"  {col}: {stat.get('unique_count')} valeurs uniques, top: {', '.join(str(v) for v in top)}")

    hints = _column_hints(sample.get("columns", []), sample.get("numeric_columns", []))
    n_rows = sample.get("row_count", 0) or 0
    small = "\n⚠ Petit fichier (moins de 30 lignes) : reste prudent sur la faisabilité et signale-le dans le summary." if n_rows < 30 else ""

    user_msg = f"""Dataset :
- Lignes : {n_rows:,}
- Colonnes : {sample.get('columns', [])}
- Numériques : {sample.get('numeric_columns', [])}
- Catégorielles : {sample.get('categorical_columns', [])}
- Dates : {sample.get('date_columns', [])}
{small}

Nature probable des colonnes numériques (déduite des noms) :
{hints or '  (aucune indication)'}

Statistiques :
{chr(10).join(stats_lines) or '  (non disponibles)'}

Échantillon (10 lignes) :
{json.dumps(sample.get('sample_rows', [])[:10], indent=2, ensure_ascii=False, default=str)}

Réponds UNIQUEMENT avec le JSON."""

    result = _chat_json(client, SUGGEST_SYSTEM_PROMPT, user_msg, temperature=0.2, max_tokens=2000)
    result.setdefault("insights", [])
    result.setdefault("summary", "")
    cleaned = _clean_suggested_insights(result["insights"], sample)
    # Filet de sécurité : si le filtrage vide tout, on garde la réponse brute plutôt que rien
    result["insights"] = cleaned if cleaned else result["insights"][:6]
    for i, ins in enumerate(result["insights"]):
        ins.setdefault("id", f"insight_{i+1}")
        ins.setdefault("title", f"Insight {i+1}")
        ins.setdefault("description", "")
        ins.setdefault("type", "comparison")
        ins.setdefault("feasibility", "high")
        ins.setdefault("required_columns", [])
    return result


# ============================================================================
# APPEL 2 — RAPPORT FINAL (après /confirm)
#
# Les KPIs (valeurs) et les graphiques (types + données) sont décidés et calculés
# par Python (chart_planner). L'IA n'écrit que les mots : libellés, lectures,
# décisions, plan d'action. Elle ne peut donc ni changer un chiffre, ni choisir
# un mauvais type de graphique.
# ============================================================================

FINAL_REPORT_SYSTEM_PROMPT = """Tu es le data analyst senior d'une PME. Le dirigeant n'a pas de data analyst : tu lui remets le rapport qu'un analyste expérimenté lui remettrait — ce qui se passe, pourquoi cela compte, ce qu'il doit faire — avec des chiffres.

Python a calculé TOUS les chiffres et prépare un CATALOGUE de KPIs et de graphiques valides (valeurs, types et données figés, cohérents avec la nature des colonnes). TOI, tu RAISONNES et tu CHOISIS : tu sélectionnes dans le catalogue ce qui sert la décision, tu l'ordonnes, puis tu écris les textes. Tu ne modifies, ne recalcules et ne redonnes aucune valeur de KPI ni donnée de graphique, et tu n'utilises que des ids du catalogue.

══════════ MÉTHODE (dans cet ordre) ══════════
1. Contexte métier (ventes, stock, RH, scolarité, finance, logistique, santé...) et PROBLÈME que ce dirigeant doit résoudre avec ce fichier → champ business_problem (1 phrase, ex. : « D'où vient mon chiffre d'affaires et où est-il fragile ? », « Quelle filière décroche et pourquoi ? »).
2. Lis les faits : qu'est-ce qui est concentré, en baisse, atypique, surprenant ou risqué ? Qu'est-ce qui déclencherait une décision ?
3. CHOISIS 3 à 5 KPIs du catalogue : ceux qui répondent au problème ou déclenchent une action, pas ceux qui ne font que décrire. Garde le total / volume principal ; privilégie ratios, concentration, évolution, écarts ; jamais deux KPIs qui disent la même chose. L'ordre = l'importance (le premier est le plus important).
4. CHOISIS 3 à 4 graphiques du catalogue : chacun répond à une question de décision DIFFÉRENTE.
   - Varie les types : courbe pour le temps, anneau/camembert pour une part, barres pour un classement, nuage de points pour une relation. N'en prends pas deux du même type si un autre type répond aussi bien à une question importante.
   - Conserve ceux marqués « répond à l'analyse [..] » (choisie par l'utilisateur) sauf redondance évidente.
   - Deux graphiques de la même ligne « données » ne peuvent pas être choisis ensemble.
   - ★ = recommandation des règles statistiques : tu peux t'en écarter si un autre élément aide mieux la décision.
   - Ne choisis pas un graphique dont les faits signalent un manque de fiabilité, sauf pour dire qu'il ne faut rien conclure.
5. Rédige les textes (voir plus bas).

══════════ PRINCIPES D'ÉCRITURE ══════════
1. Parle comme ce métier (« chiffre d'affaires », « références », « élèves »...).
2. Chaque phrase d'analyse contient un CHIFFRE tiré des faits et NOMME l'entité concernée (produit, ville, filière, période). INTERDIT : les formulations génériques (« améliorer la qualité », « optimiser les ventes », « surveiller l'évolution », « mettre en place une stratégie », « il est important de »).
3. Chaque recommandation = ACTION précise + ENTITÉ + CHIFFRE + pourquoi + objectif mesurable. Modèle : « Relancer en priorité [entité] : [chiffre] contre [comparaison chiffrée] ; objectif : [cible]. »
4. AUCUNE INVENTION. Seuls chiffres autorisés : ceux des faits et des calculs simples dessus (somme, différence, ratio, part en %), arrondis. Une cause supposée s'écrit « Hypothèse à vérifier : ... ».
5. Honnêteté statistique : si les faits signalent un petit échantillon, une corrélation peu fiable, une période incomplète, une série courte ou une forte dispersion, dis-le en une phrase et ne tire pas de conclusion forte. Une corrélation n'est pas une causalité.
6. Si une information nécessaire manque, dis PRÉCISÉMENT quelle colonne ajouter (ex. : « ajoutez une colonne Coût pour calculer la marge »).
7. Une ligne « ESTIMATION » dans les faits : écris toujours « estimation » à côté du chiffre et recommande d'ajouter la colonne Montant/CA.
8. Devise : les valeurs fournies contiennent déjà leur unité ; reprends-la telle quelle, jamais de devise sur des quantités, taux ou notes.

══════════ REPÈRES PAR MÉTIER ══════════
- Ventes / commerce : concentration du CA (dépendance à un produit, client ou ville), produits ou zones qui sous-performent, saisonnalité et tendance, prix moyen par unité, relation prix/volume, taux de marge.
- Stock / logistique : ruptures et surstocks, rotation, délais, références qui immobilisent le plus de valeur.
- RH : masse salariale par service, écarts de rémunération, ancienneté, absences.
- Scolarité / formation : filières ou classes en difficulté, écart meilleur / moins bon groupe, taux de réussite, absentéisme.
- Finance / dépenses : postes qui pèsent le plus, dérives dans le temps, dépenses atypiques.
- Santé / autre : répartition, écarts entre groupes, valeurs atypiques, évolutions.

══════════ TEXTES ══════════
KPIs choisis : 
- label : nom métier court (5 mots max), sans la valeur (ex. : « Chiffre d'affaires estimé », « Part du premier produit »). Si les faits parlent d'estimation, le mot « estimation » figure dans le label.
- description (1-2 phrases) : ce que ça mesure ET comment le lire, avec un repère chiffré des faits (médiane, maximum, n°2, moyenne générale...) et ce qu'il faut en conclure pour la décision.
Graphiques choisis :
- title : la CONCLUSION chiffrée (ex. : « Les Ordinateurs font 96 % du chiffre d'affaires »), pas « Répartition par produit ». 80 caractères max.
- description (2 phrases) : ce qu'il faut lire + l'écart chiffré. insight (1 phrase) : la DÉCISION qu'il éclaire, avec l'entité concernée.
Insights (un par analyse sélectionnée, même id) :
- title : reprends le titre fourni. description : constat chiffré (2-3 phrases) tiré des faits de CETTE analyse. value : le chiffre clé en une ligne (ex. : « 1 350 000 FCFA — 96 % du CA »).
- interpretation : « Action : ... Pourquoi : ... À vérifier : ... » (action = quoi, sur quelle entité, objectif chiffré).
- Si les faits disent « Données insuffisantes » : value = « Données insuffisantes », description = ce qui manque exactement, interpretation = la colonne à ajouter.
- Aucune analyse sélectionnée : propose 3 insights utiles à partir des faits (id insight_1..3, type comparison|total|trend|anomaly|distribution).
Résumé :
- title : le constat principal chiffré (12 mots max).
- description (4-5 phrases) : 1) constat principal chiffré ; 2) second constat ou écart important ; 3) principal risque ou opportunité ; 4) la première action à lancer, avec entité et objectif ; 5) la limite des données si elle compte.
- key_takeaways : exactement 3, au format « Constat chiffré → Action concrète ».

══════════ FORMAT ══════════
Réponds UNIQUEMENT avec un JSON valide — zéro texte autour, zéro markdown. Phrases courtes et denses, pas d'introduction. « kpis » et « charts » ne contiennent QUE les éléments choisis, dans l'ordre d'importance.

{
  "business_problem": "...",
  "kpis": [{"id": "kpi_3", "label": "...", "description": "..."}],
  "charts": [{"id": "chart_2", "title": "...", "description": "...", "insight": "..."}],
  "insights": [{"id": "insight_1", "title": "...", "description": "...", "value": "...", "interpretation": "Action : ... Pourquoi : ... À vérifier : ..."}],
  "summary": {"title": "...", "description": "...", "key_takeaways": ["... → ...", "... → ...", "... → ..."]}
}"""


_NUM_RE = re.compile(r"\d+(?:[   ]\d{3})*(?:[.,]\d+)?")


def _to_float(raw: str):
    try:
        return float(re.sub(r"[   ]", "", raw).replace(",", "."))
    except ValueError:
        return None


def _allowed_numbers(texts: list) -> dict:
    """
    Référence de l'audit : chiffres des faits + calculs simples dessus.
    - petits nombres (< 1000) : valeurs des faits, ratios, %, différences, sommes ;
    - grands nombres (≥ 1000) : valeurs des faits, sommes et différences entre grands nombres uniquement
      (sinon les combinaisons couvriraient presque tout et l'audit ne détecterait rien).
    """
    base = set()
    for t in texts:
        for m in _NUM_RE.finditer(str(t)):
            x = _to_float(m.group())
            if x is not None:
                base.add(round(x, 4))
    base = sorted(base)
    small = [x for x in base if x < 1000][:180]
    large = [x for x in base if x >= 1000][:80]

    lo = set(small)
    for a in small:
        for b in small:
            if b:
                lo.add(a / b)
                lo.add(a / b * 100)
            lo.add(abs(a - b))
            lo.add(a + b)
    hi = set(large)
    for a in large:
        for b in large:
            hi.add(abs(a - b))
            hi.add(a + b)
    return {"lo": np.array(sorted(lo) or [0.0]), "hi": np.array(sorted(hi) or [0.0])}


def _unknown_numbers(texts: list, allowed: dict) -> list:
    """Chiffres écrits par l'IA qui n'existent ni dans les faits ni comme calcul simple dessus."""
    bad = []
    for t in texts:
        for m in _NUM_RE.finditer(str(t)):
            x = _to_float(m.group())
            if x is None:
                continue
            is_int = x == int(x)
            if is_int and (x <= 12 or 1900 <= x <= 2100):   # rangs, mois, petits comptes, années
                continue
            if x >= 1000:
                arr, tol = allowed["hi"], max(1.0, 0.01 * x)
            else:
                arr, tol = allowed["lo"], max(0.06, 0.02 * abs(x), 0.5 if is_int else 0.0)
            if not np.any(np.abs(arr - x) <= tol):
                bad.append(m.group().strip())
    return list(dict.fromkeys(bad))[:10]


def _narrative_texts(nar: dict) -> list:
    out = [nar.get("business_problem", "")]
    s = nar.get("summary") or {}
    if isinstance(s, dict):
        out += [s.get("title", ""), s.get("description", "")] + list(s.get("key_takeaways") or [])
    for k in nar.get("kpis") or []:
        if isinstance(k, dict):
            out += [k.get("label", ""), k.get("description", "")]
    for c in nar.get("charts") or []:
        if isinstance(c, dict):
            out += [c.get("title", ""), c.get("description", ""), c.get("insight", "")]
    for i in nar.get("insights") or []:
        if isinstance(i, dict):
            out += [i.get("description", ""), i.get("value", ""), i.get("interpretation", "")]
    return [str(x) for x in out if x]


def _clip(text, n: int) -> str:
    text = str(text or "").strip()
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _plan_blocks(plan: dict, selected_insights: list):
    kp = []
    for k in plan.get("kpis", []):
        trend = f" | évolution : {k['trend_value']}" if k.get("trend_value") else ""
        star = " ★" if k.get("recommended") else ""
        kp.append(f"  [{k['id']}]{star} VALEUR FIGÉE : {k['value']}{trend} | libellé provisoire : {k['label']}\n"
                  f"      faits : {k.get('_facts', '')}")
    ch = []
    for c in plan.get("charts", []):
        bound = f" | répond à l'analyse [{c['insight_id']}]" if c.get("insight_id") else ""
        star = " ★" if c.get("recommended") else ""
        ch.append(f"  [{c['id']}]{star} type {c['type']} (figé) | famille : {c.get('family', '')} | "
                  f"données : {c.get('data_label', '')}{bound} | titre provisoire : {c['default_title']}\n"
                  f"      faits : {' '.join(c.get('facts', []))}")
    ins = []
    for i in selected_insights:
        facts = " ".join((plan.get("insight_facts") or {}).get(i.get("id"), []))
        ins.append(f"  [{i.get('id', '?')}] [{i.get('type', '?')}] {i.get('title', '')} "
                   f"(colonnes : {', '.join(i.get('required_columns', []) or [])})\n"
                   f"      faits : {facts or 'Données insuffisantes : aucun fait calculable pour cette analyse.'}")
    return "\n".join(kp), "\n".join(ch), "\n".join(ins)


def _select_from_catalog(plan: dict, nar: dict):
    """
    Valide le choix de l'IA dans le catalogue : ids existants, pas deux graphiques sur les mêmes
    données, plafond par type de graphique (diversité), 3-5 KPIs, 3-4 graphiques. Complète avec les
    recommandations des règles si le choix est insuffisant ; sans choix exploitable : recommandations seules.
    """
    nar = nar if isinstance(nar, dict) else {}
    kpi_pool = {k["id"]: k for k in plan.get("kpis", [])}
    chart_pool = {c["id"]: c for c in plan.get("charts", [])}
    max_k, max_c = plan.get("max_kpis", 5), plan.get("max_charts", 4)
    cap = plan.get("type_cap") or {}

    # — KPIs —
    kpis, seen = [], set()
    for it in nar.get("kpis") or []:
        k = kpi_pool.get(it.get("id")) if isinstance(it, dict) else None
        if k and k["id"] not in seen and len(kpis) < max_k:
            kpis.append(k)
            seen.add(k["id"])
    ai_k = len(kpis)
    for k in plan.get("kpis", []):
        if (ai_k == 0 and k.get("recommended") and k["id"] not in seen) or \
           (0 < len(kpis) < 3 and k.get("recommended") and k["id"] not in seen):
            kpis.append(k)
            seen.add(k["id"])

    # — Graphiques —
    charts, groups, counts = [], set(), {}

    def ok(c, extra=0):
        return c["group"] not in groups and counts.get(c["cap_family"], 0) < cap.get(c["cap_family"], 2) + extra

    def take(c):
        charts.append(c)
        groups.add(c["group"])
        counts[c["cap_family"]] = counts.get(c["cap_family"], 0) + 1

    for it in nar.get("charts") or []:
        c = chart_pool.get(it.get("id")) if isinstance(it, dict) else None
        if c and c not in charts and ok(c) and len(charts) < max_c:
            take(c)
    ai_c = len(charts)
    target = max_c if ai_c == 0 else 3
    for extra in (0, 1):
        for c in plan.get("charts", []):
            if len(charts) >= target:
                break
            if c.get("recommended") and c not in charts and ok(c, extra):
                take(c)
    return kpis, charts, (ai_k, ai_c)


def _merge_report(plan: dict, nar: dict, selected_insights: list, facts: str) -> dict:
    """Assemble : chiffres et graphiques de Python (choisis par l'IA, validés) + textes de l'IA."""
    nar = nar if isinstance(nar, dict) else {}
    ai_ok = bool(nar)
    sel_kpis, sel_charts, (ai_k, ai_c) = _select_from_catalog(plan, nar)
    if ai_ok:
        print(f"🧠 Choix de l'IA : {ai_k} KPI(s), {ai_c} graphique(s) retenus "
              f"→ final {len(sel_kpis)} KPI(s), {len(sel_charts)} graphique(s) "
              f"| problème métier : {_clip(nar.get('business_problem'), 140)}")

    kmap = {k.get("id"): k for k in (nar.get("kpis") or []) if isinstance(k, dict)}
    kpis = []
    for n, k in enumerate(sel_kpis):
        t = kmap.get(k["id"], {})
        label = _clip(t.get("label") or k["label"], 60)
        if "estimation" in k["label"].lower() and "estim" not in label.lower():
            label = _clip(label, 48) + " (estimation)"
        kpis.append({
            "id": f"kpi_{n + 1}", "label": label,
            "value": k["value"], "raw_value": k["raw_value"], "unit": k.get("unit", ""),
            "trend": k.get("trend"), "trend_value": k.get("trend_value"),
            "description": _clip(t.get("description") or k.get("_facts", ""), 400),
            "icon": k.get("icon", "chart"),
        })

    cmap = {c.get("id"): c for c in (nar.get("charts") or []) if isinstance(c, dict)}
    charts = []
    for n, c in enumerate(sel_charts):
        t = cmap.get(c["id"], {})
        title = _clip(t.get("title") or c["default_title"], 110)
        if "estimation" in c["default_title"].lower() and "estim" not in title.lower():
            title = _clip(title, 96) + " (estimation)"
        charts.append({
            "id": f"chart_{n + 1}", "type": c["type"], "title": title,
            "description": _clip(t.get("description") or c["default_description"], 400),
            "insight": _clip(t.get("insight") or "", 300),
            "data": c["data"], "options": c["options"],
        })

    imap = {i.get("id"): i for i in (nar.get("insights") or []) if isinstance(i, dict)}
    insights = []
    if selected_insights:
        for ins in selected_insights:
            iid = ins.get("id")
            t = imap.get(iid, {})
            f = " ".join((plan.get("insight_facts") or {}).get(iid, []))
            insights.append({
                "id": iid, "title": ins.get("title") or t.get("title") or "Analyse",
                "description": t.get("description") or _clip(f, 400),
                "value": t.get("value") or ("Données insuffisantes" if f.startswith("Données insuffisantes") else ""),
                "type": ins.get("type", "comparison"),
                "interpretation": t.get("interpretation") or "", "data": {},
            })
    else:
        for n, t in enumerate((nar.get("insights") or [])[:3]):
            if isinstance(t, dict):
                insights.append({
                    "id": t.get("id") or f"insight_{n + 1}", "title": t.get("title") or f"Insight {n + 1}",
                    "description": t.get("description", ""), "value": t.get("value", ""),
                    "type": t.get("type") if t.get("type") in ("trend", "comparison", "total", "anomaly", "distribution") else "comparison",
                    "interpretation": t.get("interpretation", ""), "data": {},
                })

    s = nar.get("summary") if isinstance(nar.get("summary"), dict) else {}
    if not ai_ok:
        lines = [ln.lstrip("- ").strip() for ln in facts.splitlines() if ln.strip()][:4]
        s = {"title": "Rapport d'analyse",
             "description": "Les commentaires de l'IA sont momentanément indisponibles : voici les chiffres calculés. "
                            + " ".join(lines),
             "key_takeaways": []}
    takeaways = [str(x) for x in (s.get("key_takeaways") or []) if x][:3]
    return {
        "summary": {"title": s.get("title") or "Rapport d'analyse", "description": s.get("description") or "",
                    "key_takeaways": takeaways},
        "kpis": kpis, "charts": charts, "insights": insights,
    }


def generate_final_report(aggregated_data: dict, selected_insights: list, metadata: dict) -> dict:
    client = get_openai_client()

    numeric_cols = metadata.get("numeric_columns", [])
    categorical_cols = metadata.get("categorical_columns", [])
    text_cols = metadata.get("text_columns", [])
    date_cols = metadata.get("date_columns", [])
    plan = (aggregated_data or {}).get("plan") or {"charts": [], "kpis": [], "insight_facts": {}, "notes": []}

    facts = _build_facts_digest(aggregated_data, metadata)
    kpi_block, chart_block, insight_block = _plan_blocks(plan, selected_insights)
    notes = "\n".join(f"- {n}" for n in plan.get("notes", []))

    user_msg = f"""DATASET :
- {metadata.get('row_count', 0):,} lignes | {metadata.get('column_count', 0)} colonnes
- Colonnes numériques : {numeric_cols}
- Colonnes catégorielles / texte : {categorical_cols + text_cols}
- Colonnes dates : {date_cols}

NOTES DE CALCUL :
{notes or '- (aucune)'}

FAITS GLOBAUX CALCULÉS PAR PYTHON (fiables — cite-les, ne les recalcule pas) :
{facts}

CATALOGUE DE KPIs (valeurs figées ; ★ = recommandé par les règles) — choisis 3 à 5, écris label et description :
{kpi_block or '  (aucun)'}

CATALOGUE DE GRAPHIQUES (type et données figés ; ★ = recommandé par les règles) — choisis 3 à 4, écris title, description, insight :
{chart_block or '  (aucun)'}

ANALYSES SÉLECTIONNÉES PAR L'UTILISATEUR (un insight de sortie par ligne, même id) :
{insight_block or '  (aucune — propose 3 insights utiles à partir des faits)'}

Génère le JSON. Réponds UNIQUEMENT avec le JSON."""

    allowed = _allowed_numbers([facts, notes, kpi_block, chart_block, insight_block])

    try:
        nar = _chat_json(client, FINAL_REPORT_SYSTEM_PROMPT, user_msg, temperature=0.15, max_tokens=5000)
    except Exception as e:
        print(f"⚠️ Rédaction IA indisponible, rapport chiffré sans commentaires : {e}")
        return _merge_report(plan, {}, selected_insights, facts)

    # Audit : un chiffre écrit par l'IA doit exister dans les faits (ou en dériver simplement)
    bad = _unknown_numbers(_narrative_texts(nar), allowed)
    if len(bad) >= 2:
        print(f"⚠️ {len(bad)} chiffre(s) absents des faits : {bad} — correction demandée")
        try:
            retry_msg = (user_msg + "\n\nTON JSON PRÉCÉDENT :\n" + json.dumps(nar, ensure_ascii=False)[:9000] +
                         f"\n\nCORRECTION : ces chiffres n'existent pas dans les FAITS : {bad}. Réécris le JSON complet "
                         "sans eux : n'utilise que des chiffres présents dans les faits ou des calculs simples dessus.")
            nar2 = _chat_json(client, FINAL_REPORT_SYSTEM_PROMPT, retry_msg, temperature=0.1, max_tokens=5000)
            bad2 = _unknown_numbers(_narrative_texts(nar2), allowed)
            if len(bad2) < len(bad):
                nar, bad = nar2, bad2
        except Exception as e:
            print(f"⚠️ Correction impossible, version initiale conservée : {e}")
    if bad:
        print(f"⚠️ Chiffres non vérifiés conservés : {bad}")

    return _merge_report(plan, nar, selected_insights, facts)


# ============================================================================
# VALIDATION INSIGHT PERSONNALISÉ
# ============================================================================

VALIDATE_INSIGHT_PROMPT = """Tu es un analyste BI senior. Un utilisateur formule une analyse en langage libre ; tu dis si elle est réalisable avec les colonnes du fichier et tu la reformules en question métier précise.

RÈGLES :
- valid=true seulement si l'analyse peut être calculée avec les colonnes listées : dimension + mesure (comparaison, total, répartition), date + mesure (évolution), ou 2 mesures (relation).
- Interprète avec bienveillance les formulations vagues ou le vocabulaire approximatif en choisissant les colonnes les plus pertinentes ; ne refuse pas pour une simple question de mots.
- required_columns : noms EXACTS parmi les colonnes fournies (1 à 3). Jamais un identifiant comme mesure.
- type : "trend" exige une colonne date ; "anomaly" exige une colonne numérique ; sinon "comparison", "total" ou "distribution" — toujours cohérent avec les colonnes choisies.
- reformulated_title : 8 mots max, formulé comme un constat à vérifier. reformulated_description (1-2 phrases) : la question métier + ce qui sera calculé + la décision éclairée.
- feasibility : "high" (colonnes exploitables), "medium" (possible mais limité), "low" (partiel).
- Si valid=false : "reason" (en français) dit PRÉCISÉMENT quelle donnée manque (ex. : « il n'y a pas de colonne de coût, la marge ne peut pas être calculée ») ET propose l'analyse la plus proche réalisable avec les colonnes existantes.

Retourne UNIQUEMENT un JSON valide (sans markdown) :
{
  "valid": true | false,
  "reformulated_title": "Titre court (si valid=true)",
  "reformulated_description": "Description reformulée (si valid=true)",
  "required_columns": ["col1", "col2"],
  "type": "trend|comparison|total|anomaly|distribution",
  "feasibility": "high|medium|low",
  "reason": "Explication + alternative si non réalisable (null si valid=true)"
}"""


def validate_custom_insight(description: str, columns: list, column_types: dict) -> dict:
    client = get_openai_client()
    user_msg = f"""Demande : "{description}"

Colonnes (nom → type) :
{json.dumps({col: column_types.get(col, 'text') for col in columns}, ensure_ascii=False, indent=2)}

Nature probable des colonnes numériques :
{_column_hints(columns, [c for c in columns if column_types.get(c) in ('integer', 'float')]) or '  (aucune indication)'}"""

    result = _chat_json(client, VALIDATE_INSIGHT_PROMPT, user_msg, temperature=0.2, max_tokens=500)
    result.setdefault("valid", False)
    result.setdefault("reformulated_title", None)
    result.setdefault("reformulated_description", None)
    result.setdefault("required_columns", [])
    result.setdefault("type", "comparison")
    result.setdefault("feasibility", "medium")
    result.setdefault("reason", None)

    # Cohérence avec le fichier : colonnes réelles uniquement
    by_norm = {_norm(c): c for c in columns}
    req = []
    for c in result.get("required_columns") or []:
        real = c if c in columns else by_norm.get(_norm(c))
        if real and real not in req:
            req.append(real)
    result["required_columns"] = req
    if result["valid"] and not req:
        result["valid"] = False
        result["reason"] = result.get("reason") or (
            "Aucune colonne du fichier ne correspond à cette analyse. Reformulez avec le nom d'une colonne existante.")
    if result["valid"] and result.get("type") == "trend" and not any(
            column_types.get(c) == "date" for c in req):
        result["type"] = "comparison"

    result["error"] = None
    return result


# ============================================================================
# QUESTION IA SUR UNE ANALYSE
# ============================================================================

def ask_question_on_analysis(question: str, analysis_results: dict, metadata: dict) -> str:
    client = get_openai_client()
    summary = analysis_results.get("summary", {})
    kpis    = analysis_results.get("kpis", [])
    insights = analysis_results.get("insights", [])

    kpi_str = "\n".join([f"  - {k.get('label', '')}: {k.get('value', '')}" for k in kpis[:5]])
    ins_str = "\n".join([f"  - {i.get('title', '')}: {i.get('value', '')} | {i.get('interpretation', '')}"
                         for i in insights[:5]])

    context = f"""Tu es un analyste BI senior qui répond au dirigeant d'une PME.
Rapport : {summary.get('title', 'Analyse')}
Résumé : {summary.get('description', '')}
KPIs : {kpi_str or '(aucun)'}
Insights : {ins_str or '(aucun)'}
Colonnes du fichier : {metadata.get('columns', [])}

RÈGLES : réponds en français, en 5 phrases maximum. Commence par la réponse directe avec les chiffres du rapport ci-dessus.
Termine par l'action concrète à mener (quoi, sur quelle entité). N'invente aucun chiffre : si la réponse n'est pas dans le rapport,
dis-le et précise l'analyse ou la colonne nécessaire pour y répondre."""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": context}, {"role": "user", "content": question}],
        temperature=0.3, max_tokens=800,
    )
    return response.choices[0].message.content.strip()


# ============================================================================
# HELPER JSON
# ============================================================================

def _parse_json(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:-1]).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(cleaned[start:end])
        raise ValueError(f"Impossible de parser la réponse OpenAI : {raw[:300]}")