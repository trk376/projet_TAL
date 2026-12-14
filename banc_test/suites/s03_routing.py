"""03_routing : stratégie de recherche, calibration du reranker et seuils des 3 branches.

À partir des observations de 02_similarity (cosinus et score du reranker des 10 premiers
voisins de chaque cas, étiquettes « solution applicable »), sans nouvel appel aux modèles :

1. Calibration : score brut du reranker (logit) -> probabilité que la solution s'applique,
   par régression logistique (RERANK_CALIB_A / RERANK_CALIB_B).
2. Politique de routage = stratégie × k × porte cosinus × seuils des branches :
     rerank_toujours      le reranker voit toujours les k voisins (porte = COS_PLANCHER bas) ;
     cosinus_puis_rerank  le reranker n'est appelé que si le 1er voisin a cos ≥ SEUIL_HAUT ;
     cosinus_seul         pas de reranker, décision sur le cosinus (plus rapide).
   Branches : 1_direct si score ≥ SEUIL_DIRECT et cos ≥ SEUIL_DIRECT_COS ; 2_adaptation si
   score ≥ SEUIL_ADAPTATION ; sinon 3_generation.
3. Choix sous contraintes : la branche 1 renvoie la solution TELLE QUELLE (aucun garde-fou)
   -> contraintes strictes ; la branche 2 passe par un LLM qui peut refuser (AUCUNE) ->
   contraintes globales un peu plus souples. Objectif : couverture maximale (réutilisations
   correctes / cas réutilisables), puis part de branche 1 (la plus rapide).
4. Validation croisée stratifiée : estimation hors échantillon de chaque stratégie.
5. Vérification des routes : chaque type de cas prend-il la branche attendue ?
"""
from __future__ import annotations

import json
import math
import random

import numpy as np

from banc_test.metrics import bootstrap_statistic
from banc_test.pipeline_exec import current_config
from banc_test.suites.common import (append_long_csv, ci, num, pct, plt, table, unit_row,
                                     write_metrics)
from banc_test.suites.s02_similarity import observations_path

SUITE = "03_routing"
STRATEGIES = ("rerank_toujours", "cosinus_puis_rerank", "cosinus_seul")
DESACTIVE = math.inf


def load_observations(context) -> list[dict]:
    path = observations_path(context)
    if not path.exists():
        from banc_test.suites import s02_similarity
        context.log(SUITE, "observations de 02_similarity absentes : exécution de 02 d'abord")
        s02_similarity.run(context)
    with path.open("r", encoding="utf-8") as handle:
        return [o for o in (json.loads(line) for line in handle) if not o.get("erreur")]


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=float)))


def calibration_points(observations: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """(score reranker, applicable) pour chaque candidat dont l'étiquette est connue."""
    xs, ys = [], []
    for o in observations:
        for c in o["candidats"]:
            if c.get("rerank") is None:
                continue
            label = c.get("applicable")
            if label is None:
                if o["type"] != "hors_domaine":
                    continue
                label = False
            xs.append(float(c["rerank"]))
            ys.append(1.0 if label else 0.0)
    return np.array(xs), np.array(ys)


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 60) -> tuple[float, float] | None:
    """p = sigmoïde(a·x + b) par Newton (IRLS) ; None si une seule classe ou trop peu de points."""
    if len(x) < 8 or y.min() == y.max():
        return None
    X = np.column_stack([x, np.ones_like(x)])
    w = np.zeros(2)
    for _ in range(iters):
        p = sigmoid(X @ w)
        grad = X.T @ (p - y) + l2 * np.array([w[0], 0.0])
        hess = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.diag([1.0, 1e-9])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return float(w[0]), float(w[1])


# --------------------------------------------------------------------------- #
# Évaluation vectorisée d'une politique
# --------------------------------------------------------------------------- #
class Prepared:
    """Pour (stratégie, k, porte) : meilleur score, son cosinus et sa justesse, par cas."""

    def __init__(self, observations: list[dict], strategy: str, k: int, porte: float, a: float, b: float,
                 n_sources: int = 2):
        self.strategy, self.k, self.porte = strategy, k, porte
        n = len(observations)
        self.n = n
        self.pos = np.array([bool(o["positif"]) for o in observations])
        self.types = [o["type"] for o in observations]
        self.s = np.full(n, -np.inf)
        self.c = np.full(n, -np.inf)
        self.ok_best = np.zeros(n, dtype=bool)
        self.ok_any = np.zeros(n, dtype=bool)
        self.rerank_called = np.zeros(n, dtype=bool)
        for i, o in enumerate(observations):
            cands = sorted((c for c in o["candidats"] if c["rang_vecteur"] <= k), key=lambda c: c["rang_vecteur"])
            if not cands:
                continue
            acceptables = set(o["acceptables"])
            if strategy == "cosinus_seul":
                scored = [(float(c["cosinus"]), c) for c in cands]
            else:
                if cands[0]["cosinus"] < porte or any(c.get("rerank") is None for c in cands):
                    continue
                self.rerank_called[i] = True
                scored = [(float(sigmoid(a * float(c["rerank"]) + b)), c) for c in cands]
            scored.sort(key=lambda sc: sc[0], reverse=True)
            self.s[i], best = scored[0]
            self.c[i] = float(best["cosinus"])
            self.ok_best[i] = best["ref"] in acceptables
            self.ok_any[i] = any(c["ref"] in acceptables for _, c in scored[:n_sources])

    def routes(self, sd: float, sdc: float, sa: float, idx=None):
        sel = slice(None) if idx is None else idx
        s, c = self.s[sel], self.c[sel]
        direct = (s >= sd) & (c >= sdc)
        adapt = ~direct & (s >= sa)
        return direct, adapt

    def evaluate(self, sd: float, sdc: float, sa: float, idx=None) -> dict:
        sel = slice(None) if idx is None else idx
        direct, adapt = self.routes(sd, sdc, sa, idx)
        pos, ok_best, ok_any = self.pos[sel], self.ok_best[sel], self.ok_any[sel]
        return _stats(direct, adapt, pos, ok_best, ok_any, self.rerank_called[sel],
                      dict(strategie=self.strategy, k=self.k, porte=self.porte, seuil_direct=sd,
                           seuil_direct_cos=sdc, seuil_adaptation=sa))

    def good_route(self, sd, sdc, sa) -> np.ndarray:
        direct, adapt = self.routes(sd, sdc, sa)
        exact = np.array([t == "doublon_exact" for t in self.types])
        reuse_ok = (direct & self.ok_best) | (adapt & self.ok_any)
        return np.where(~self.pos, ~(direct | adapt), np.where(exact, direct & self.ok_best, reuse_ok))


# Filtre de la branche 2 : le LLM d'adaptation publie une solution applicable avec la probabilité
# `acceptation` et refuse (AUCUNE -> génération) une solution qui ne s'applique pas avec la
# probabilité `refus` (mesurés par 09_chatbot). Valeurs neutres (1, 0) = ancien comportement.
ADAPTATION = {"acceptation": 1.0, "refus": 0.0}


def _publie_adaptation(a_n, a_ok, a_neg):
    """(adaptations correctes publiées, mauvaises publiées, fausses réutilisations publiées)."""
    acc, ref = ADAPTATION["acceptation"], 1.0 - ADAPTATION["refus"]
    return a_ok * acc, (a_n - a_ok) * ref, a_neg * ref


def _stats(direct, adapt, pos, ok_best, ok_any, rerank_called, params) -> dict:
    n = len(pos)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    d_n, a_n = int(direct.sum()), int(adapt.sum())
    d_ok, a_ok = int((direct & ok_best).sum()), int((adapt & ok_any).sum())
    d_neg, a_neg = int((direct & ~pos).sum()), int((adapt & ~pos).sum())
    a_pub_ok, a_pub_bad, a_pub_neg = _publie_adaptation(a_n, a_ok, a_neg)
    published = d_n + a_pub_ok + a_pub_bad
    nan = math.nan
    return {
        **params, "n": n, "positifs": n_pos, "negatifs": n_neg,
        "directs": d_n, "directs_corrects": d_ok, "adaptations": a_n, "adaptations_correctes": a_ok,
        "precision_directe": d_ok / d_n if d_n else nan,
        "fausse_directe": d_neg / n_neg if n_neg else nan,
        "precision_adaptation": a_ok / a_n if a_n else nan,
        # réutilisations PUBLIÉES (après le filtre AUCUNE de l'adaptation)
        "precision": (d_ok + a_pub_ok) / published if published else nan,
        "fausse_reutilisation": (d_neg + a_pub_neg) / n_neg if n_neg else nan,
        "couverture": (d_ok + a_pub_ok) / n_pos if n_pos else nan,
        "couverture_directe": d_ok / n_pos if n_pos else nan,
        "taux_direct": d_n / n if n else nan, "taux_adaptation": a_n / n if n else nan,
        "taux_generation": 1 - (d_n + a_n) / n if n else nan,
        "appels_reranker": float(rerank_called.mean()) if n else nan,
    }


def _z(x: float) -> float:
    return 0.0 if x != x else x


def choose(prep: Prepared, sd_grid, sdc_grid, sa_grid, obj: dict, idx=None) -> tuple[dict, bool]:
    """Meilleurs seuils pour une préparation donnée (contraintes branche 1 puis globales)."""
    sel = slice(None) if idx is None else idx
    s, c = prep.s[sel], prep.c[sel]
    pos, ok_best, ok_any = prep.pos[sel], prep.ok_best[sel], prep.ok_any[sel]
    n_pos, n_neg = max(1, int(pos.sum())), max(1, int((~pos).sum()))
    sa_arr = np.asarray(sa_grid, dtype=float)
    above_sa = s[None, :] >= sa_arr[:, None]                     # (n_sa, n)
    best, best_key, feasible_any = None, None, False
    for sd in sd_grid:
        s_ok = s >= sd
        for sdc in sdc_grid:
            direct = s_ok & (c >= sdc)
            d_n = int(direct.sum())
            d_ok = int((direct & ok_best).sum())
            d_false = int((direct & ~pos).sum()) / n_neg
            d_prec = d_ok / d_n if d_n else 1.0
            direct_feasible = d_prec >= obj["direct_precision"] and d_false <= obj["direct_fausse"]
            adapt = above_sa & ~direct[None, :] & (sa_arr[:, None] <= sd)
            a_n = adapt.sum(axis=1)
            a_ok_pub, a_bad_pub, a_neg_pub = _publie_adaptation(
                a_n, (adapt & ok_any[None, :]).sum(axis=1), (adapt & ~pos[None, :]).sum(axis=1))
            reuse_n = d_n + a_ok_pub + a_bad_pub
            prec = np.where(reuse_n > 0, (d_ok + a_ok_pub) / np.maximum(reuse_n, 1e-9), 1.0)
            false = (int((direct & ~pos).sum()) + a_neg_pub) / n_neg
            cov = (d_ok + a_ok_pub) / n_pos
            feasible = direct_feasible & (prec >= obj["precision"]) & (false <= obj["fausse"]) & (reuse_n > 0)
            for j in range(len(sa_arr)):
                if sa_arr[j] > sd and math.isfinite(sd):
                    continue
                f05 = (1.25 * prec[j] * cov[j] / (0.25 * prec[j] + cov[j])) if prec[j] + cov[j] else 0.0
                key = ((1, cov[j], d_ok / n_pos, prec[j], -false[j]) if feasible[j]
                       else (0, f05 if direct_feasible else f05 / 2, prec[j], -false[j], 0))
                if best_key is None or key > best_key:
                    best_key, best = key, (sd, sdc, float(sa_arr[j]))
                feasible_any |= bool(feasible[j])
    sd, sdc, sa = best
    return prep.evaluate(sd, sdc, sa, idx), feasible_any


def score_grid(values: np.ndarray, n_quantiles: int) -> list[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [DESACTIVE]
    qs = np.unique(np.round(np.quantile(finite, np.linspace(0, 1, n_quantiles)), 4))
    return sorted(set(float(q) for q in qs)) + [DESACTIVE]


# --------------------------------------------------------------------------- #
# Suite
# --------------------------------------------------------------------------- #
def run(context) -> None:
    observations = load_observations(context)
    p = context.params["recherche"]
    k_values = sorted({int(k) for k in p["k_candidats"]})
    strategies = [s for s in p.get("strategies", STRATEGIES) if s in STRATEGIES]
    obj = {"direct_precision": float(p["objectif"]["direct"]["precision_min"]),
           "direct_fausse": float(p["objectif"]["direct"]["fausse_reutilisation_max"]),
           "precision": float(p["objectif"]["global"]["precision_min"]),
           "fausse": float(p["objectif"]["global"]["fausse_reutilisation_max"])}
    n_sources = int(p.get("adaptation_sources", 2))
    filtre = p.get("adaptation_filtre") or {}
    ADAPTATION.update(acceptation=float(filtre.get("acceptation_bonne", 1.0)),
                      refus=float(filtre.get("refus_mauvaise", 0.0)))
    n_q = int(p.get("quantiles_score", 25))
    sdc_grid = [float(x) for x in p.get("seuil_direct_cos", [0.0, 0.8, 0.85, 0.9, 0.95])]
    cos_gate = p["seuil_cosinus"]
    gate_grid = [round(x, 4) for x in np.arange(float(cos_gate["min"]), float(cos_gate["max"]) + 1e-9,
                                                float(cos_gate["pas"]))]
    floors = [float(x) for x in p.get("cos_plancher", [-1.0, 0.2, 0.3, 0.4, 0.5])]

    # ---- 1. calibration
    xs, ys = calibration_points(observations)
    fitted = fit_logistic(xs, ys)
    a, b = fitted if fitted else (1.0, 0.0)
    calib_rows, brier, calib_auc = [], math.nan, math.nan
    if fitted:
        probs = sigmoid(a * xs + b)
        brier = float(np.mean((probs - ys) ** 2))
        from banc_test.metrics import auc
        calib_auc = auc(xs[ys == 1].tolist(), xs[ys == 0].tolist())
        edges = [0.0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0]
        for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            m = (probs >= lo) & ((probs < hi) if j < len(edges) - 2 else (probs <= hi))
            if m.any():
                calib_rows.append([f"{lo:.2f} – {hi:.2f}", int(m.sum()), num(float(probs[m].mean()), 2),
                                   num(float(ys[m].mean()), 2)])
    context.log(SUITE, f"calibration sur {len(xs)} paires : a={a:.3f}, b={b:.3f}"
                       + ("" if fitted else " (impossible : valeurs par défaut)"))

    # ---- 2. préparation de toutes les politiques
    preps: list[Prepared] = []
    for strategy in strategies:
        gates = [0.0] if strategy == "cosinus_seul" else (floors if strategy == "rerank_toujours" else gate_grid)
        for k in k_values:
            for gate in gates:
                preps.append(Prepared(observations, strategy, k, gate, a, b, n_sources))
    all_scores = {s: np.concatenate([pp.s for pp in preps if pp.strategy == s]) for s in strategies}
    grids = {s: score_grid(all_scores[s], n_q) for s in strategies}
    context.log(SUITE, f"{len(preps)} préparations (stratégie × k × porte) sur {len(observations)} cas")

    def best_for(strategy_set, idx=None):
        best, best_key, feasible_any = None, None, False
        for pp in preps:
            if pp.strategy not in strategy_set:
                continue
            g = grids[pp.strategy]
            m, feasible = choose(pp, g, sdc_grid if pp.strategy != "cosinus_seul" else [0.0], g, obj, idx)
            key = (feasible, _z(m["couverture"]), _z(m["couverture_directe"]), _z(m["precision"]),
                   -_z(m["appels_reranker"]))
            if best_key is None or key > best_key:
                best, best_key, best_prep = m, key, pp
            feasible_any |= feasible
        return best, feasible_any, best_prep

    # ---- 3. validation croisée par stratégie (et toutes stratégies confondues)
    folds = int(p.get("validation_croisee_plis", 5))
    rng = random.Random(context.seed)
    n = len(observations)
    pos_idx = [i for i in range(n) if observations[i]["positif"]]
    neg_idx = [i for i in range(n) if not observations[i]["positif"]]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    fold_of = {i: j % folds for j, i in enumerate(pos_idx)}
    fold_of.update({i: j % folds for j, i in enumerate(neg_idx)})

    def cross_validate(strategy_set):
        direct = np.zeros(n, dtype=bool)
        adapt = np.zeros(n, dtype=bool)
        ok_best = np.zeros(n, dtype=bool)
        ok_any = np.zeros(n, dtype=bool)
        called = np.zeros(n, dtype=bool)
        choices = []
        for f in range(folds):
            train = np.array([i for i in range(n) if fold_of[i] != f])
            test = np.array([i for i in range(n) if fold_of[i] == f])
            if not len(train) or not len(test):
                continue
            m, _, pp = best_for(strategy_set, train)
            choices.append((m["strategie"], m["k"], m["porte"], m["seuil_direct"], m["seuil_direct_cos"],
                            m["seuil_adaptation"]))
            d, ad = pp.routes(m["seuil_direct"], m["seuil_direct_cos"], m["seuil_adaptation"], test)
            direct[test], adapt[test] = d, ad
            ok_best[test], ok_any[test], called[test] = pp.ok_best[test], pp.ok_any[test], pp.rerank_called[test]
        pos = np.array([bool(o["positif"]) for o in observations])

        def stats(idx):
            idx = np.asarray(idx)
            return _stats(direct[idx], adapt[idx], pos[idx], ok_best[idx], ok_any[idx], called[idx], {})
        overall = stats(np.arange(n))
        cis = {key: bootstrap_statistic(n, lambda s, key=key: stats(s)[key], seed=context.seed)
               for key in ("couverture", "precision", "fausse_reutilisation", "precision_directe")}
        return overall, cis, choices

    comparison_rows, per_strategy = [], {}
    latency = _rerank_latency(context)
    preps_by_strategy = {}
    for strategy in strategies:
        best, feasible, prep = best_for({strategy})
        oof, cis, choices = cross_validate({strategy})
        preps_by_strategy[strategy] = prep
        per_strategy[strategy] = {"meilleure": best, "contraintes": feasible, "validation_croisee": oof,
                                  "ic": cis, "choix_plis": choices}
        comparison_rows.append([
            strategy, best["k"], num(best["porte"], 2) if strategy != "cosinus_seul" else "—",
            "oui" if feasible else "NON",
            f"{pct(oof['couverture'])} {ci(cis['couverture'])}",
            f"{pct(oof['precision'])} {ci(cis['precision'])}",
            f"{pct(oof['fausse_reutilisation'])} {ci(cis['fausse_reutilisation'])}",
            f"{pct(oof['precision_directe'])} {ci(cis['precision_directe'])}",
            pct(oof["taux_direct"]), pct(oof["taux_adaptation"]), pct(oof["appels_reranker"]),
            num(latency * oof["appels_reranker"], 2) if latency is not None and oof["appels_reranker"] == oof["appels_reranker"] else "n/a",
        ])
    # La STRATÉGIE est choisie hors échantillon (validation croisée) : sûreté d'abord, puis couverture,
    # puis la moins coûteuse en latence (moins d'appels au reranker) ; ses seuils sont ensuite
    # ajustés sur tout le jeu.
    def oof_key(strategy):
        d = per_strategy[strategy]
        o = d["validation_croisee"]
        safe = (_z(o["fausse_reutilisation"]) <= obj["fausse"] and _z(o["precision"]) >= obj["precision"])
        return (safe, d["contraintes"], round(_z(o["couverture"]), 3), round(_z(o["couverture_directe"]), 3),
                -round(_z(o["fausse_reutilisation"]), 3), -_z(o["appels_reranker"]))
    chosen = max(strategies, key=oof_key)
    recommended = per_strategy[chosen]["meilleure"]
    feasible_rec = per_strategy[chosen]["contraintes"]
    prep_rec = preps_by_strategy[chosen]
    oof_rec, cis_rec = per_strategy[chosen]["validation_croisee"], per_strategy[chosen]["ic"]
    choices_rec = per_strategy[chosen]["choix_plis"]

    # ---- configuration actuelle (.env)
    cur_cfg = current_config()
    cur_prep = Prepared(observations, cur_cfg["strategie_routage"], cur_cfg["k"],
                        cur_cfg["seuil_haut"] if cur_cfg["strategie_routage"] == "cosinus_puis_rerank"
                        else cur_cfg["cos_plancher"], cur_cfg["calib_a"], cur_cfg["calib_b"], n_sources)
    cur = cur_prep.evaluate(cur_cfg["seuil_direct"], cur_cfg["seuil_direct_cos"], cur_cfg["seuil_adaptation"])

    # ---- routes par type de cas (politique recommandée)
    good = prep_rec.good_route(recommended["seuil_direct"], recommended["seuil_direct_cos"],
                               recommended["seuil_adaptation"])
    direct, adapt = prep_rec.routes(recommended["seuil_direct"], recommended["seuil_direct_cos"],
                                    recommended["seuil_adaptation"])
    expected = {"doublon_exact": "1_direct", "quasi_doublon": "1 ou 2", "paraphrase_llm": "1 ou 2",
                "hors_domaine": "3_generation"}
    type_rows = []
    for t in sorted(set(prep_rec.types)):
        m = np.array([x == t for x in prep_rec.types])
        sub_pos = prep_rec.pos[m]
        exp = expected.get(t, f"{int(sub_pos.sum())} réutilisables -> 1/2, autres -> 3")
        type_rows.append([t, int(m.sum()), exp, pct(float(direct[m].mean())), pct(float(adapt[m].mean())),
                          pct(float((~direct[m] & ~adapt[m]).mean())), pct(float(good[m].mean()))])

    rows = []
    for i, o in enumerate(observations):
        rows.append(unit_row(context.run_id, SUITE, o["id"], {
            "strategie": recommended["strategie"], "k": recommended["k"], "porte": recommended["porte"],
            "seuil_direct": recommended["seuil_direct"], "seuil_adaptation": recommended["seuil_adaptation"]},
            status="ok", type=o["type"], positif=o["positif"],
            route="1_direct" if direct[i] else ("2_adaptation" if adapt[i] else "3_generation"),
            bonne_route=bool(good[i]), score=float(prep_rec.s[i]) if math.isfinite(prep_rec.s[i]) else None,
            cosinus_meilleur=float(prep_rec.c[i]) if math.isfinite(prep_rec.c[i]) else None))
    append_long_csv(context.output / f"{SUITE}.csv", rows)

    # ---- synthèse
    best_by = {s: per_strategy[s]["validation_croisee"]["couverture"] for s in strategies}
    lines = [
        f"Calibration du reranker : proba = sigmoïde({a:.3f} × score + {b:.3f}) sur {len(xs)} paires "
        f"étiquetées (Brier {num(brier, 3)}, AUC {num(calib_auc, 3)}).",
        f"Contraintes : branche 1 (réponse stockée renvoyée telle quelle) précision ≥ {pct(obj['direct_precision'], 0)} "
        f"et fausse réutilisation ≤ {pct(obj['direct_fausse'], 0)} ; branches 1+2 précision ≥ "
        f"{pct(obj['precision'], 0)} et fausse réutilisation ≤ {pct(obj['fausse'], 0)} (réutilisations publiées : "
        f"l'adaptation publie {pct(ADAPTATION['acceptation'], 0)} des solutions applicables et refuse "
        f"{pct(ADAPTATION['refus'], 0)} des autres, valeurs de 09_chatbot).",
        f"Politique recommandée : {recommended['strategie']}, k={recommended['k']}, porte cosinus "
        f"{num(recommended['porte'], 2)}, SEUIL_DIRECT={_fmt(recommended['seuil_direct'])} (cos ≥ "
        f"{num(recommended['seuil_direct_cos'], 2)}), SEUIL_ADAPTATION={_fmt(recommended['seuil_adaptation'])}. "
        f"Hors échantillon : couverture {pct(oof_rec['couverture'])} {ci(cis_rec['couverture'])}, précision "
        f"{pct(oof_rec['precision'])} {ci(cis_rec['precision'])}, fausse réutilisation "
        f"{pct(oof_rec['fausse_reutilisation'])} ; {pct(oof_rec['taux_direct'])} des tickets en branche 1, "
        f"{pct(oof_rec['taux_adaptation'])} en branche 2.",
    ]
    if {"rerank_toujours", "cosinus_puis_rerank"} <= set(strategies):
        gain = best_by["rerank_toujours"] - best_by["cosinus_puis_rerank"]
        lines.append("Reranker toujours vs seulement si le cosinus passe un seuil : couverture hors échantillon "
                     f"{pct(best_by['rerank_toujours'])} vs {pct(best_by['cosinus_puis_rerank'])} "
                     f"({'+' if gain >= 0 else ''}{num(100 * gain, 1)} points).")
    if "cosinus_seul" in strategies:
        lines.append(f"Sans reranker (cosinus seul) : couverture {pct(best_by['cosinus_seul'])} — "
                     "gain de latence d'un appel au reranker par ticket.")
    alerts = []
    if not fitted:
        alerts.append("Calibration impossible (trop peu de paires étiquetées ou une seule classe) : "
                      "RERANK_CALIB_A=1, RERANK_CALIB_B=0 conservés.")
    if not feasible_rec:
        alerts.append("Aucune politique n'atteint les contraintes : ne pas activer la réutilisation directe "
                      "(branche 1) avant d'avoir plus de cas étiquetés ; la recommandation est la meilleure F0.5.")
    if len(set(choices_rec)) > 1:
        alerts.append("La politique choisie varie d'un pli à l'autre : jeu de cas encore petit, seuils indicatifs.")
    if cur["fausse_reutilisation"] == cur["fausse_reutilisation"] and cur["fausse_reutilisation"] > obj["fausse"]:
        alerts.append(f"Configuration actuelle : {pct(cur['fausse_reutilisation'])} des tickets sans solution "
                      "connue reçoivent une solution stockée (directe ou adaptée).")
    bad_exact = [r for r in type_rows if r[0] == "doublon_exact"]
    if bad_exact and bad_exact[0][3] != "n/a" and float(bad_exact[0][3].rstrip(" %")) < 80:
        alerts.append("Moins de 80 % des doublons exacts passent par la branche 1 : la réponse la plus rapide "
                      "n'est pas servie aux demandes déjà vues.")

    recommendation = {
        "strategie_routage": recommended["strategie"], "k": recommended["k"],
        "cos_plancher": recommended["porte"] if recommended["strategie"] == "rerank_toujours" else None,
        "seuil_haut": recommended["porte"] if recommended["strategie"] == "cosinus_puis_rerank" else None,
        "seuil_direct": _finite(recommended["seuil_direct"]), "seuil_direct_cos": recommended["seuil_direct_cos"],
        "seuil_adaptation": _finite(recommended["seuil_adaptation"]),
        "calib_a": round(a, 4), "calib_b": round(b, 4), "contraintes_satisfaites": feasible_rec,
        # seuils calibrés sur des cosinus calculés avec (ou sans) consigne : à garder ensemble
        "embed_consigne": int(__import__("chatbot").ConfigChatbot.depuis_env().embed_consigne),
    }
    recommendation = {k: v for k, v in recommendation.items() if v is not None}
    write_metrics(context, SUITE, {
        "titre": "Routage : stratégie de recherche, calibration et seuils des 3 branches",
        "resume": lines,
        "tableaux": [
            table("Comparaison des stratégies (meilleurs seuils de chacune, validation croisée)",
                  ["stratégie", "k", "porte cos", "contraintes", "couverture", "précision", "fausse réutil.",
                   "précision branche 1", "branche 1", "branche 2", "appels reranker", "coût reranker moyen (s)"],
                  comparison_rows,
                  note="Couverture = réutilisations correctes / cas réutilisables. Coût reranker = part des tickets "
                       "où il est appelé × latence médiane mesurée en 02."),
            table("Configuration actuelle (.env) et recommandée",
                  ["configuration", "stratégie", "k", "porte", "seuil direct", "seuil adaptation", "couverture",
                   "précision", "fausse réutil.", "branche 1", "branche 2"],
                  [_cfg_row("actuelle", cur), _cfg_row("recommandée (sur tout le jeu)", recommended),
                   _cfg_row("recommandée (validation croisée)", {**recommended, **oof_rec})]),
            table("Route empruntée par type de cas (politique recommandée)",
                  ["type", "n", "route attendue", "branche 1", "branche 2", "branche 3", "bonne route"], type_rows),
            table("Calibration du reranker (fiabilité par tranche de probabilité)",
                  ["probabilité prédite", "n", "moyenne prédite", "taux observé"], calib_rows),
            table(f"Stabilité des seuils entre plis (stratégie {chosen})",
                  ["stratégie", "k", "porte", "seuil direct", "cos direct", "seuil adaptation"],
                  [[c[0], c[1], num(c[2], 2), _fmt(c[3]), num(c[4], 2), _fmt(c[5])] for c in choices_rec]),
        ],
        "figures": _figures(context, preps, grids, sdc_grid, recommended, xs, ys, a, b),
        "alertes": alerts,
        "valeurs": {"calibration": {"a": a, "b": b, "brier": brier, "n": len(xs)},
                    "strategies": {s: {k: v for k, v in d.items() if k != "ic"} for s, d in per_strategy.items()},
                    "actuelle": cur, "recommandee": recommended, "validation_croisee": oof_rec},
        "recommandation": recommendation,
    })


def _fmt(x) -> str:
    return "désactivé" if x is None or not math.isfinite(float(x)) else f"{float(x):.3f}"


def _finite(x):
    return round(float(x), 4) if math.isfinite(float(x)) else 2.0  # > 1 : branche désactivée


def _cfg_row(label, m) -> list:
    return [label, m.get("strategie"), m.get("k"), num(m.get("porte"), 2), _fmt(m.get("seuil_direct")),
            _fmt(m.get("seuil_adaptation")), pct(m["couverture"]), pct(m["precision"]),
            pct(m["fausse_reutilisation"]), pct(m["taux_direct"]), pct(m["taux_adaptation"])]


def _rerank_latency(context) -> float | None:
    path = context.output / "metriques" / "02_similarity.json"
    if not path.exists():
        return None
    lat = json.loads(path.read_text(encoding="utf-8")).get("valeurs", {}).get("latence", {}).get("rerank")
    return float(lat["p50"]) if lat else None


def _figures(context, preps, grids, sdc_grid, recommended, xs, ys, a, b) -> list[str]:
    try:
        pyplot = plt()
    except Exception:
        return []
    names = []
    fig, ax = pyplot.subplots(figsize=(6.5, 4.5))
    colors = {"rerank_toujours": "#264653", "cosinus_puis_rerank": "#e9c46a", "cosinus_seul": "#e76f51"}
    for strategy in colors:
        pts = set()
        for pp in preps:
            if pp.strategy != strategy:
                continue
            g = grids[strategy][:: max(1, len(grids[strategy]) // 12)] + [DESACTIVE]
            for sa in g:
                m = pp.evaluate(DESACTIVE, 0.0, sa)
                if m["adaptations"] and m["couverture"] == m["couverture"]:
                    pts.add((round(m["couverture"], 3), round(m["precision"], 3)))
        frontier, best_prec = [], -1
        for cov, prec in sorted(pts, key=lambda x: (-x[0], -x[1])):
            if prec > best_prec:
                frontier.append((cov, prec))
                best_prec = prec
        if frontier:
            xs_f, ys_f = zip(*sorted(frontier))
            ax.plot(xs_f, ys_f, marker=".", color=colors[strategy], label=strategy)
    ax.set_xlabel("couverture (réutilisations correctes / cas réutilisables)")
    ax.set_ylabel("précision des réutilisations")
    ax.set_title("Compromis couverture / précision par stratégie")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(context.output / "03_strategies.png", dpi=120)
    pyplot.close(fig)
    names.append("03_strategies.png")
    if len(xs):
        fig, ax = pyplot.subplots(figsize=(6, 4))
        order = np.argsort(xs)
        ax.scatter(xs, ys + np.random.default_rng(0).uniform(-0.03, 0.03, len(ys)), s=8, alpha=0.4,
                   color="#264653", label="paires étiquetées")
        ax.plot(xs[order], sigmoid(a * xs[order] + b), color="#e76f51", label="calibration")
        ax.set_xlabel("score brut du reranker")
        ax.set_ylabel("P(solution applicable)")
        ax.set_title("Calibration du reranker")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(context.output / "03_calibration.png", dpi=120)
        pyplot.close(fig)
        names.append("03_calibration.png")
    return names
