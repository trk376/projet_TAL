"""Figures pour slides : branche 3 (génération pure), tout ce qui a été testé et pourquoi le choix final.

Lance avec l'environnement tf_env :
    /home/trk/anaconda3/envs/tf_env/bin/python analyse/figures_generation.py
Écrit des PNG 16:9 (2000 × 1125 px) dans analyse/figures_generation/. Aucune donnée de ticket : uniquement
des résultats agrégés du run (metriques/04_generation.json, juge_claude/).
"""
from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

RUN = "20261209-110108-REEL-full-76697"
ICI = Path(__file__).resolve().parent
DOSSIER = ICI.parent / "resultats" / RUN
SORTIE = ICI / "figures_generation"
SORTIE.mkdir(exist_ok=True)

# Palette (validée) : bleu = choix retenu, gris = autres options, orange = juge/variante comparée
BLEU, ORANGE, VERT_SERIE = "#257de0", "#f47230", "#00b894"
BON, MAUVAIS = "#0aac23", "#dc3c3d"
GRIS, GRIS_CLAIR, GRIS_FONCE = "#9a9a9a", "#d4d4d4", "#6b6b6b"
ENCRE, ENCRE_2 = "#1f1f1f", "#555555"

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "axes.edgecolor": GRIS_CLAIR, "axes.labelcolor": ENCRE_2, "xtick.color": ENCRE_2, "ytick.color": ENCRE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 1, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 13,
    "figure.facecolor": "white", "savefig.facecolor": "white", "text.color": ENCRE,
})

NOMS = {
    "simple": "simple (1 génération)",
    "boucle max_iter=1": "boucle, 1 tour",
    "boucle max_iter=2": "boucle, 2 tours",
    "boucle max_iter=3": "boucle, 3 tours",
    "boucle max_iter=4": "boucle, 4 tours",
    "best_of_n n=2 sélection=gros": "best-of-2, choix par le gros LLM",
    "best_of_n n=2 sélection=petit": "best-of-2, choix par le petit LLM",
    "best_of_n n=3 sélection=gros": "best-of-3, choix par le gros LLM",
    "best_of_n n=3 sélection=petit": "best-of-3, choix par le petit LLM",
    "guidee": "guidée (points clés d'abord)",
    "guidee + vérif": "guidée + vérification",
}
CHOIX = "boucle max_iter=1"


def fr(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def val(texte):
    """'45.4 % [36.9 ; 53.9]' -> (45.4, 36.9, 53.9) ; '6.4' -> (6.4, None, None)."""
    nums = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", str(texte))]
    return (nums + [None, None, None])[:3]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - m), min(1.0, c + m)


def figure(titre, sous_titre, source="Banc de test, run " + RUN):
    fig = plt.figure(figsize=(13.33, 7.5), dpi=150)
    fig.text(0.04, 0.95, titre, fontsize=21, fontweight="bold", va="top", color=ENCRE)
    fig.text(0.04, 0.885, sous_titre, fontsize=15, va="top", color=ENCRE_2)
    fig.text(0.04, 0.018, source, fontsize=10.5, color=GRIS)
    return fig


def note(fig, texte, x=0.04, y=0.095, taille=13, couleur=ENCRE):
    """Phrase de conclusion en bas de slide, repliée pour ne jamais déborder."""
    largeur = int(122 * 13 / taille * (0.96 - x) / 0.92)
    fig.text(x, y, textwrap.fill(texte, largeur), fontsize=taille, color=couleur, va="center", linespacing=1.35)


AFFICHER = False  # True dans le notebook : la figure s'affiche en plus d'être enregistrée


def sauver(fig, nom):
    fig.savefig(SORTIE / nom, dpi=150)
    if AFFICHER:
        plt.show()
    else:
        plt.close(fig)
        print("écrit", SORTIE / nom)


# --------------------------------------------------------------------------- données
m04 = json.loads((DOSSIER / "metriques" / "04_generation.json").read_text(encoding="utf-8"))
tab = {t["titre"].split(" (")[0].split(" :")[0]: t for t in m04["tableaux"]}
lignes = m04["tableaux"][0]
col = {c: i for i, c in enumerate(lignes["colonnes"])}
strat = {}
for l in lignes["lignes"]:
    strat[(l[col["configuration"]], float(l[col["temp."]]))] = {
        "pass": val(l[col["pass juge 1"]]), "incorrect": val(l[col["public INCORRECT"]]),
        "moy": val(l[col["durée moy. (s)"]])[0], "p95": val(l[col["p95 (s)"]])[0],
        "budget": val(l[col["dans le budget"]])[0], "appels": val(l[col["appels LLM"]])[0]}
hk = json.loads((DOSSIER / "juge_claude" / "resultat.json").read_text(encoding="utf-8"))
ORDRE = list(NOMS)


# --------------------------------------------------------------------------- 1. ce qui a été testé
def fig_teste():
    fig = figure("Génération : 11 façons de faire, testées sur les mêmes tickets",
                 "Quand la mémoire n'a rien d'utile, le gros LLM (gemma-3-27B) écrit la réponse ; le petit (gemma-3-4B) peut l'aider.")
    ax = fig.add_axes([0.03, 0.17, 0.94, 0.66]); ax.axis("off"); ax.set_xlim(0, 4); ax.set_ylim(0, 1)
    familles = [
        ("Simple", "1 variante", "Une seule génération,\npubliée telle quelle.", GRIS_FONCE),
        ("Boucle", "4 variantes : 1 à 4 tours", "Générer, puis le petit LLM\nvérifie ; corriger si besoin,\njusqu'à N fois. Échec final\n→ technicien.", BLEU),
        ("Best-of-N", "4 variantes : N = 2 ou 3,\nchoix par le gros\nou le petit LLM", "Générer N réponses ;\nun LLM choisit\nla meilleure.", GRIS_FONCE),
        ("Guidée", "2 variantes : ± vérification", "Le petit LLM liste\nd'abord les points clés ;\nle gros rédige à partir\nde cette liste.", GRIS_FONCE),
    ]
    for i, (nom, variantes, desc, c) in enumerate(familles):
        x = i + 0.06
        ax.add_patch(FancyBboxPatch((x, 0.08), 0.88, 0.86, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="white", ec=c, lw=3 if c == BLEU else 1.6))
        ax.text(x + 0.44, 0.84, nom, ha="center", va="center", fontsize=22, fontweight="bold", color=c)
        ax.text(x + 0.44, 0.69, variantes, ha="center", va="center", fontsize=13.5, color=ENCRE_2)
        ax.text(x + 0.44, 0.38, desc, ha="center", va="center", fontsize=14, color=ENCRE, linespacing=1.45)
        if c == BLEU:
            ax.text(x + 0.44, 0.14, "retenue (1 tour)", ha="center", fontsize=13, color=BLEU, fontweight="bold")
    fig.text(0.5, 0.115, "× 3 températures (0,3 · 0,7 · 1,0)   × 94 tickets réels   × 3 répétitions   =   9 306 réponses",
             ha="center", fontsize=17, fontweight="bold", color=ENCRE)
    fig.text(0.5, 0.072, "toutes notées par un juge LLM (gemma-12B) ; 300 tirées au hasard re-notées par un juge extérieur (Claude Haiku)",
             ha="center", fontsize=13.5, color=ENCRE_2)
    sauver(fig, "01_ce_qui_a_ete_teste.png")


# --------------------------------------------------------------------------- 2. quel juge croire
def fig_juges():
    fig = figure("Quel juge croire ? gemma se trouve bon, Haiku est plus sévère",
                 f"Même échantillon de {hk['reponses_notees']} réponses générées. Part jugée « bonne » par chaque juge.")
    ax = fig.add_axes([0.30, 0.24, 0.62, 0.56])
    noms = ["Claude Haiku\n(juge extérieur)", "gemma-12B\n(même famille que le générateur)", "gemma-4B"]
    v = [100 * hk["taux_pass_claude"], 100 * hk["taux_pass_juge1_meme_echantillon"], 100 * hk["taux_pass_juge2_meme_echantillon"]]
    y = np.arange(3)[::-1]
    ax.barh(y, v, color=[BLEU, ORANGE, GRIS], height=0.55)
    for yi, vi in zip(y, v):
        ax.text(vi + 1.2, yi, f"{fr(vi)} %", va="center", fontsize=17, fontweight="bold")
    ax.set_yticks(y, noms); ax.set_xlim(0, 100); ax.set_xlabel("réponses jugées bonnes (%)"); ax.grid(axis="y", visible=False)
    note(fig, f"gemma-12B valide 3 fois plus de réponses que Haiku ; gemma-4B valide presque tout. Contrôle : les "
              f"{hk['temoins']} réponses volontairement mauvaises glissées dans l'échantillon sont toutes rejetées par Haiku "
              f"({hk['temoins_rejetes']}/{hk['temoins']}). La suite utilise Haiku pour la qualité.")
    sauver(fig, "02_quel_juge.png")


# --------------------------------------------------------------------------- 3. qualité (Haiku)
def fig_qualite():
    fig = figure("Qualité : aucune stratégie ne se détache",
                 "Réponses jugées bonnes par Claude Haiku, avec l'intervalle de confiance à 95 % (≈ 60-70 réponses par stratégie).")
    ax = fig.add_axes([0.33, 0.2, 0.6, 0.63])
    pc = [(k, hk["par_config"][k]["n"], hk["par_config"][k]["taux_pass"]) for k in ORDRE if k in hk["par_config"]]
    pc.sort(key=lambda t: -t[2])
    for i, (k, n, p) in enumerate(pc):
        bons = round(p * n); lo, hi = wilson(bons, n)
        c = BLEU if k == CHOIX else GRIS_FONCE
        ax.hlines(i, 100 * lo, 100 * hi, color=c, lw=4, alpha=.35)
        ax.plot(100 * p, i, "o", ms=11, color=c, mec="white", mew=2)
        ax.text(100 * hi + 0.8, i, f"{fr(100 * p)} %  ({bons}/{n})", va="center", fontsize=13, color=ENCRE_2)
    ax.set_yticks(range(len(pc)), [NOMS[k] for k, _, _ in pc]); ax.invert_yaxis()
    for lbl, (k, _, _) in zip(ax.get_yticklabels(), pc):
        if k == CHOIX:
            lbl.set_color(BLEU); lbl.set_fontweight("bold")
    ax.set_xlim(0, 36); ax.set_xlabel("réponses jugées bonnes (%)"); ax.grid(axis="y", visible=False)
    note(fig, "Toutes entre 6 et 12 % et tous les intervalles se recouvrent : la qualité seule ne permet pas de choisir. "
              "On départage sur le temps et sur ce qui est publié.", taille=14)
    sauver(fig, "03_qualite_par_strategie.png")


# --------------------------------------------------------------------------- 4. temps
def fig_temps():
    fig = figure("Temps : boucles longues et génération guidée trop lentes",
                 "Temps de génération à T = 0,3 sur 282 réponses par stratégie. Budget de la génération : 12 s (objectif 15 s au total).")
    ax = fig.add_axes([0.33, 0.2, 0.5, 0.6])
    ks = sorted(ORDRE, key=lambda k: strat[(k, 0.3)]["p95"])
    y = np.arange(len(ks))
    for i, k in enumerate(ks):
        s = strat[(k, 0.3)]; c = BLEU if k == CHOIX else GRIS_FONCE
        ax.hlines(i, s["moy"], s["p95"], color=c, lw=3, alpha=.4)
        ax.plot(s["moy"], i, "o", ms=10, color=c, mec="white", mew=2)
        ax.plot(s["p95"], i, "D", ms=9, color=c, mec="white", mew=2)
        ax.text(29, i, f"{fr(s['budget'], 0)} %", va="center", ha="right", fontsize=14,
                color=MAUVAIS if s["budget"] < 95 else ENCRE_2, fontweight="bold" if s["budget"] < 95 else "normal")
    ax.axvline(12, ls="--", color=MAUVAIS, lw=1.6); ax.text(12.3, -0.95, "budget 12 s", color=MAUVAIS, fontsize=13)
    ax.text(29, -0.95, "dans le budget", ha="right", fontsize=13, color=ENCRE_2)
    ax.set_ylim(len(ks) - 0.5, -1.4)
    ax.set_yticks(y, [NOMS[k] for k in ks]); ax.set_xlim(0, 29.5)
    for lbl, k in zip(ax.get_yticklabels(), ks):
        if k == CHOIX:
            lbl.set_color(BLEU); lbl.set_fontweight("bold")
    ax.set_xlabel("secondes"); ax.grid(axis="y", visible=False)
    ax.plot([], [], "o", color=GRIS_FONCE, ms=10, label="moyenne")
    ax.plot([], [], "D", color=GRIS_FONCE, ms=9, label="95e centile (5 % des réponses sont plus lentes)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 0.25), fontsize=12.5, handletextpad=0.3)
    ax.get_legend().get_texts()[1].set_text("95e centile\n(5 % plus lentes)")
    note(fig, "Simple, best-of-N et la boucle à 1 tour tiennent le budget presque toujours. Au-delà d'un tour de correction, "
              "ou avec la génération guidée, 18 à 29 % des réponses arrivent trop tard.", taille=14)
    sauver(fig, "04_temps_par_strategie.png")


# --------------------------------------------------------------------------- 5. compromis
def fig_compromis():
    fig = figure("Le meilleur compromis : la boucle à 1 tour",
                 "Chaque point est une stratégie (T = 0,3). En bas à gauche = rapide ET publie peu de mauvaises réponses.")
    ax = fig.add_axes([0.08, 0.2, 0.86, 0.63])
    ax.axvspan(0, 12, color="#eef5fd", zorder=0); ax.text(0.4, 73.5, "tient dans le budget de 12 s", color=BLEU, fontsize=13)
    decal = {"boucle max_iter=3": (10, -4), "boucle max_iter=4": (-12, 12), "guidee + vérif": (12, -4),
             "boucle max_iter=2": (12, -16), "simple": (-12, 0), "guidee": (12, 0), CHOIX: (14, -4)}
    for k in ORDRE:
        s = strat[(k, 0.3)]; y, lo, hi = s["incorrect"]; c = BLEU if k == CHOIX else GRIS_FONCE
        if k == CHOIX:
            ax.errorbar(s["p95"], y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=c, alpha=.3, lw=3)
        ax.plot(s["p95"], y, "o", ms=16 if k == CHOIX else 11, color=c, mec="white", mew=2, zorder=3)
        if k.startswith("best_of_n"):
            continue
        dx, dy = decal.get(k, (8, 4))
        ax.annotate(NOMS[k], (s["p95"], y), textcoords="offset points", xytext=(dx, dy), fontsize=13 if k == CHOIX else 11.5,
                    color=BLEU if k == CHOIX else ENCRE_2, fontweight="bold" if k == CHOIX else "normal",
                    ha="right" if dx < 0 else "left")
    bo = [strat[(k, 0.3)] for k in ORDRE if k.startswith("best_of_n")]
    b2 = strat[("best_of_n n=2 sélection=gros", 0.3)]
    ax.annotate("best-of-2 / best-of-3\n(4 variantes, 60 à 68 %)", (b2["p95"], b2["incorrect"][0]),
                textcoords="offset points", xytext=(14, -6), fontsize=11.5, color=ENCRE_2, va="center")
    ax.set_xlim(0, 30); ax.set_ylim(35, 78)
    ax.set_xlabel("temps de génération, 95e centile (s)")
    ax.set_ylabel("réponses incorrectes publiées (%)")
    note(fig, "La boucle à 1 tour publie environ 20 points de mauvaises réponses de moins que simple ou best-of-N, en restant dans "
              "le budget. « Incorrecte publiée » = publiée sans validation du juge gemma-12B, indulgent : comparer les points entre eux.",
         y=0.085, taille=13, couleur=ENCRE_2)
    sauver(fig, "05_compromis_temps_erreurs.png")


# --------------------------------------------------------------------------- 6. tours de correction
def fig_tours():
    t = tab["Boucle"]; c = {n: i for i, n in enumerate(t["colonnes"])}
    rows = t["lignes"]
    fig = figure("Corriger plus d'une fois ne sert à rien",
                 "Boucle : effet de chaque tour de correction supplémentaire, sur les mêmes réponses (846 paires, juge gemma-12B).")
    ax = fig.add_axes([0.1, 0.2, 0.84, 0.62])
    x = np.arange(len(rows)); w = 0.36
    gain = [int(r[c["fail→pass"]]) for r in rows]; perte = [int(r[c["pass→fail"]]) for r in rows]
    ax.bar(x - w / 2 - 0.01, gain, w, color=BON, label="mauvaise → bonne")
    ax.bar(x + w / 2 + 0.01, perte, w, color=MAUVAIS, label="bonne → mauvaise")
    for xi, g, p, r in zip(x, gain, perte, rows):
        ax.text(xi - w / 2, g + 0.6, str(g), ha="center", fontsize=16, fontweight="bold")
        ax.text(xi + w / 2, p + 0.6, str(p), ha="center", fontsize=16, fontweight="bold")
        ax.text(xi, max(g, p) + 4.5, f"p = {r[c['p McNemar']].replace('.', ',')}  ·  +{r[c['temps ajouté (s)']].replace('.', ',')} s",
                ha="center", fontsize=13.5, color=ENCRE_2)
    ax.set_xticks(x, [f"tour {r[c['passage']].replace(' → ', ' → ')}" for r in rows])
    ax.set_ylabel("réponses"); ax.set_ylim(0, 42); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=14)
    note(fig, "Le 2e tour répare 29 réponses mais en abîme 26 (différence non significative, p = 0,79) et coûte 1,8 s. "
              "Les tours suivants ne changent presque rien. On garde 1 tour.", taille=14)
    sauver(fig, "06_tours_de_correction.png")


# --------------------------------------------------------------------------- 7. la vérification comme filtre
def _filtre():
    cle = json.loads((DOSSIER / "juge_claude" / "cle.json").read_text(encoding="utf-8"))
    dims = ["pertinence", "exactitude", "completude", "faisabilite", "clarte", "accord_reference"]
    bonnes = {}
    for f in sorted((DOSSIER / "juge_claude" / "notes").glob("lot_*.jsonl")):
        for brut in re.findall(r"\{.*\}", f.read_text(encoding="utf-8")):
            brut = re.sub(r'^\{\s*("id"\s*:\s*"[^"]+")\s*:', r"{\1,", brut)
            try:
                o = json.loads(brut); s = {d: int(o["scores"][d]) for d in dims}
            except Exception:
                continue
            bonnes[o["id"]] = all(s[d] >= 4 for d in dims[:5]) and s["accord_reference"] >= 3
    compte = {}
    for eid, info in cle.items():
        if info["temoin"] or eid not in bonnes:
            continue
        for cf in info["configs"]:
            cle_issue = ("publiée" if cf["publiee"] else "retenue") + ("_bonne" if bonnes[eid] else "_mauvaise")
            compte.setdefault(cf["config"], {}).setdefault(cle_issue, 0)
            compte[cf["config"]][cle_issue] += 1
    return compte


def fig_filtre():
    compte = _filtre()
    ks = ["simple", "best_of_n n=2 sélection=gros", "guidee", "guidee + vérif", CHOIX]
    fig = figure("La vérification ne rend pas meilleur : elle filtre",
                 "Échantillon jugé par Claude Haiku. Une réponse dont la vérification échoue n'est pas publiée : elle part au technicien.")
    ax = fig.add_axes([0.3, 0.27, 0.64, 0.56])
    parts = [("publiée_bonne", BON, "publiée, bonne"), ("publiée_mauvaise", MAUVAIS, "publiée, mauvaise"),
             ("retenue_mauvaise", GRIS_FONCE, "envoyée au technicien, mauvaise"), ("retenue_bonne", GRIS_CLAIR, "envoyée au technicien, bonne")]
    for i, k in enumerate(ks):
        gauche = 0
        for cle_issue, c, _ in parts:
            v = compte.get(k, {}).get(cle_issue, 0)
            ax.barh(i, v, left=gauche, color=c, height=0.6, edgecolor="white", linewidth=2)
            if v >= 3:
                ax.text(gauche + v / 2, i, str(v), ha="center", va="center", fontsize=14, fontweight="bold",
                        color="white" if c != GRIS_CLAIR else ENCRE)
            gauche += v
    ax.set_yticks(range(len(ks)), [NOMS[k] for k in ks]); ax.invert_yaxis()
    for lbl, k in zip(ax.get_yticklabels(), ks):
        if k == CHOIX:
            lbl.set_color(BLEU); lbl.set_fontweight("bold")
    ax.set_xlabel("réponses"); ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=c, label=nom) for _, c, nom in parts], loc="upper center",
              bbox_to_anchor=(0.4, -0.13), ncol=4, fontsize=12.5, handlelength=1.2, columnspacing=1.2)
    s, b = compte["simple"], compte[CHOIX]
    note(fig, f"Avec la boucle à 1 tour, les mauvaises réponses publiées passent de {s.get('publiée_mauvaise', 0)} à "
              f"{b.get('publiée_mauvaise', 0)} : sur les {b.get('retenue_mauvaise', 0) + b.get('retenue_bonne', 0)} réponses "
              f"envoyées au technicien, {b.get('retenue_mauvaise', 0)} étaient mauvaises. Le prix : une bonne réponse perdue.",
         y=0.07, taille=14)
    sauver(fig, "07_verification_filtre.png")


# --------------------------------------------------------------------------- 8. température
def fig_temperature():
    fig = figure("La température change peu : 0,3 est retenue",
                 "Réponses incorrectes publiées (juge gemma-12B) selon la température, pour quatre stratégies représentatives.")
    ax = fig.add_axes([0.09, 0.2, 0.62, 0.62])
    ks = [("simple", GRIS_FONCE), ("best_of_n n=2 sélection=gros", ORANGE), ("guidee + vérif", VERT_SERIE), (CHOIX, BLEU)]
    temps = [0.3, 0.7, 1.0]
    for k, c in ks:
        ys = [strat[(k, t)]["incorrect"][0] for t in temps]
        ax.plot(temps, ys, "-o", color=c, lw=2.5 if k == CHOIX else 2, ms=9, mec="white", mew=2)
        ax.text(1.03, ys[-1], NOMS[k], va="center", fontsize=13, color=c if k == CHOIX else ENCRE_2,
                fontweight="bold" if k == CHOIX else "normal", transform=ax.transData, clip_on=False)
    ax.set_xticks(temps, ["0,3", "0,7", "1,0"]); ax.set_xlim(0.25, 1.02); ax.set_ylim(35, 75)
    ax.set_xlabel("température"); ax.set_ylabel("réponses incorrectes publiées (%)")
    note(fig, "Écarts de 1 à 4 points selon la température, bien moins que l'incertitude (± 8 points). On garde 0,3, qui donne "
              "des réponses plus stables d'une fois sur l'autre.", taille=14)
    sauver(fig, "08_temperature.png")


# --------------------------------------------------------------------------- 9. sur quoi ça pèche
def fig_dimensions():
    d = hk["notes_moyennes"]
    noms = {"clarte": "clarté", "exactitude": "exactitude", "pertinence": "pertinence", "faisabilite": "faisabilité",
            "completude": "complétude", "accord_reference": "accord avec le technicien"}
    ks = sorted(d, key=lambda k: -d[k])
    fig = figure("Ce qui pèche : complétude et accord avec le technicien",
                 "Notes moyennes de Claude Haiku (1 à 5) sur 300 réponses générées ; orange = sous la moyenne de 3.")
    ax = fig.add_axes([0.3, 0.22, 0.6, 0.6])
    y = np.arange(len(ks))
    ax.barh(y, [d[k] for k in ks], color=[BLEU if d[k] >= 3 else ORANGE for k in ks], height=0.58)
    for yi, k in zip(y, ks):
        ax.text(d[k] + 0.05, yi, fr(d[k]), va="center", fontsize=16, fontweight="bold")
    ax.axvline(3, ls="--", color=GRIS_FONCE, lw=1.4); ax.text(3.03, len(ks) - 0.45, "moyen (3)", color=GRIS_FONCE, fontsize=12.5)
    ax.set_yticks(y, [noms[k] for k in ks]); ax.invert_yaxis(); ax.set_xlim(0, 5); ax.set_xlabel("note moyenne")
    ax.grid(axis="y", visible=False)
    note(fig, "Les réponses sont claires mais génériques : le LLM ne connaît ni la vraie cause de la panne ni les procédures "
              "locales de l'université. Seule la mémoire des tickets résolus apporte ces informations.", taille=14)
    sauver(fig, "09_points_faibles.png")


# --------------------------------------------------------------------------- 10. synthèse
def fig_synthese():
    s = strat[(CHOIX, 0.3)]; b = _filtre()[CHOIX]; simple = _filtre()["simple"]
    fig = figure("Retenu : générer, vérifier, corriger une fois, sinon technicien",
                 "GENERATION_STRATEGIE=boucle · LLM_MAX_ITER=1 · LLM_TEMPERATURE=0.3 · GENERATION_INCERTAINE=escalader")
    ax = fig.add_axes([0.02, 0.3, 0.96, 0.52]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4)

    def boite(x, y, w, h, texte, c, gras=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15", fc="white", ec=c, lw=2.4))
        ax.text(x + w / 2, y + h / 2, texte, ha="center", va="center", fontsize=14.5, color=ENCRE,
                fontweight="bold" if gras else "normal", linespacing=1.35)

    def fleche(x1, y1, x2, y2, texte="", c=GRIS_FONCE):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=22, color=c, lw=2))
        if texte:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.18, texte, ha="center", fontsize=13, color=c, fontweight="bold")

    boite(0.1, 1.5, 1.6, 1.0, "Demande\n(rien en mémoire)", GRIS)
    boite(2.2, 1.5, 1.9, 1.0, "Générer\ngros LLM, T = 0,3", BLEU, True)
    boite(4.6, 1.5, 1.7, 1.0, "Vérifier\npetit LLM", BLEU, True)
    boite(6.9, 2.75, 1.4, 0.9, "Publier", BON, True)
    boite(6.9, 0.3, 1.9, 1.0, "Corriger 1 fois\npuis revérifier", BLEU)
    boite(8.6, 2.75, 1.3, 0.9, "Publier", BON, True)
    boite(9.05, 0.3, 0.92, 1.0, "Techni-\ncien", GRIS_FONCE, True)
    fleche(1.7, 2.0, 2.2, 2.0); fleche(4.1, 2.0, 4.6, 2.0)
    fleche(6.3, 2.3, 6.9, 3.2, "OK", BON); fleche(6.3, 1.7, 6.9, 0.8, "KO", MAUVAIS)
    fleche(8.3, 1.3, 8.9, 2.75, "OK", BON); fleche(8.8, 0.8, 9.05, 0.8, "KO", MAUVAIS)

    chiffres = [
        (f"{fr(s['moy'])} s", "temps moyen de génération"),
        (f"{fr(s['p95'])} s", f"95e centile · {fr(s['budget'])} % dans le budget"),
        (f"{simple.get('publiée_mauvaise', 0)} → {b.get('publiée_mauvaise', 0)}", "mauvaises réponses publiées\n(vs simple, jugement Haiku)"),
        ("≈ 10 %", "réponses vraiment bonnes :\nla génération reste le point faible"),
    ]
    for i, (gros, petit) in enumerate(chiffres):
        x = 0.06 + i * 0.235
        fig.text(x + 0.1, 0.2, gros, ha="center", fontsize=30, fontweight="bold", color=BLEU if i < 3 else ORANGE)
        fig.text(x + 0.1, 0.1, petit, ha="center", va="center", fontsize=13, color=ENCRE_2, linespacing=1.3)
    sauver(fig, "10_synthese_branche3.png")


if __name__ == "__main__":
    fig_teste(); fig_juges(); fig_qualite(); fig_temps(); fig_compromis()
    fig_tours(); fig_filtre(); fig_temperature(); fig_dimensions(); fig_synthese()
