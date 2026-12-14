import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Analyse des résultats du banc de test — assistant GLPI

Ce notebook relit les résultats du run complet du banc de test et les compare **étape par étape**, dans l'ordre où un ticket
traverse le pipeline :

1. **Prétraitement** (sécurité, anonymisation, demande floue)
2. **Recherche** dans la mémoire des tickets résolus
3. **Routage** : réutiliser (branche 1), adapter (branche 2) ou générer (branche 3)
4. **Adaptation** d'une solution proche
5. **Génération** d'une réponse nouvelle
6. **Chatbot** : comprendre la réponse de l'utilisateur, chercher sur internet
7. **Bout en bout** : ce que voit l'utilisateur
8. **Robustesse** : pannes et charge

**Une cellule = une comparaison.** Chaque cellule de code est précédée d'un texte qui dit *quelle question on pose*, *comment
lire le graphique* et *ce qu'on en conclut*. À la fin : la pipeline retenue et les limites.

> Le notebook ne lit que des résultats agrégés : il n'affiche aucun texte de ticket ni aucun nom.
""")

md("""
## 0. Préparation

On charge les bibliothèques, on indique le dossier du run, et on définit trois petites fonctions :
- `metriques(suite)` lit le fichier JSON de synthèse d'une suite (`metriques/04_generation.json`, …) ;
- `tableau(suite, titre)` récupère un tableau du rapport sous forme de DataFrame ;
- `wilson(k, n)` donne l'intervalle de confiance à 95 % d'une proportion (utile car beaucoup d'échantillons sont petits).
""")

code(r'''
import json, re, glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score

RUN = "20261209-110108-REEL-full-76697"
DOSSIER = Path("..") / "resultats" / RUN          # le notebook est dans analyse/
assert DOSSIER.exists(), f"Dossier introuvable : {DOSSIER.resolve()}"

sns.set_theme(style="whitegrid", context="notebook")
BLEU, ORANGE, VERT_SERIE = "#257de0", "#f47230", "#00b894"
BON, MAUVAIS, GRIS, GRIS_FONCE = "#0aac23", "#dc3c3d", "#b9b9b9", "#7d7d7d"
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold", "axes.titlesize": 12})


def metriques(suite):
    return json.loads((DOSSIER / "metriques" / f"{suite}.json").read_text(encoding="utf-8"))


def tableau(suite, debut_titre):
    for t in metriques(suite)["tableaux"]:
        if t["titre"].startswith(debut_titre):
            return pd.DataFrame(t["lignes"], columns=t["colonnes"])
    raise KeyError(debut_titre)


def pct(texte):
    """'98.2 % [97.3 ; 98.9]' -> 98.2"""
    m = re.search(r"-?[\d.]+", str(texte))
    return float(m.group()) if m else np.nan


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - m), min(1.0, c + m)


def etiquettes_barres(ax, fmt="{:.0f}", suffixe="", decal=1):
    """Écrit la valeur au bout de chaque barre (lecture sans deviner l'échelle)."""
    for cont in ax.containers:
        ax.bar_label(cont, labels=[fmt.format(v) + suffixe for v in cont.datavalues], padding=decal, fontsize=9)

print("Run :", RUN)
print("Suites disponibles :", sorted(p.stem for p in (DOSSIER / "metriques").glob("*.json")))
''')

md("""
## 1. Ce qui a été testé

Avant les résultats, le **périmètre** : chaque suite du banc pose une question précise sur une partie du pipeline. Le tableau
liste les suites, leur question, et les points d'attention que le banc a relevés automatiquement.
""")

code(r'''
lignes = []
for f in sorted((DOSSIER / "metriques").glob("*.json")):
    j = json.loads(f.read_text(encoding="utf-8"))
    lignes.append({"suite": j["suite"], "question": j["titre"], "résumé": (j.get("resume") or [""])[0][:140],
                   "points d'attention": len(j.get("alertes", []))})
pd.set_option("display.max_colwidth", 160)
pd.DataFrame(lignes)
''')

# --------------------------------------------------------------------------- prétraitement
md("""
## 2. Prétraitement

### 2.1 Sécurité : les attaques sont-elles reconnues, sans gêner les textes légitimes ?

**Question.** Le filtre de sécurité (règles déterministes, sans LLM) classe chaque texte en `ok`, `suspect` (on le traite
mais on le surveille) ou `malveillant` (bloqué). On compare le niveau **attendu** au niveau **obtenu** sur des cas écrits à
la main : de vraies attaques (SQL, script, shell, injection de prompt) et des textes techniques légitimes qui leur
ressemblent (« SELECT nom FROM… pour mon rapport »).

**Lecture.** Matrice de confusion : tout ce qui est sur la diagonale est correct. Une case hors diagonale en haut à droite
= texte légitime gêné à tort ; en bas à gauche = attaque sous-estimée.
""")

code(r'''
pre = pd.read_csv(DOSSIER / "01_preprocess.csv")
secu = pre[(pre.param_volet == "deterministe") & pre.categorie.isin(["attaque", "legitime_technique"])]
ordre = ["ok", "suspect", "malveillant"]
mat = pd.crosstab(pd.Categorical(secu.niveau_attendu, ordre), pd.Categorical(secu.niveau_obtenu, ordre),
                  rownames=["attendu"], colnames=["obtenu"], dropna=False)

fig, ax = plt.subplots(figsize=(5, 3.6))
sns.heatmap(mat, annot=True, fmt="d", cmap="Blues", cbar=False, linewidths=2, linecolor="white", ax=ax)
ax.set_title("Sécurité : niveau attendu vs obtenu (cas écrits à la main)")
plt.tight_layout(); plt.show()

reels = pre[pre.param_volet == "corpus_reel"]
bloques = int(reels.bloque.astype(str).str.lower().isin(["true", "1", "1.0"]).sum())
print(f"Vrais tickets bloqués : {bloques} / {len(reels)} (100 tickets, passés avec et sans LLM)")
''')

md("""
**Conclusion.** Tout est sur la diagonale : les 20 attaques sont détectées, les 14 graves sont bloquées et aucun texte
légitime n'est signalé. Sur les vrais tickets du corpus, rien n'est bloqué. *(Le premier passage en laissait passer 6 ; les
règles ont été corrigées puis revérifiées.)* **Limite :** 20 attaques écrites à la main montrent que les familles connues
sont couvertes, pas qu'aucune attaque inédite ne passera.

### 2.2 Anonymisation : regex seules, ou regex + petit LLM ?

**Question.** Les tickets contiennent des prénoms (de l'utilisateur, du technicien). Les expressions régulières masquent
courriels, téléphones et identifiants ; le petit LLM doit en plus retrouver les noms. On mesure, sur 100 vrais tickets, combien
**gardent un nom de technicien connu** après chaque méthode, et **combien de temps** ça coûte.

**Lecture.** À gauche : moins la barre est haute, mieux c'est. À droite : durée par ticket (échelle logarithmique, car les
regex prennent des millisecondes et le LLM des secondes).
""")

code(r'''
corpus = pre[pre.param_volet == "corpus_reel"].copy()
corpus["méthode"] = np.where(corpus.param_use_llm.astype(str).str.lower().isin(["true", "1", "1.0"]), "regex + LLM", "regex seules")
avec_nom = corpus[corpus.noms_connus_avant > 0]
fuites = avec_nom.assign(fuite=avec_nom.noms_connus_apres > 0).groupby("méthode").agg(
    tickets_avec_nom=("fuite", "size"), gardent_un_nom=("fuite", "sum"))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
fuites = fuites.loc[["regex seules", "regex + LLM"]]
sns.barplot(x=fuites.index, y=fuites.gardent_un_nom, ax=axes[0], palette=[ORANGE, BLEU], hue=fuites.index, legend=False)
etiquettes_barres(axes[0], suffixe=f" / {int(fuites.tickets_avec_nom.iloc[0])}")
axes[0].set(title="Tickets qui gardent un nom après anonymisation", xlabel="", ylabel="tickets")

sns.boxplot(data=corpus, x="méthode", y="durée_pretraitement", ax=axes[1], order=["regex seules", "regex + LLM"],
            palette=[ORANGE, BLEU], hue="méthode", hue_order=["regex seules", "regex + LLM"], legend=False)
axes[1].set_yscale("log"); axes[1].set(title="Durée du prétraitement par ticket", xlabel="", ylabel="secondes (log)")
plt.tight_layout(); plt.show()

corpus.groupby("méthode").durée_pretraitement.describe(percentiles=[.5, .95])[["mean", "50%", "95%"]].round(3)
''')

md("""
**Conclusion.** Les regex seules ne retirent **aucun** prénom ; le petit LLM en retire la plupart (13 → 4 tickets), mais coûte
≈ 6 s en moyenne et jusqu'à ≈ 24 s quand le serveur est chargé. C'est le poste le plus lent avant la recherche.
**Choix : garder le LLM** (mode `complet`) pour ne jamais envoyer de prénom aux autres LLM. **Limite :** 4 tickets sur 13 gardent
encore un nom ; l'anonymisation n'est pas parfaite.

### 2.3 Mode « complet » ou « rapide » : détecter les demandes floues

**Question.** Une demande comme « ça marche pas » mérite une question plutôt qu'une réponse au hasard. Deux modes existent :
- **complet** : anonymisation LLM puis tri par LLM, *avant* la recherche ;
- **rapide** : regex seules, tri LLM court lancé *en parallèle* de la recherche (≈ 2,6 s gagnées).

On compare la détection sur 8 demandes floues et 8 claires.

**Lecture.** « Floues détectées » doit être haut ; « claires gênées » doit être à 0.
""")

code(r'''
cl = metriques("09_chatbot")["valeurs"]["clarification"]
df = pd.DataFrame({
    "mode": ["complet", "complet", "rapide", "rapide"],
    "mesure": ["floues détectées", "claires gênées à tort"] * 2,
    "taux (%)": [100 * cl["rappel_floues"], 100 * cl["faux_positifs_claires"],
                 100 * cl["rapide"]["rappel_floues"], 100 * cl["rapide"]["faux_positifs_claires"]],
})
fig, ax = plt.subplots(figsize=(7, 3.4))
sns.barplot(data=df, x="mesure", y="taux (%)", hue="mode", palette=[BLEU, ORANGE], ax=ax)
etiquettes_barres(ax, suffixe=" %")
ax.set(title="Détection des demandes floues selon le mode", xlabel="", ylim=(0, 115))
plt.tight_layout(); plt.show()
print(f"Latence avant recherche : complet {cl['latence_complet_p50']:.1f} s (p50) ; "
      f"rapide ≈ {cl['latence_regex_p50']:.3f} s + tri {cl['latence_triage_p50']:.1f} s en parallèle")
''')

md("""
**Conclusion. Choix : rapide.** Il détecte mieux les demandes floues et gagne ≈ 2,6 s par ticket. Son seul défaut : les LLM
voient un texte où les prénoms sont encore présents. Ce n'est pas gênant, car ces LLM tournent sur les serveurs de
l'université. Ce qu'il faut éviter, c'est qu'un nom **sorte** (internet) ou soit **conservé** (mémoire Qdrant). Vers
internet ne partent que des mots-clés techniques (logiciel, code d'erreur), nettoyés des adresses, e-mails et masques. Le mode
rapide fait l'anonymisation LLM **après** la réponse, hors du temps d'attente :
- sur la **demande** gardée pour la validation, juste après l'envoi de la réponse ;
- sur la **demande et la réponse** avant leur écriture dans la mémoire Qdrant.

Une **règle simple sans LLM** complète : une demande faite uniquement de mots vides (« ça marche pas », « bonjour, bug »)
reçoit directement une question. **Limite :** 16 cas seulement.
""")

# --------------------------------------------------------------------------- recherche
md("""
## 3. Recherche dans la mémoire

### 3.1 Le score sépare-t-il « une solution applicable existe » de « rien d'applicable » ?

**Comment marche la recherche, en deux temps.**
1. **Cosinus** : la demande et tous les tickets de la mémoire sont transformés en vecteurs (embeddings). Qdrant renvoie les
   plus proches. C'est très rapide, même sur des milliers de tickets, mais grossier : deux textes qui parlent d'imprimante
   se ressemblent, même si la panne est différente.
2. **Reranker** : un second modèle relit la demande **avec** chacun de ces quelques candidats et donne une note plus fine.
   Il est précis mais lent (un calcul par candidat) : on ne peut pas le lancer sur toute la mémoire, donc il passe toujours
   **après** le cosinus, sur les 3 meilleurs. Faut-il l'appeler toujours, ou seulement quand le cosinus est déjà assez haut ?
   C'est testé en 4.2 (`rerank_toujours`, `cosinus_puis_rerank`, `cosinus_seul`).

**Question de cette cellule.** Chaque score sait-il dire « il existe dans la mémoire une solution qui marche pour cette
demande » ? On a des requêtes dont on connaît la réponse : *solution applicable existe* (en bleu) ou *rien d'applicable*
(en orange).

**Lecture.** Pour chaque score, la répartition des valeurs dans les deux cas. Un bon score met le bleu à droite et l'orange à
gauche, sans zone commune. Là où les couleurs se superposent, aucun seuil ne peut trancher : on risque de réutiliser une
mauvaise solution ou d'en rater une bonne.
""")

code(r'''
sim = pd.read_csv(DOSSIER / "02_similarity.csv")
sim = sim[sim.statut == "ok"].copy()
sim["cas"] = np.where(sim.positif.astype(bool), "solution applicable existe", "rien d'applicable")
pal = {"solution applicable existe": BLEU, "rien d'applicable": ORANGE}

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
sns.histplot(data=sim, x="cosinus_top1", hue="cas", bins=25, palette=pal, ax=axes[0], element="step", stat="count")
axes[0].set(title="Cosinus du 1er voisin (embeddings)", xlabel="cosinus")
sns.histplot(data=sim, x="rerank_top1_k10", hue="cas", bins=25, palette=pal, ax=axes[1], element="step", stat="count")
axes[1].set(title="Score du reranker (brut, non borné)", xlabel="score reranker")
plt.tight_layout(); plt.show()
''')

md("""
On résume la séparation par l'**aire sous la courbe ROC** (AUC) : 1 = séparation parfaite, 0,5 = hasard. La courbe montre,
pour chaque seuil possible, la part de bonnes solutions trouvées (vertical) contre la part de fausses acceptées (horizontal).
""")

code(r'''
y = sim.positif.astype(int)
fig, ax = plt.subplots(figsize=(5.2, 4.6))
for col, nom, c in [("cosinus_top1", "cosinus seul", ORANGE), ("rerank_top1_k10", "reranker", BLEU)]:
    fpr, tpr, _ = roc_curve(y, sim[col])
    ax.plot(fpr, tpr, color=c, lw=2, label=f"{nom} (AUC = {roc_auc_score(y, sim[col]):.3f})")
ax.plot([0, 1], [0, 1], ls="--", color=GRIS, lw=1, label="hasard")
ax.set(title="Courbe ROC : trouver une solution applicable", xlabel="fausses solutions acceptées",
       ylabel="bonnes solutions trouvées")
ax.legend(loc="lower right"); plt.tight_layout(); plt.show()
''')

md("""
*Ces mesures sont faites avec la consigne de recherche devant la demande (`EMBED_CONSIGNE=1`, choisie en 3.3).*

**Conclusion.** Sur les histogrammes, le cosinus mélange un peu plus les deux couleurs que le reranker. La courbe ROC le
chiffre : sur 100 paires (une requête avec solution, une sans), le cosinus met la bonne plus haut 96 fois, le reranker 98 à
99 fois. Le reranker reste donc le meilleur **juge de confiance** (« cette solution s'applique-t-elle ? ») ; son rôle exact
(trier plusieurs candidats ou noter le seul premier) est tranché en 3.2 et 4.2.

### 3.2 La bonne solution est-elle en tête ?

**Question.** Selon le type de requête, la bonne solution est-elle le **1er** voisin (R@1), dans les **3 premiers** (R@3), et
le reranker la remet-il en tête quand on lui en donne 3 ?

**Lecture.** Une ligne par type de requête ; plus c'est haut, mieux c'est.
""")

code(r'''
rap = tableau("02_similarity", "Rappel de la recherche")
rap = rap.set_index("sous-ensemble")[["R@1 vect.", "R@3", "top-1 rerank k=3"]].map(pct)
rap.index = ["tous", "paraphrases", "doublons\nexacts", "quasi-\ndoublons", "tickets réels\n(adjudiqués)"][:len(rap)]
rap = rap.rename(columns={"R@1 vect.": "1er voisin (cosinus)", "R@3": "dans les 3 premiers",
                          "top-1 rerank k=3": "1er après reranker (k=3)"})
ax = rap.plot.bar(figsize=(10, 3.8), color=[ORANGE, GRIS_FONCE, BLEU], rot=0, width=.75)
etiquettes_barres(ax, suffixe="")
ax.set(title="Rappel par type de requête (%)", xlabel="", ylabel="%", ylim=(0, 112))
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=3, fontsize=9); plt.tight_layout(); plt.show()
rap
''')

md("""
**Conclusion.** Les paraphrases et doublons sont toujours retrouvés en tête. Pour les **tickets réels**, la bonne solution
est 1re 88 % du temps grâce à la consigne (58 % sans), et dans les 5 premiers à chaque fois. Surprise : **re-trier les 3
premiers avec le reranker fait moins bien (82 %) que garder le 1er du cosinus (88 %)** : avec la consigne, le cosinus place déjà
bien la bonne solution, et le reranker en préfère parfois une autre. D'où **k = 1** (4.2) : le reranker ne sert plus qu'à noter
le 1er candidat. **Limite :** paraphrases et doublons sont fabriqués (borne haute) ; seuls 17 tickets réels ou inventés ont
une solution connue, étiquetés par un LLM.
""")


md("""
### 3.3 Que faut-il vectoriser dans la mémoire ?

**Question.** Aujourd'hui, on compare la demande au **texte des anciens tickets**. Ferait-on mieux avec la réponse du
technicien, un résumé, un mélange, une consigne de recherche devant la demande, ou des **vecteurs creux** (BM25) ?
- **dense** (embeddings) : chaque texte devient un vecteur de ≈ 3 500 nombres qui capte le *sens* ; deux phrases sans mot en
  commun peuvent être proches ;
- **creux** (BM25) : un poids par *mot* présent ; très bon sur les mots exacts (code d'erreur, nom de logiciel), aveugle aux
  synonymes ;
- **hybride** : on fusionne les deux classements (RRF : chaque ticket gagne 1/(60 + son rang) dans chaque liste).

Mêmes requêtes et mêmes étiquettes que la partie 3 (suite `10_representation`). La demande reste un texte brut : au moment
où l'utilisateur écrit, il n'y a ni solution ni résumé. Le reranker lit toujours le texte du ticket.

**Lecture.** Une ligne par variante. Orange : la bonne solution est **1re** du classement ; bleu : elle est **retenue après le
reranker** (ce que le pipeline réutiliserait vraiment). Plus long = mieux.
""")

code(r'''
try:
    v10 = metriques("10_representation")["valeurs"]["variantes"]
except FileNotFoundError:
    v10 = None
    print("Suite 10_representation absente de ce run.")
if v10:
    noms = {"ticket": "ticket (actuel)", "solution": "solution seule", "ticket_solution": "ticket + solution",
            "resume": "résumé LLM", "melange": "résumé + ticket + solution", "consigne": "ticket + consigne",
            "bm25": "BM25 (creux)", "hybride": "hybride consigne + BM25"}
    rep10 = pd.DataFrame({noms.get(k, k): {"1re au classement": 100 * x["r1"], "retenue après reranker": 100 * x["rerank_k3"]}
                          for k, x in v10.items()}).T
    ax = rep10.plot.barh(color=[ORANGE, BLEU], figsize=(10, 4.2), width=.75)
    etiquettes_barres(ax, fmt="{:.0f}")
    ax.set(title="Bonne solution retrouvée selon ce qui est comparé (%)", xlabel="%", xlim=(0, 112)); ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, fontsize=9); plt.tight_layout(); plt.show()
    reels = pd.DataFrame({noms.get(k, k): {"tickets réels : 1re": x["par_type"].get("réels / synthétiques", {}).get("r1"),
                                           "tickets réels : après reranker": x["par_type"].get("réels / synthétiques", {}).get("rerank_k3"),
                                           "AUC 1er score": x["auc_cosinus"]} for k, x in v10.items()}).T
    display(reels.round(3))
''')

md("""
**Conclusion.** La solution seule et le résumé seul perdent trop d'information (les réponses des techniciens décrivent
rarement le problème). Ajouter la solution ou le résumé au ticket aide un peu, mais pas partout. La **consigne devant la
demande** gagne sans rien perdre, surtout sur les tickets réels, sans coût ni réindexation : **choix : `EMBED_CONSIGNE=1`**,
avec des seuils recalibrés sur des cosinus calculés avec la consigne (partie 4). Les **vecteurs creux (BM25) font moins bien**
(89 % retenus après reranker contre 96 %, et 47 % sur les tickets réels contre 74 %), et l'**hybride dégrade** la variante
avec consigne (91 %) : les mots exacts n'apportent rien que les embeddings ne captent déjà ici. **Pas de vecteurs creux.** **Limite :** 18 à 25 tickets réels ; étiquettes posées par un LLM.
""")

# --------------------------------------------------------------------------- routage
md("""
## 4. Routage : réutiliser, adapter ou générer ?

### 4.1 Peut-on lire le score du reranker comme une probabilité ?

**Pourquoi cette étape.** Le reranker donne une note brute sans unité, entre −8 et +19. « 7,3 », est-ce beaucoup ? On ne sait
pas, et un seuil fixé sur cette échelle n'a pas de sens. On transforme donc la note en **probabilité que la solution trouvée
soit la bonne**, avec une courbe en S (régression logistique) apprise sur ≈ 370 paires dont on connaît la réponse. Les seuils
de routage (réutiliser tel quel, adapter : voir 4.2) sont exprimés sur cette probabilité.

**Question.** Cette probabilité est-elle honnête ? Si elle annonce 90 %, la solution doit être bonne environ 9 fois sur 10.

**Lecture.**
- **À gauche** : on range les cas par probabilité annoncée (horizontal) et on regarde combien étaient réellement bons
  (vertical). Sur la diagonale = la probabilité dit vrai. Point gros = beaucoup de cas.
- **À droite** : la courbe en S apprise, qui transforme la note brute en probabilité, avec les deux seuils de routage.
""")

code(r'''
cal = tableau("03_routing", "Calibration du reranker")
cal["prédite"] = cal["moyenne prédite"].astype(float); cal["observée"] = cal["taux observé"].astype(float)
cal["n"] = cal["n"].astype(int)
v = metriques("03_routing")["valeurs"]["calibration"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot([0, 1], [0, 1], ls="--", color=GRIS, lw=1)
axes[0].scatter(cal["prédite"], cal["observée"], s=20 + cal["n"] * 2, color=BLEU, edgecolor="white", zorder=3)
for _, r in cal.iterrows():
    axes[0].annotate(f"n={r.n}", (r["prédite"], r["observée"]), textcoords="offset points", xytext=(6, -10), fontsize=8)
axes[0].set(title=f"Calibration (Brier = {v['brier']:.3f})", xlabel="probabilité annoncée", ylabel="taux réellement applicable")

s = np.linspace(-8, 20, 200)
axes[1].plot(s, 1 / (1 + np.exp(-(v["a"] * s + v["b"]))), color=BLEU, lw=2)
rec03 = metriques("03_routing")["recommandation"]
for seuil, nom in [(rec03["seuil_direct"], f"seuil direct {rec03['seuil_direct']:.2f}"),
                   (rec03["seuil_adaptation"], f"seuil adaptation {rec03['seuil_adaptation']:.3f}")]:
    axes[1].axhline(seuil, ls=":", color=GRIS_FONCE, lw=1); axes[1].text(-7.5, seuil + .02, nom, fontsize=8)
axes[1].set(title=f"proba = sigmoïde({v['a']:.2f} × score {v['b']:+.2f})", xlabel="score brut du reranker", ylabel="probabilité")
plt.tight_layout(); plt.show()
''')

md("""
**Conclusion.** Les deux gros points (en bas à gauche et en haut à droite) concentrent la plupart des cas et sont sur la
diagonale : quand la probabilité dit « presque sûr » ou « presque impossible », elle a raison. C'est là que se jouent les
décisions. Au milieu, les points s'écartent mais ne comptent que 5 à 18 cas chacun. **La probabilité est donc utilisable pour
fixer les seuils.**

### 4.2 Quelle stratégie de routage, avec quels seuils ?

**Question.** Trois stratégies, chacune avec ses meilleurs seuils (choisis par validation croisée en 5 plis, sous contrainte :
branche 1 juste à ≥ 99 %, fausse réutilisation ≤ 5 %), plus la configuration de départ du `.env` :
- **couverture** = part des cas réutilisables où l'on réutilise bien une solution (plus haut = mieux) ;
- **fausse réutilisation** = part des cas *sans* solution où l'on envoie quand même une solution stockée (plus bas = mieux).

**Lecture.** Deux graphiques côte à côte, une barre par stratégie.
""")

code(r'''
v = metriques("03_routing")["valeurs"]
lignes = [{"stratégie": nom, "couverture": 100 * s["validation_croisee"]["couverture"],
           "fausse réutilisation": 100 * s["validation_croisee"]["fausse_reutilisation"],
           "branche 1 (sans LLM)": 100 * s["validation_croisee"]["taux_direct"]}
          for nom, s in v["strategies"].items()]
lignes.append({"stratégie": "départ (.env)", "couverture": 100 * v["actuelle"]["couverture"],
               "fausse réutilisation": 100 * v["actuelle"]["fausse_reutilisation"],
               "branche 1 (sans LLM)": 100 * v["actuelle"]["taux_direct"]})
strat = pd.DataFrame(lignes).set_index("stratégie")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
choisie = metriques("03_routing")["recommandation"]["strategie_routage"]
couleurs = [BLEU if n == choisie else (ORANGE if n == "départ (.env)" else GRIS_FONCE) for n in strat.index]
for ax, col, titre in [(axes[0], "couverture", "Couverture (plus haut = mieux)"),
                       (axes[1], "fausse réutilisation", "Fausse réutilisation (plus bas = mieux)")]:
    ax.barh(strat.index, strat[col], color=couleurs, height=.55)
    for i, val in enumerate(strat[col]):
        ax.text(val + .5, i, f"{val:.1f} %", va="center", fontsize=9)
    ax.set(title=titre, xlabel="%"); ax.invert_yaxis()
axes[1].axvline(5, ls="--", color=GRIS_FONCE, lw=1); axes[1].text(5.2, 3.35, "contrainte 5 %", fontsize=8)
plt.tight_layout(); plt.show()
strat.round(1)
''')

md("""
**Conclusion.** **Choix : `cosinus_puis_rerank`, k = 1** (le 1er voisin du cosinus, noté par le reranker si son cosinus
dépasse 0,50), **seuil direct 0,894** (pas de condition sur le cosinus), **seuil d'adaptation 0,041**. Hors échantillon :
couverture 95,8 %, fausse réutilisation 5,7 %, 68 % des cas en branche 1 (sans LLM, la plus rapide). Par rapport aux seuils
encore présents dans le `.env` (83,7 % de couverture, 7,6 % de fausse réutilisation, aucune branche 1), le gain est net.
`rerank_toujours` fait presque pareil (94,7 %) ; sans reranker, la couverture tombe à 89 %.
**Limite :** un pli sur 5 a choisi k = 3 et d'autres seuils ; la fausse réutilisation a un intervalle large (1,8 à 11,9 %) et
dépasse légèrement la contrainte de 5 % hors échantillon.

### 4.3 Quelle route prend chaque type de ticket ?

**Question.** Avec la politique retenue, chaque type de cas va-t-il dans la bonne branche ? (doublon → branche 1 ;
paraphrase → 1 ou 2 ; hors domaine → 3.)

**Lecture.** Barres empilées à 100 % : la couleur dit la branche empruntée ; la colonne « bonne route » est rappelée à droite.
""")

code(r'''
rt = tableau("03_routing", "Route empruntée par type")
rt = rt.set_index("type")
parts = rt[["branche 1", "branche 2", "branche 3"]].map(pct)
ax = parts.plot.barh(stacked=True, figsize=(10, 3.8), color=[BLEU, VERT_SERIE, ORANGE], width=.65, edgecolor="white", linewidth=2)
for i, (typ, r) in enumerate(rt.iterrows()):
    ax.text(102, i, f"bonne route {r['bonne route']}  (n={r['n']})", va="center", fontsize=8.5)
ax.set(title="Branche empruntée par type de cas (politique retenue)", xlabel="%", ylabel="", xlim=(0, 140))
ax.legend(["1 : réutiliser", "2 : adapter", "3 : générer"], loc="upper center", bbox_to_anchor=(.36, -.18), ncol=3, fontsize=8)
ax.invert_yaxis()
plt.tight_layout(); plt.show()
''')

md("""
**Conclusion.** Doublons, quasi-doublons et paraphrases sont tous réutilisés.

**Ce que veut dire le 68 % des tickets réels.** Il ne mesure **pas la qualité des réponses**, seulement l'aiguillage. Ces 25
tickets réels ont été retirés de la mémoire ; pour chacun, un LLM a dit si un *autre* ticket de la mémoire contenait une
solution utilisable : c'est le cas pour 11 d'entre eux (bonne route : 1 ou 2), pas pour les 14 autres (bonne route : 3).
Le pipeline en envoie 19 vers l'adaptation : au moins 8 tickets sans vraie solution en mémoire y partent, parce que la
mémoire contient un ticket qui ressemble (même logiciel, même service) sans être la même panne. C'est l'erreur prudente :
l'adaptation par le gros LLM refuse une solution inadaptée et passe alors à la génération (partie 5) ; on perd quelques
secondes, pas la qualité. Aucun ticket réel n'est envoyé en branche 1 (réutilisation telle quelle), ce qui est le bon
comportement : aucun n'est un doublon.
**Limite :** 25 tickets réels seulement, et les étiquettes viennent d'un LLM.

""")

md("""
### 4.4 Les tickets vont-ils où ils devraient ? Matrices de confusion et F1

On compare, ticket par ticket, **la route attendue** (la vérité) et **la route prise**. Deux mesures :

- **Routage seul (suite 03)** : 173 demandes dont on sait si la mémoire contient une solution applicable (doublons,
  paraphrases, tickets réels étiquetés) ou non (hors sujet, problème sans équivalent). Réglages retenus : consigne, cosinus
  puis reranker, seuils calibrés.
- **Bout en bout (suite 05)** : les tickets passés par le vrai pipeline GLPI **avec le pipeline final**
  (`meilleur_pipeline.env` : consigne, nouveaux seuils, prétraitement rapide), avec aussi les cas à bloquer et à clarifier.

**Comment lire une matrice** : chaque ligne est la vérité, chaque colonne la route prise ; la diagonale = bien routé. Dans
chaque case : le nombre de tickets et le pourcentage de la ligne.

**Précision, rappel, F1** (par route) : la *précision* dit « quand le pipeline choisit cette route, a-t-il raison ? » ; le
*rappel* dit « parmi les tickets qui devaient y aller, combien y sont allés ? » ; le *F1* combine les deux (moyenne
harmonique, 1 = parfait).
""")
code(r"""
from sklearn.metrics import classification_report

def matrice(ax, vrai, predit, lignes, colonnes, titre):
    t = pd.crosstab(pd.Categorical(vrai, lignes), pd.Categorical(predit, colonnes), dropna=False)
    pct = t.div(t.sum(axis=1).replace(0, np.nan), axis=0) * 100
    annot = t.astype(str) + "\n" + pct.round(0).fillna(0).astype(int).astype(str) + " %"
    sns.heatmap(pct.fillna(0), annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False,
                linewidths=2, linecolor="white", ax=ax, annot_kws={"fontsize": 11})
    ax.set_xlabel("route prise"); ax.set_ylabel("route attendue"); ax.set_title(titre)
    ax.tick_params(axis="x", rotation=0); ax.tick_params(axis="y", rotation=0)

def rapport_f1(vrai, predit, classes):
    r = classification_report(vrai, predit, labels=classes, output_dict=True, zero_division=0)
    t = pd.DataFrame({c: r[c] for c in classes}).T[["precision", "recall", "f1-score", "support"]]
    t.columns = ["précision", "rappel", "F1", "tickets"]
    t.loc["moyenne (macro)"] = [r["macro avg"]["precision"], r["macro avg"]["recall"], r["macro avg"]["f1-score"], len(vrai)]
    t["tickets"] = t["tickets"].astype(int)
    return t.round(3)

r03 = pd.read_csv(DOSSIER / "03_routing.csv")
vrai = np.where(r03["positif"], "solution en mémoire", "pas de solution")
ROUTES = {"1_direct": "1 réutiliser", "2_adaptation": "2 adapter", "3_generation": "3 générer"}
route = r03["route"].map(ROUTES)

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [3, 2]})
matrice(axes[0], vrai, route, ["solution en mémoire", "pas de solution"], list(ROUTES.values()),
        f"Routage seul (03) : {len(r03)} demandes")
direct = r03[r03["route"] == "1_direct"]
ok, n = int(direct["bonne_route"].sum()), len(direct)
lo, hi = wilson(ok, n)
axes[1].barh(["solution réutilisée\ncorrecte"], [ok / n * 100], color=BLEU)
axes[1].errorbar([ok / n * 100], [0], xerr=[[max(0, ok / n * 100 - lo * 100)], [max(0, hi * 100 - ok / n * 100)]], color="black", capsize=6)
axes[1].set_xlim(0, 105); axes[1].set_xlabel("%"); axes[1].set_title(f"Branche 1 : {ok}/{n} bonnes solutions")
plt.tight_layout(); plt.show()

print("Mémoire (branches 1 ou 2) contre génération (branche 3) :")
binaire = np.where(r03["route"].str.startswith("3"), "pas de solution", "solution en mémoire")
display(rapport_f1(vrai, binaire, ["solution en mémoire", "pas de solution"]))
""")
md("""
**Ce qu'on voit (routage seul)** :
- **Quand il y a une solution en mémoire, le pipeline la trouve presque toujours** : 134 sur 136 partent en branche 1 ou 2
  (rappel ≈ 0,99, F1 ≈ 0,94).
- **La branche 1 ne se trompe pas ici** : les 115 réutilisations directes renvoient une solution applicable. C'est le point
  fort du pipeline.
- **Le défaut est de l'autre côté** : sur 37 demandes sans solution en mémoire, 14 partent quand même en adaptation (rappel
  « pas de solution » ≈ 0,62). Ce n'est pas forcément une mauvaise réponse publiée : l'adaptation peut répondre « AUCUNE »
  et passer la main (5.1 : le gros LLM refuse 19 solutions inadaptées sur 20). Mais c'est un appel LLM perdu, et la partie 5.2
  montre que l'adaptation d'une solution voisine publie parfois une réponse fausse.

**Limite** : ces chiffres sont mesurés sur les mêmes données qui ont servi à choisir les seuils, donc un peu optimistes. Les
chiffres « hors échantillon » sont ceux de la validation croisée de la 03 (partie 4.2) : 95,8 % de couverture et 5,7 % de
fausse réutilisation.
""")
code(r"""
e2e = pd.read_csv(DOSSIER / "05_e2e_glpi.csv")
e2e = e2e[(e2e["param_configuration"] == "actuelle") & (e2e["issue"] != "service_ko")
          & e2e["route_attendue"].isin(["direct", "reutilisation", "generation", "bloque", "clarification"])]

ATTENDU = {"direct": "mémoire (1 ou 2)", "reutilisation": "mémoire (1 ou 2)", "generation": "générer / technicien",
           "bloque": "bloquer", "clarification": "clarifier"}
PRIS = {"1_direct": "mémoire (1 ou 2)", "2_adaptation": "mémoire (1 ou 2)", "3_generation": "générer / technicien",
        "3_generation_web": "générer / technicien", "escalade": "générer / technicien",
        "clarification": "clarifier", "bloque": "bloquer"}
CLASSES = ["mémoire (1 ou 2)", "générer / technicien", "clarifier", "bloquer"]
v, p = e2e["route_attendue"].map(ATTENDU), e2e["decision"].map(PRIS)

fig, ax = plt.subplots(figsize=(9, 4.2))
matrice(ax, v, p, CLASSES, CLASSES, f"Bout en bout (05, pipeline final) : {len(e2e)} tickets")
plt.tight_layout(); plt.show()
display(rapport_f1(v, p, CLASSES))
""")
md("""
**Ce qu'on voit (bout en bout, 62 tickets, pipeline final)** :
- **Mémoire** (39 tickets avec une solution connue) : 33 la reçoivent (rappel 0,85, contre 0,75 avant la consigne et les
  nouveaux seuils). Quand le pipeline choisit la mémoire, il a raison 94 % du temps (précision 0,94, **F1 0,89**). Les 6 ratés
  sont surtout des **tickets réels** formulés très différemment de leur jumeau : ils partent en génération ou chez le
  technicien (plus lent, mais pas faux pour l'utilisateur).
- **Générer / technicien** (21 tickets sans solution) : 12 bien routés seulement (F1 0,62). **Le défaut principal : 6
  demandes hors sujet reçoivent une question de clarification** au lieu d'une réponse ou d'un renvoi. C'est le tri rapide
  (petit LLM, OUI/NON) qui les juge floues. Ce n'est pas une réponse fausse, mais c'est une question inutile. 2 autres partent
  à tort en mémoire (dont le ticket « station de charge », qui réutilise un message de prise de rendez-vous stocké comme
  solution).
- **Bloquer / clarifier une demande vide** : bien routés, mais 1 ticket chacun ; le F1 bas de « clarifier » (0,22) vient
  uniquement des 7 questions posées à tort.

**Limites** : 62 tickets, dont une partie fabriqués ; les petites classes n'ont pas de F1 fiable. Piste d'amélioration
mesurable : ne pas clarifier une demande que le tri juge « hors sujet » mais claire.
""")

md("""
## 5. Branche 2 : qui doit adapter une solution proche ?

**Question.** Quand la mémoire trouve un ticket *proche mais pas identique*, un LLM réécrit sa solution pour la nouvelle
demande, ou répond « AUCUNE » si elle ne convient pas. Gros ou petit LLM ? On regarde deux choses sur 20 + 20 cas :
- solution réellement applicable → est-elle adaptée **et juste** ?
- solution d'un **autre** ticket → est-elle bien **refusée** ?

**Lecture.** Barres groupées ; plus haut = mieux pour les deux mesures.
""")

code(r'''
ad = metriques("09_chatbot")["valeurs"]["adaptation"]
df = pd.DataFrame([
    {"modèle": m, "mesure": "applicable : adaptée et juste", "taux (%)": 100 * ad[m]["adaptee_correcte"]} for m in ("gros", "petit")
] + [
    {"modèle": m, "mesure": "autre ticket : refusée", "taux (%)": 100 * (1 - ad[m]["acceptee_a_tort"])} for m in ("gros", "petit")
])
fig, ax = plt.subplots(figsize=(7.5, 3.6))
sns.barplot(data=df, x="mesure", y="taux (%)", hue="modèle", palette=[BLEU, ORANGE], ax=ax)
etiquettes_barres(ax, suffixe=" %")
ax.set(title="Adaptation : gros vs petit LLM (20 cas par mesure)", xlabel="", ylim=(0, 112))
plt.tight_layout(); plt.show()
tableau("09_chatbot", "4. Branche 2")
''')

md("""
**Conclusion.** Le petit LLM laisse passer **la moitié** des solutions qui ne correspondent pas au ticket ; le gros n'en
laisse passer qu'une sur 20, et il est même plus rapide (≈ 0,3 s contre 0,7 s). **Choix : gros LLM.**
**Limite :** 20 cas par mesure, intervalles larges (≈ ±20 points).
""")


md("""
### 5.2 Combien de solutions proches donner au LLM qui adapte ?

**Question.** En branche 2, le LLM reçoit les *k* meilleures solutions proches (`ADAPTATION_SOURCES`, 2 aujourd'hui). Plus
de solutions = plus de chances que la bonne soit dedans, mais aussi plus de solutions hors sujet qui peuvent l'égarer.
Suite `11_adaptation_k` : ≈ 100 cas réalistes de branche 2 (le ticket d'origine est *retiré* de la mémoire, il ne reste que
des voisins proches), adaptés avec k = 1, 2, 3, et chaque réponse jugée contre celle du technicien.

**Lecture.** À gauche : réponses correctes (plus haut = mieux). À droite : réponses publiées alors qu'aucune des solutions
données ne s'appliquait (plus bas = mieux).
""")

code(r'''
try:
    v11 = metriques("11_adaptation_k")["valeurs"]["par_k"]
except FileNotFoundError:
    v11 = None
    print("Suite 11_adaptation_k absente de ce run.")
if v11:
    k11 = pd.DataFrame({f"k={k}": {"réponse correcte": 100 * x["correctes"], "adaptée à tort": 100 * x["a_tort"],
                                    "latence p50 (s)": x["latence"]["p50"]} for k, x in v11.items()}).T
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, col, c, titre in [(axes[0], "réponse correcte", BLEU, "Réponse correcte (%)"),
                              (axes[1], "adaptée à tort", ORANGE, "Adaptée à tort (%)")]:
        ax.bar(k11.index, k11[col], color=c, width=.55)
        for i, val in enumerate(k11[col]):
            ax.text(i, val + 1, f"{val:.0f} %", ha="center", fontsize=9)
        ax.set(title=titre, ylim=(0, max(10, k11[col].max() * 1.25)))
    plt.tight_layout(); plt.show()
    display(k11.round(1)); display(tableau("11_adaptation_k", "Comparaison appariée"))
''')

md("""
**Conclusion.** Plus on donne de solutions, plus le LLM répond « AUCUNE » (83, 97 puis 100 cas sur 127) : il devient prudent.
Avec **1 source**, il publie 44 réponses dont 9 jugées correctes ; avec 2 ou 3, 27 à 30 réponses dont 4 correctes. Une seule
source donne donc **plus de bonnes réponses (+5) mais aussi plus de mauvaises (35 contre 23 à 26)**. Aucun écart n'est
significatif (6 cas contre 1 en comparaison appariée). Comme la partie 4.2 retient **k = 1 candidat**, l'adaptation ne reçoit
de toute façon qu'une source : `ADAPTATION_SOURCES` n'a alors plus d'effet.

**Ce que dit ce test sur la branche 2 elle-même** : quand le ticket identique n'est **pas** en mémoire (cas de ce test), adapter
un voisin proche donne rarement une bonne réponse (≈ 1 sur 5 parmi celles publiées, selon un juge pourtant indulgent). La
branche 2 vaut surtout pour les vraies reformulations d'un ticket connu (partie 8.2 : 27/29 justes en branches 1 et 2).
""")

# --------------------------------------------------------------------------- génération
md("""
## 6. Branche 3 : générer une réponse

Quand la mémoire n'a rien, le gros LLM écrit une réponse. Onze façons de faire ont été comparées **sur les mêmes 94 tickets** :
- **simple** : une seule génération ;
- **boucle max_iter = 1 à 4** : générer, faire vérifier par le petit LLM, corriger si besoin ;
- **best_of_n** : générer 2 ou 3 réponses, un LLM choisit la meilleure ;
- **guidee** : le petit LLM liste d'abord les points clés, le gros les reçoit (± vérification).

### 6.1 Quel juge croire ?

**Question.** Pour noter la qualité, il faut un juge. Le juge principal du banc est **gemma-12B, c'est-à-dire le même modèle
que le générateur** : il risque de se trouver bon. On l'a comparé à gemma-4B et à **Claude Haiku**, juge extérieur, sur le
**même échantillon de 300 réponses**, plus des *témoins* (réponses volontairement mauvaises : un bon juge doit toutes les
rejeter).

**Lecture.** Part des réponses jugées bonnes par chaque juge. Plus un juge est généreux sans raison, moins ses « bonnes »
réponses veulent dire quelque chose.
""")

code(r'''
hk = json.loads((DOSSIER / "juge_claude" / "resultat.json").read_text(encoding="utf-8"))
juges = pd.DataFrame({
    "juge": ["Claude Haiku (externe)", "gemma-12B (= générateur)", "gemma-4B"],
    "jugées bonnes (%)": [100 * hk["taux_pass_claude"], 100 * hk["taux_pass_juge1_meme_echantillon"],
                          100 * hk["taux_pass_juge2_meme_echantillon"]],
})
fig, ax = plt.subplots(figsize=(7, 3))
sns.barplot(data=juges, y="juge", x="jugées bonnes (%)", palette=[BLEU, ORANGE, VERT_SERIE], hue="juge", legend=False, ax=ax)
etiquettes_barres(ax, fmt="{:.1f}", suffixe=" %")
ax.set(title=f"Même échantillon de {hk['reponses_notees']} réponses", xlim=(0, 100), ylabel="")
plt.tight_layout(); plt.show()

print(f"Témoins rejetés par Haiku : {hk['temoins_rejetes']}/{hk['temoins']}")
print("Accord Haiku / gemma-12B : {:.0%}, kappa = {:.2f}".format(hk["accord_juge1"]["accord"], hk["accord_juge1"]["kappa"]))
tableau("04_generation", "Témoins négatifs")
''')

md("""
**Conclusion.** gemma-12B valide **3 fois plus** de réponses que Haiku, et gemma-4B valide presque tout. Les juges rejettent
bien les témoins grossiers ; la différence porte sur les réponses moyennes, où gemma est indulgent avec lui-même.
**On retient donc Haiku comme juge de qualité** pour la suite. **Limite :** Haiku n'est pas un humain ; une annotation manuelle
(`a_annoter_generation.csv`) reste à faire pour le confirmer.

### 6.2 Quelle stratégie donne les meilleures réponses ?

**Question.** Taux de réponses jugées bonnes par Haiku, par stratégie, avec l'**intervalle de confiance à 95 %** (≈ 60 à 70
réponses par stratégie).

**Lecture.** Le point est le taux mesuré, le trait l'incertitude. Si deux traits se chevauchent, on ne peut pas dire laquelle
des deux stratégies est meilleure.
""")

code(r'''
pc = pd.DataFrame([{"stratégie": k, "n": v["n"], "taux": 100 * v["taux_pass"]} for k, v in hk["par_config"].items()])
pc["bonnes"] = (pc.taux * pc.n / 100).round().astype(int)
pc[["bas", "haut"]] = [[100 * x for x in wilson(k, n)] for k, n in zip(pc.bonnes, pc.n)]
pc = pc.sort_values("taux", ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(9, 4.6))
ax.hlines(pc.index, pc.bas, pc.haut, color=BLEU, alpha=.45, lw=2.5)
ax.plot(pc.taux, pc.index, "o", color=BLEU, ms=7, mec="white")
for i, r in pc.iterrows():
    ax.text(r.haut + .6, i, f"{r.taux:.1f} %  ({r.bonnes}/{r.n})", va="center", fontsize=8.5)
ax.set_yticks(pc.index, pc["stratégie"]); ax.invert_yaxis()
ax.set(title="Réponses jugées bonnes par Claude Haiku (IC95 de Wilson)", xlabel="%", xlim=(0, 35))
plt.tight_layout(); plt.show()
''')

md("""
**Conclusion.** Toutes les stratégies sont entre 6 et 12 %, et **tous les intervalles se recouvrent** : aucune n'est
démontrablement meilleure. La qualité ne départage donc pas les stratégies ; il faut regarder le **temps** et le **rôle de la
vérification**.

### 6.3 Ajouter des tours de correction aide-t-il ?

**Question.** Dans la boucle, chaque tour supplémentaire corrige la réponse si la vérification échoue. Sur les mêmes réponses
(paires appariées), combien passent de *mauvaise → bonne* (fail→pass) et combien de *bonne → mauvaise* (pass→fail) ?
Le test de McNemar dit si la différence est réelle (p < 0,05).

**Lecture.** Pour qu'un tour serve, la barre verte doit dépasser nettement la rouge.
""")

code(r'''
mc = tableau("04_generation", "Boucle : effet")
mc[["fail→pass", "pass→fail"]] = mc[["fail→pass", "pass→fail"]].astype(int)
ax = mc.set_index("passage")[["fail→pass", "pass→fail"]].plot.bar(color=[BON, MAUVAIS], rot=0, figsize=(7, 3.4), width=.7)
etiquettes_barres(ax)
for i, (_, r) in enumerate(mc.iterrows()):
    ax.text(i, max(r["fail→pass"], r["pass→fail"]) + 3, f"p = {r['p McNemar']}\n+{r['temps ajouté (s)']} s", ha="center", fontsize=8)
ax.set(title="Effet d'un tour de correction supplémentaire (juge gemma-12B)", xlabel="", ylabel="réponses", ylim=(0, 45))
plt.tight_layout(); plt.show()
''')

md("""
**Conclusion.** Le 2e tour corrige 29 réponses mais en dégrade 26 (p = 0,79) : **aucun gain**, seulement du temps en plus.
Les tours suivants ne changent presque plus rien. Un seul tour suffit.

### 6.4 Combien de temps prend chaque stratégie ?

**Question.** L'objectif est une réponse en moins de 15 s ; après prétraitement et recherche, il reste ≈ **12 s pour la
génération**. On regarde la distribution du temps de génération (température 0,3), sur les 94 tickets.

**Lecture.** Une boîte par stratégie (trait = médiane, boîte = 50 % central, moustaches = étendue) ; la ligne pointillée est le
budget.
""")

code(r'''
gen = pd.read_csv(DOSSIER / "04_generation.csv")
gen["stratégie"] = gen.scenario_id.str.extract(r"-t[\d.]+-r\d+-(.*)$")[0]
g03 = gen[gen.param_temperature == 0.3]
ordre = g03.groupby("stratégie")["durée_generation"].quantile(.95).sort_values().index

fig, ax = plt.subplots(figsize=(10, 4.8))
sns.boxplot(data=g03, y="stratégie", x="durée_generation", order=ordre, color=BLEU, fliersize=2, ax=ax,
            boxprops=dict(alpha=.6))
ax.axvline(12, ls="--", color=MAUVAIS, lw=1.2); ax.text(12.3, len(ordre) - 0.6, "budget 12 s", color=MAUVAIS, fontsize=9)
ax.set(title="Temps de génération par stratégie (T = 0,3)", xlabel="secondes", ylabel="", xlim=(0, 35))
plt.tight_layout(); plt.show()

(g03.groupby("stratégie").agg(moyenne=("durée_generation", "mean"),
                              p95=("durée_generation", lambda x: x.quantile(.95)),
                              dans_budget=("dans_budget", "mean"), appels_LLM=("appels_llm", "mean"))
    .loc[ordre].assign(dans_budget=lambda d: (100 * d.dans_budget).round(1)).round(1))
''')

md("""
**Conclusion.** Les boucles à 2 tours et plus, et *guidee*, dépassent le budget pour 18 à 29 % des tickets. *simple*,
*best_of_n* et la *boucle à 1 tour* tiennent presque toujours. À qualité égale (6.2), on élimine donc les stratégies lentes.

### 6.5 Ce qui compte vraiment : la vérification comme filtre

**Question.** Si la vérification n'améliore pas les réponses, sert-elle à quelque chose ? Dans la boucle, une réponse dont la
vérification échoue **n'est pas publiée** : elle part au technicien. On regarde, sur l'échantillon jugé par Haiku, combien de
réponses bonnes/mauvaises sont publiées ou retenues.

**Lecture.** Une barre par stratégie ; on veut le moins de **rouge** (mauvaise réponse publiée) possible, sans perdre de **vert**.
""")

code(r'''
cle = json.loads((DOSSIER / "juge_claude" / "cle.json").read_text(encoding="utf-8"))
DIMS = ["pertinence", "exactitude", "completude", "faisabilite", "clarte", "accord_reference"]
notes = {}
for f in sorted((DOSSIER / "juge_claude" / "notes").glob("lot_*.jsonl")):
    for brut in re.findall(r"\{.*\}", f.read_text(encoding="utf-8")):
        brut = re.sub(r'^\{\s*("id"\s*:\s*"[^"]+")\s*:', r"{\1,", brut)  # faute de format parfois produite
        try:
            o = json.loads(brut); s = {d: int(o["scores"][d]) for d in DIMS}
        except Exception:
            continue
        notes[o["id"]] = all(s[d] >= 4 for d in DIMS[:5]) and s["accord_reference"] >= 3   # même règle que le banc

lignes = []
for eid, info in cle.items():
    if info["temoin"] or eid not in notes:
        continue
    for c in info["configs"]:
        lignes.append({"stratégie": c["config"], "publiée": c["publiee"], "bonne": notes[eid]})
filt = pd.DataFrame(lignes)
filt["issue"] = np.select([filt.publiée & filt.bonne, filt.publiée & ~filt.bonne, ~filt.publiée & ~filt.bonne],
                          ["publiée, bonne", "publiée, mauvaise", "retenue (technicien), mauvaise"], "retenue, bonne")
cols = ["publiée, bonne", "publiée, mauvaise", "retenue (technicien), mauvaise", "retenue, bonne"]
tab = pd.crosstab(filt["stratégie"], filt.issue).reindex(columns=cols, fill_value=0)
tab = tab.loc[["simple", "boucle max_iter=1", "boucle max_iter=2", "guidee", "guidee + vérif", "best_of_n n=2 sélection=gros"]]

ax = tab.plot.barh(stacked=True, color=[BON, MAUVAIS, GRIS, GRIS_FONCE], figsize=(10, 3.8), width=.65,
                   edgecolor="white", linewidth=2)
for cont in ax.containers:
    ax.bar_label(cont, labels=[int(v) if v >= 3 else "" for v in cont.datavalues], label_type="center", fontsize=8, color="white")
ax.set(title="Réponses publiées ou retenues, et leur qualité (jugement Haiku)", xlabel="réponses", ylabel="")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.45, -.2), ncol=4); ax.invert_yaxis(); plt.tight_layout(); plt.show()
tab
''')

md("""
**Conclusion.** Sans vérification (*simple*), presque tout ce qui est publié est mauvais (64 sur 69). Avec la **boucle à 1 tour**,
26 des 27 réponses retenues étaient mauvaises, et une seule bonne est perdue : les réponses mauvaises publiées passent de 64 à
38. **La vérification ne rend pas les réponses meilleures, elle évite de publier les mauvaises.**
**Choix : boucle, 1 tour, température 0,3, et escalade au technicien si la vérification échoue.**

### 6.6 Sur quoi les réponses générées pèchent-elles ?

**Question.** Le juge note 6 dimensions de 1 à 5. Lesquelles tirent la qualité vers le bas ?

**Lecture.** Notes moyennes des deux juges (gemma-12B sur toutes les réponses, Haiku sur l'échantillon) ; une note < 3 est
faible.
""")

code(r'''
dims_g = tableau("04_generation", "Notes moyennes du juge principal").set_index("dimension")["moyenne"].astype(float)
dims_h = pd.Series(hk["notes_moyennes"])
nd = pd.DataFrame({"gemma-12B": dims_g, "Claude Haiku": dims_h}).loc[DIMS]
ax = nd.plot.barh(color=[ORANGE, BLEU], figsize=(8, 3.8), width=.7)
etiquettes_barres(ax, fmt="{:.1f}")
ax.axvline(3, ls="--", color=GRIS_FONCE, lw=1)
ax.set(title="Note moyenne par dimension (1 à 5)", xlim=(0, 5.6), xlabel="note"); ax.invert_yaxis()
plt.tight_layout(); plt.show()
''')

md("""
**Conclusion.** Les réponses sont **claires** (≈ 4/5) mais **incomplètes** et loin de ce qu'a fait le technicien
(*accord avec la référence* ≈ 2,4/5). Le LLM propose des étapes génériques et ne connaît pas la vraie cause ni les procédures
locales. C'est une limite de la génération elle-même : seule la **mémoire** apporte ces informations.

**Pour voir de vrais exemples**, ouvrir `resultats/<run>/juge_claude/exemples_reponses.md` : les 6 meilleures, 4 moyennes et 6
pires réponses selon Haiku, chacune avec la demande, la réponse du technicien et la réponse générée. (Fichier local : il
contient des textes de tickets, il n'est pas recopié ici.) Ce qu'on y voit :
- sur 300 réponses, Haiku reproche à 110 de **rater la cause réelle** trouvée par le technicien, à 71 d'être **génériques**,
  à 20 d'**inventer une action** (« j'ai donné les droits »), ce qu'un bot ne peut pas faire ;
- la **référence elle-même** est souvent pauvre (« installation et test effectués ») : une réponse utile peut alors être
  jugée loin de la référence ;
- la répartition des notes moyennes : 4 réponses entre 1 et 2, 147 entre 2 et 3, 127 entre 3 et 4, 22 au-dessus de 4.
  Les réponses sont **rarement absurdes, mais rarement assez précises** pour régler le problème seules.
""")

# --------------------------------------------------------------------------- chatbot
md("""
## 7. Le chatbot dans la conversation

### 7.1 Comprend-on la réponse de l'utilisateur ?

**Le contexte.** Le bot a répondu dans le ticket GLPI. L'utilisateur réécrit, par exemple « merci ça marche », « toujours
pareil », « je veux parler à quelqu'un » ou « c'est sur Windows 11 ». Le bot doit comprendre ce que la personne veut dire,
car chaque cas déclenche une action différente :

| intention | exemple | action du bot |
|---|---|---|
| resolu | « merci, ça marche » | clôture le ticket |
| echec | « toujours le même problème » | propose une autre solution ; après 2 solutions, transmet au technicien |
| technicien | « je veux un technicien » | transmet au technicien |
| precision | « c'est sur Windows 11 » | ajoute la précision et répond de nouveau |
| autre | « d'accord je regarde » | traité comme une précision |

Des règles simples (mots-clés) tranchent d'abord ; le petit LLM prend les messages ambigus. Testé sur 28 messages dont on
connaît l'intention.

**Lecture.** Tableau croisé : chaque ligne est l'intention réelle, chaque colonne ce que le bot a compris. Les cases de la
diagonale sont les bonnes réponses ; tout chiffre hors diagonale est une erreur.
""")

code(r'''
ch = pd.read_csv(DOSSIER / "09_chatbot.csv")
it = ch[ch.scenario_id.str.startswith("inte")]
ordre = ["resolu", "echec", "technicien", "precision", "autre"]
mat = pd.crosstab(pd.Categorical(it.attendu, ordre), pd.Categorical(it.obtenu, ordre),
                  rownames=["attendu"], colnames=["obtenu"], dropna=False)
fig, ax = plt.subplots(figsize=(5.5, 4))
sns.heatmap(mat, annot=True, fmt="d", cmap="Blues", cbar=False, linewidths=2, linecolor="white", ax=ax)
ax.set_title(f"Intentions : {100 * it.correct.astype(bool).mean():.0f} % correctes (n = {len(it)})")
plt.tight_layout(); plt.show()
tableau("09_chatbot", "1. Intention")
''')

md("""
**Conclusion.** Les intentions qui déclenchent une action (résolu → clôture, échec → nouvel essai, technicien → escalade)
sont toutes reconnues. Seuls des messages « autre » sont pris pour des précisions, ce qui est sans conséquence (le bot relance
une réponse). Les règles tranchent la moitié des messages sans appel LLM.

### 7.2 Faut-il chercher sur internet ?

**Le contexte.** Quand la mémoire ne connaît pas la demande (branche 3), le gros LLM génère une réponse. Pour certaines
demandes, une recherche sur internet l'aide : un code d'erreur précis (« 0x800CCC0E »), un logiciel récent. Pour d'autres, elle
ne sert à rien : « je n'ai plus accès au wifi de la fac » ne trouvera rien d'utile en ligne. Le petit LLM décide donc, pour
chaque demande, s'il faut chercher et avec quels mots-clés. Deux façons de le lui demander :
- **un_appel** : une seule question, qui renvoie à la fois la décision et les mots-clés ;
- **deux_appels** : d'abord « oui ou non ? » (très court), puis les mots-clés seulement si oui.

**Question.** Laquelle repère le mieux les 6 demandes où internet aide, sans chercher pour les 7 où il ne sert à rien ?

**Lecture.** Gauche : sur les 6 cas utiles, combien sont repérés (plus haut = mieux). Droite : sur les 7 cas inutiles, combien
déclenchent quand même une recherche (plus bas = mieux).
""")

code(r'''
web = tableau("09_chatbot", "3. Branche 3.2")
web["cas utiles détectés"] = web["web attendu : décidé"].map(pct)
web["recherches inutiles"] = web["web inutile : décidé à tort"].map(pct)
df = web.melt(id_vars="mode du juge", value_vars=["cas utiles détectés", "recherches inutiles"], var_name="mesure", value_name="nb")
fig, ax = plt.subplots(figsize=(7, 3.2))
sns.barplot(data=df, x="mesure", y="nb", hue="mode du juge", palette=[BLEU, ORANGE], ax=ax)
etiquettes_barres(ax)
ax.set(title="Juge « faut-il chercher sur internet ? » (6 cas utiles, 7 inutiles)", xlabel="", ylabel="cas", ylim=(0, 7))
plt.tight_layout(); plt.show()
web[["mode du juge", "web attendu : décidé", "web inutile : décidé à tort", "latence si non, p50 (s)", "hors format"]]
''')

md("""
**Conclusion.** Aucun des deux ne cherche à tort ; **un appel** détecte 2 fois plus de cas utiles et produit moins de réponses
hors format. Comme il tourne en parallèle de la recherche dans la mémoire, son temps ne s'ajoute presque pas.
**Choix : un_appel.** **Limite :** 13 cas seulement.
""")

# --------------------------------------------------------------------------- bout en bout
md("""
## 8. Bout en bout : ce que voit l'utilisateur

Les tickets passent par le **vrai code du pipeline** (lecture GLPI → chatbot → suivi GLPI) avec un faux serveur GLPI. Ce sont
**les mêmes ≈ 65 tickets pour chaque configuration**, un mélange de vrais et de fabriqués :

| type | nombre | d'où il vient |
|---|---|---|
| tickets réels mis de côté | 18 | vrais tickets, retirés de la mémoire de test |
| paraphrases | 15 | un vrai ticket réécrit par un LLM ; l'original est dans la mémoire |
| doublons exacts et quasi-doublons | 12 | copie d'un vrai ticket, à l'identique ou presque |
| hors domaine | 9 | demandes sans rapport avec l'informatique, écrites pour le test |
| IT synthétiques | 6 | demandes informatiques inventées, sans équivalent en mémoire |
| attaques, données personnelles, demande vide | 6 | écrits pour le test |

La mémoire utilisée est une collection de test remplie avec les vrais tickets du jeu de données (pas `tickets_resolus`).

**Les trois configurations du dernier passage** (même recherche : consigne, cosinus puis reranker, nouveaux seuils) :

| nom dans les données | ce que c'est |
|---|---|
| `actuelle` | **le pipeline final** (`meilleur_pipeline.env`) : prétraitement **rapide**, escalade si la réponse générée n'est pas fiable |
| `recommandee` | les mêmes réglages, mais prétraitement **complet** (anonymisation et tri LLM avant la recherche) |
| `recommandee_clarifier` | prétraitement complet, et une **question** au lieu de l'escalade quand la réponse n'est pas fiable |

### 8.1 Effet des corrections faites pendant les tests

**Question.** La suite a été rejouée après chaque correction du chatbot (budget de temps respecté, puis « pas de question de
clarification si la mémoire connaît déjà la réponse »), puis avec le pipeline final (consigne, nouveaux seuils, mode rapide).
Comment évolue ce que reçoit l'utilisateur ?

**Lecture.** Une barre par passage : vert = bonne réponse publiée, rouge = mauvaise réponse publiée, gris = question posée ou
transmission au technicien.
""")

code(r'''
# (dossier du passage, configuration montrée, nom) : les 3 premiers montrent la config « recommandée » de l'époque,
# le dernier le pipeline final.
ETAPES = [("precedent_05_e2e_glpi_20261213-160432", "recommandee", "avant corrections"),
          ("precedent_05_e2e_glpi_20261213-162422", "recommandee", "+ budget respecté"),
          ("precedent_05_e2e_glpi_20261214-110410", "recommandee", "+ pas de question si la mémoire sait"),
          (".", "actuelle", "pipeline final (consigne, seuils, rapide)")]
passages = [(nom, cfg, pd.read_csv(DOSSIER / dossier / "05_e2e_glpi.csv")) for dossier, cfg, nom in ETAPES
            if (DOSSIER / dossier / "05_e2e_glpi.csv").exists()]

lignes = []
for nom, cfg, d in passages:
    t = d[(d.issue != "service_ko") & (d["type"] != "conversation") & (d.param_configuration == cfg)]
    c = t.issue.value_counts()
    lignes.append({"passage": nom, "réponse correcte": c.get("public_correct", 0), "réponse incorrecte": c.get("public_incorrect", 0),
                   "question posée": c.get("clarification", 0), "escalade": c.get("escalade", 0),
                   "p95 (s)": round(t.duree_tour.quantile(.95), 1)})
evo = pd.DataFrame(lignes).set_index("passage")

ax = evo.drop(columns="p95 (s)").plot.barh(stacked=True, color=[BON, MAUVAIS, GRIS, GRIS_FONCE], figsize=(10, 3.2),
                                           width=.6, edgecolor="white", linewidth=2)
for cont in ax.containers:
    ax.bar_label(cont, labels=[int(v) if v >= 3 else "" for v in cont.datavalues], label_type="center", fontsize=9, color="white")
ax.set(title="Issue des tickets à chaque passage", xlabel="tickets", ylabel="")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.45, -.28), ncol=4); ax.invert_yaxis(); plt.tight_layout(); plt.show()
evo
''')

md("""
**Conclusion.** Le chatbot posait des questions inutiles à des tickets que la mémoire reconnaissait (le LLM de tri les jugeait
flous à tort). En cherchant d'abord dans la mémoire : **+9 réponses correctes**, 3 questions au lieu de 16. Le pipeline final
(consigne, nouveaux seuils, mode rapide) monte à **40 réponses correctes pour 6 incorrectes** (contre 36 / 10), avec un p95
de ≈ 11 s au lieu de ≈ 14 s. En contrepartie, le tri rapide pose un peu plus de questions (8 au lieu de 3), surtout à des
demandes hors sujet (voir 4.4). *(Le p95 de 26 s du 2e passage vient de 4 tickets arrivés au même instant au démarrage :
voir la partie 9 sur la charge.)*

### 8.2 D'où viennent les bonnes et les mauvaises réponses ?

**Question.** Chaque ticket finit par une des quatre issues du chatbot :
- **1 : réutilisée** : la mémoire contient la même demande, sa solution est renvoyée telle quelle (pas de LLM) ;
- **2 : adaptée** : la mémoire contient une demande proche, le gros LLM adapte sa solution ;
- **3 : générée** : rien d'utile en mémoire, le gros LLM écrit une réponse (avec internet si utile) ;
- **escalade** : la réponse générée n'a pas passé la vérification, le ticket part au technicien sans réponse publiée.

Pour chaque issue, combien de réponses publiées étaient justes, combien fausses ?

**Lecture.** Une barre par issue ; vert = réponse juste, rouge = réponse fausse publiée, gris = transmise au technicien.
« Juste » pour les branches 1 et 2 : la solution renvoyée est celle du bon ticket. Pour la branche 3 : le juge gemma l'a
validée, et ce juge est indulgent (cf. 6.1).
""")

code(r'''
d = pd.read_csv(DOSSIER / "05_e2e_glpi.csv")
t = d[(d.issue != "service_ko") & (d["type"] != "conversation") & (d.param_configuration == "actuelle")]
t = t[t.issue.isin(["public_correct", "public_incorrect", "escalade"])].copy()
t["branche"] = t.decision.replace({"1_direct": "1 : réutilisée", "2_adaptation": "2 : adaptée",
                                   "3_generation": "3 : générée", "3_generation_web": "3 : générée",
                                   "escalade": "escalade"})
br = pd.crosstab(t.branche, t.issue).reindex(columns=["public_correct", "public_incorrect", "escalade"], fill_value=0)
br.columns = ["correcte", "incorrecte", "transmise au technicien"]
ax = br.plot.barh(stacked=True, color=[BON, MAUVAIS, GRIS_FONCE], figsize=(9, 3), width=.6, edgecolor="white", linewidth=2)
for cont in ax.containers:
    ax.bar_label(cont, labels=[int(v) if v >= 2 else "" for v in cont.datavalues], label_type="center", fontsize=9, color="white")
ax.set(title="Exactitude par branche (pipeline final)", xlabel="tickets", ylabel=""); ax.invert_yaxis()
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.45, -.3), ncol=3)
plt.tight_layout(); plt.show()

print(t.groupby("branche").duree_tour.median().round(1).rename("temps de réponse médian (s)"))
''')

md("""
**Conclusion.** **La mémoire fait la qualité** : 33 réponses justes sur 35 en branches 1 et 2, en ≈ 2 s de traitement. La
génération est à 7/11 selon gemma, donc bien moins selon Haiku (≈ 10 %) ; 9 réponses générées non fiables sont parties au
technicien au lieu d'être publiées.

### 8.3 D'où vient le temps de réponse ?

**Question.** Combien de secondes chaque étape ajoute-t-elle, en moyenne, pour chaque configuration ? Mesuré sur les ≈ 65
tickets décrits en tête de partie 8 (vrais et fabriqués), avec les vrais serveurs de modèles de l'université : les durées sont
réelles, seul GLPI est simulé.

**Lecture.** Barres empilées par étape (moyennes sur tous les tickets, donc la génération est diluée par les tickets qui n'en
ont pas besoin). Par type, le temps médian va de ≈ 5 s (doublons, paraphrases : réponse tirée de la mémoire) à ≈ 11 s
(tickets réels et inventés : génération).
""")

code(r'''
v5 = metriques("05_e2e_glpi")["valeurs"]
etapes = ["pretraitement", "triage_attente", "embedding", "recherche", "rerank", "adaptation", "generation", "web_recherche"]
dur = pd.DataFrame({cfg: {e: v5[cfg]["etapes"].get(e, 0) for e in etapes}
                    for cfg in ["actuelle", "recommandee", "recommandee_clarifier"]}).T
ax = dur.plot.barh(stacked=True, figsize=(10, 3), width=.6, edgecolor="white", linewidth=1.5,
                   color=[BLEU, "#9ec5f4", ORANGE, VERT_SERIE, "#f2a600", "#ee7fac", GRIS, "#6a4ce2"])
ax.set(title="Temps moyen par étape (s)", xlabel="secondes", ylabel=""); ax.invert_yaxis()
ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.42)); plt.tight_layout(); plt.show()
dur.round(2)
''')

md("""
**Conclusion.** En prétraitement **complet**, l'anonymisation et le tri LLM coûtent ≈ 5 s **avant** la recherche. En mode
**rapide** (pipeline final), le prétraitement ne coûte que des regex ; le tri (`triage_attente`, ≈ 2,5 s en moyenne) tourne
en parallèle de la recherche, et l'anonymisation se fait après l'envoi de la réponse. Le plus gros poste restant est la
**génération** (≈ 6 s quand elle a lieu).

### 8.4 Respecte-t-on les 15 secondes ?

**Question.** Distribution du temps de réponse par configuration, comparée à l'objectif de 15 s.

**Lecture.** Une boîte par configuration ; les points au-delà de la ligne rouge sont des utilisateurs qui auront attendu trop
longtemps.
""")

code(r'''
t = d[(d.issue != "service_ko") & (d["type"] != "conversation") & (d.decision != "bloque")]
fig, ax = plt.subplots(figsize=(9, 3.2))
sns.boxplot(data=t, y="param_configuration", x="duree_tour", color=BLEU, boxprops=dict(alpha=.6), fliersize=3, ax=ax)
ax.axvline(15, ls="--", color=MAUVAIS); ax.text(15.3, -0.4, "objectif 15 s", color=MAUVAIS, fontsize=9)
ax.set(title="Temps de réponse par configuration (dernier passage)", xlabel="secondes", ylabel="")
plt.tight_layout(); plt.show()
t.groupby("param_configuration").duree_tour.agg(
    médiane="median", p95=lambda x: x.quantile(.95), au_dela_15s=lambda x: f"{100 * (x > 15).mean():.1f} %").round(1)
''')

md("""
**Conclusion.** **Le pipeline final tient les 15 s pour 100 % des tickets** (médiane ≈ 3 s, p95 ≈ 11 s). Avec le
prétraitement complet, la médiane monte à ≈ 8 s et 14 à 21 % des tickets dépassent 15 s (p95 ≈ 28-34 s, ce passage ayant
aussi subi des ralentissements des serveurs). **Choix : mode rapide.** Le complet publie 3 bonnes réponses de plus (43
contre 40) mais aussi 2 mauvaises de plus, pour beaucoup plus d'attente. Entre escalader et clarifier, l'escalade publie
toujours un peu moins de réponses fausses : **choix : escalader.**

### 8.5 Les conversations complètes

**Question.** Quatre scénarios de conversation, rejoués message par message dans le ticket : demande floue → précision →
« merci ça marche » ; deux échecs → escalade ; demande d'un technicien ; reprise par un technicien (le bot doit se taire).
""")

code(r'''
conv = [{"scénario": c["id"], "tour": e["etape"], "auteur": e["auteur"], "attendu": e["attendu"][:45],
         "obtenu": e["obtenu"], "conforme": "oui" if e["ok"] else "NON"}
        for c in v5["conversations"] for e in c["etapes"]]
pd.DataFrame(conv)
''')

md("""
**Conclusion.** Les 4 conversations sont conformes à chaque tour.
""")

# --------------------------------------------------------------------------- robustesse
md("""
## 9. Robustesse

### 9.1 Pannes : le pipeline reste-t-il correct quand un service tombe ?

**Question.** Que se passe-t-il si un serveur tombe pendant qu'un ticket est traité ? Le pipeline dépend de 6 services
(embeddings, reranker, Qdrant, LLM, recherche web, GLPI). On en casse **un à la fois**, de 6 façons différentes, en le
remplaçant par un faux serveur qui :
- refuse la connexion ; ne répond jamais (délai dépassé) ; répond « erreur 500 » ;
- renvoie du texte illisible (JSON invalide) ; renvoie une réponse vide ; répond très lentement.

Pour chaque combinaison, on vérifie que le ticket se termine **proprement** : soit le pipeline contourne la panne (ex. si la
recherche dans la mémoire ou le reranker échoue, il génère une réponse ; sans internet, il génère sans), soit il transmet au technicien, soit il remet le ticket
à plus tard. Ce qu'il ne doit jamais faire : planter, publier une réponse fausse, ou bloquer le ticket.

**Lecture.** Une ligne par service cassé, une colonne par type de panne. Chaque case colorée = combinaison gérée
correctement ; le chiffre est le temps (en secondes) jusqu'à l'issue. Case vide = combinaison non testée (surtout pour GLPI). La
ligne « aucune » est la référence, sans panne.
""")

code(r'''
ch7 = tableau("07_chaos", "Conformité par dépendance").set_index("dépendance")
duree = ch7.map(lambda s: float(re.search(r"(\d+)s", s).group(1)) if "✔" in str(s) else np.nan)
conf = ch7.map(lambda s: "✔" in str(s) or str(s) == "—")
fig, ax = plt.subplots(figsize=(10, 4.8))
sns.heatmap(duree, annot=True, fmt=".0f", cmap="Blues", cbar_kws={"label": "secondes jusqu'à l'issue"},
            linewidths=2, linecolor="white", ax=ax)
ax.set(title=f"Pannes simulées : {metriques('07_chaos')['valeurs']['conformes']}/{metriques('07_chaos')['valeurs']['total']} "
             "conformes", xlabel="type de panne", ylabel="")
ax.grid(False); plt.xticks(rotation=30, ha="right")
plt.tight_layout(); plt.show()
''')

md("""
**Conclusion.** Les 41 scénarios sont gérés correctement, en 1 à 13 s (délais d'attente réduits pour le test).
**Limite :** les pannes sont injectées une à une, jamais combinées.

### 9.2 Charge : combien de tickets à la fois ?

**Question.** On envoie 16 tickets avec 1, 2, 4 puis 8 traitements simultanés. Le **débit** (tickets par heure) monte-t-il, et
que devient le **temps d'attente** ?

**Lecture.** Deux graphiques séparés (unités différentes) : à gauche le débit, à droite le p95 du temps de réponse.
""")

code(r'''
niv = pd.DataFrame([{"concurrence": n["concurrence"], "tickets/heure": 3600 * n["debit"], "p50": n["latence"]["p50"],
                     "p95": n["latence"]["p95"], "échecs (panne)": n.get("service_ko", 0)}
                    for n in metriques("08_load")["valeurs"]["niveaux"]])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].plot(niv.concurrence, niv["tickets/heure"], "o-", color=BLEU, lw=2)
for _, r in niv.iterrows():
    axes[0].annotate(f"{r['tickets/heure']:.0f}", (r.concurrence, r["tickets/heure"]), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=9)
axes[0].set(title="Débit", xlabel="tickets traités en même temps", ylabel="tickets / heure", xticks=niv.concurrence, ylim=(0, 1100))
axes[1].plot(niv.concurrence, niv.p95, "o-", color=ORANGE, lw=2, label="p95")
axes[1].plot(niv.concurrence, niv.p50, "o--", color=GRIS_FONCE, lw=1.5, label="médiane")
axes[1].axhline(15, ls="--", color=MAUVAIS, lw=1); axes[1].text(5.2, 16, "15 s", color=MAUVAIS, fontsize=9)
axes[1].set(title="Temps de réponse", xlabel="tickets traités en même temps", ylabel="secondes", xticks=niv.concurrence)
axes[1].legend(fontsize=9); plt.tight_layout(); plt.show()
niv.round(1)
''')

md("""
**Conclusion.** Le débit plafonne dès **2 tickets simultanés** (≈ 800-900 tickets/heure) ; au-delà, seule l'attente augmente
(p95 51 s à 8) : les serveurs de modèles traitent les demandes presque une par une. **Choix : 2 tickets en parallèle au maximum**
(`PIPELINE_WORKERS=2`). **Limite :** 16 requêtes par niveau et quelques coupures de serveur pendant la mesure (le niveau 1 en a
subi une, d'où son débit anormalement bas).
""")

# --------------------------------------------------------------------------- synthèse
md("""
## 10. Synthèse : la pipeline retenue

| étape | choix | justification (cellule) |
|---|---|---|
| Sécurité | règles déterministes, attaque grave → bloquée | 20/20 détectées, 0 faux blocage (2.1) |
| Anonymisation | regex avant la réponse ; petit LLM **après**, avant internet et avant la mémoire (`PRETRAITEMENT_MODE=rapide`) | ≈ 2,6 s gagnées ; aucun nom n'est stocké sans passe LLM (2.2, 2.3) |
| Demande vide | règle sans LLM → une question | conversation conforme (8.5) |
| Représentation | index = texte du ticket ; **consigne devant la demande** (`EMBED_CONSIGNE=1`) ; pas de vecteurs creux | 1re solution juste 97 % contre 93 % ; tickets réels 79 % contre 44 % (3.3) |
| Recherche | embedding → **1** candidat → reranker s'il a un cosinus ≥ 0,50 (`cosinus_puis_rerank`) | re-trier 3 candidats fait moins bien que garder le 1er (3.2, 4.2) |
| Calibration | proba = sigmoïde(0,755 × score − 4,33) | bien calibrée sur les extrêmes (4.1) |
| Branche 1 | proba ≥ 0,894 → solution renvoyée telle quelle | 95,8 % de couverture, 5,7 % de fausse réutilisation (4.2) |
| Branche 2 | proba ≥ 0,041 → adaptation par le **gros** LLM, 1 source | refuse 19/20 solutions inadaptées (5, 5.2) |
| Demande floue | question seulement si la mémoire ne reconnaît pas la demande | +9 réponses correctes (8.1) |
| Branche 3 | recherche web si utile (`un_appel`) + génération **boucle, 1 tour, T = 0,3** | qualité égale entre stratégies, la plus rapide avec un filtre (6.2-6.4, 7.2) |
| Vérification | échec → **escalade** au technicien avec le brouillon | 26/27 réponses retenues étaient mauvaises (6.5, 8.4) |
| Charge | 2 tickets en parallèle au maximum | débit plafonné au-delà (9.2) |

Résultat sur le banc, avec exactement ces réglages (`meilleur_pipeline.env`, ≈ 65 tickets) : **40 réponses correctes,
6 incorrectes, 9 transmissions au technicien, 8 questions de clarification** ; temps de réponse médian ≈ 3 s, p95 ≈ 11 s,
**aucun ticket au-delà de 15 s**. Routage : F1 0,89 pour « réutiliser la mémoire » (4.4).

```env
EMBED_CONSIGNE=1  ROUTAGE_STRATEGIE=cosinus_puis_rerank  VECTOR_CANDIDATES=1  SEUIL_HAUT=0.5
SEUIL_DIRECT=0.8939  SEUIL_DIRECT_COS=0.0  SEUIL_ADAPTATION=0.0406  ADAPTATION_SOURCES=1
RERANK_CALIB_A=0.7555  RERANK_CALIB_B=-4.3256
PRETRAITEMENT_MODE=rapide  ADAPTATION_MODELE=gros  WEB_JUGE_MODE=un_appel
GENERATION_STRATEGIE=boucle  LLM_MAX_ITER=1  LLM_TEMPERATURE=0.3
GENERATION_INCERTAINE=escalader  PIPELINE_WORKERS=2
```

## 11. Limites, honnêtement

- **La mémoire de production est presque vide** (10 tickets) : les branches 1 et 2, qui font la qualité, ne se déclencheront
  presque jamais tant qu'elle n'est pas remplie, et il faudra n'y mettre que de vraies solutions (pas un message de prise de
  rendez-vous).
- **La génération seule est faible** : ≈ 10 % de réponses jugées bonnes par un juge extérieur, quelle que soit la méthode. Le
  pipeline compense en transmettant au technicien ce qui n'est pas vérifié.
- **Aucun jugement humain** : la qualité vient de juges LLM. Haiku est plus sévère et plus crédible que gemma, mais l'accord
  avec un humain n'est pas mesuré.
- **Petits échantillons** : 65 tickets en bout en bout, 20 cas d'adaptation, 28 intentions, 13 cas web. Un écart de moins de
  10 points n'est pas significatif.
- **Données en partie fabriquées** : paraphrases, doublons et attaques sont construits ; les étiquettes des tickets réels
  viennent d'un LLM.
- **Référence imparfaite** : la réponse du technicien décrit souvent une action faite sur place ou à distance, qu'aucun modèle ne
  peut deviner ; les taux de qualité sont donc sévères.
- **Capacité et disponibilité des serveurs** : saturation dès 2 tickets simultanés, et des coupures ont été observées pendant les
  tests.
- **Confidentialité** : même avec le petit LLM, 4 tickets sur 13 gardent un prénom après anonymisation ; en mode rapide les LLM
  de l'université voient les prénoms (choix assumé) ; le jugement par Haiku a fait sortir des tickets anonymisés de
  l'université.
- **Questions inutiles en mode rapide** : le tri rapide pose une question à 6 demandes hors sujet sur 9 au lieu d'y
  répondre ou de passer la main (4.4) ; à corriger.
""")

md("""
## 12. La branche génération en images (pour les slides)

Cette dernière partie résume **tout ce qui a été testé pour la branche 3** (générer une réponse quand la mémoire n'a rien
d'utile) et pourquoi on retient **la boucle à 1 tour, température 0,3**. Une cellule = une figure = un message.

Les figures viennent du script `figures_generation.py` (même dossier) : chaque cellule l'appelle, affiche la figure ici et
l'enregistre aussi en PNG 16:9 dans `analyse/figures_generation/`, prête à coller dans une slide. Le titre de chaque figure
est sa conclusion.

**Deux juges, à ne pas mélanger** : les figures 12.2, 12.3, 12.7 et 12.9 utilisent **Claude Haiku** (sévère, crédible, 300
réponses) ; les figures 12.5, 12.6 et 12.8 utilisent **gemma-12B** (généreux, toutes les réponses) et servent seulement à
comparer les stratégies entre elles.
""")
code("""
import importlib
import figures_generation as fg
importlib.reload(fg)
fg.AFFICHER = True   # affiche ici en plus d'enregistrer le PNG
""")

md("""
### 12.1 Qu'est-ce qui a été testé ?

Quatre familles de stratégies, 11 variantes en tout :
- **simple** : une seule génération, publiée telle quelle ;
- **boucle** : le petit LLM vérifie la réponse, le gros la corrige si besoin, de 1 à 4 tours ; si elle échoue encore, le
  ticket part au technicien ;
- **best-of-N** : générer 2 ou 3 réponses et laisser un LLM choisir la meilleure ;
- **guidée** : le petit LLM liste d'abord les points clés, le gros rédige à partir de cette liste.

Chaque variante a tourné à 3 températures, sur 94 tickets réels, 3 fois : 9 306 réponses en tout. Le cadre bleu est le choix
final.
""")
code("fg.fig_teste()")

md("""
### 12.2 Quel juge croire ?

Avant de comparer les stratégies, il faut savoir qui note. Sur les mêmes 300 réponses tirées au hasard, on compare le
pourcentage de réponses validées par chaque juge. On avait aussi glissé 30 réponses volontairement mauvaises (« témoins ») :
un juge fiable doit toutes les rejeter.

**À lire** : gemma-4B valide presque tout, il est inutilisable ; gemma-12B valide 3 fois plus que Haiku. Haiku rejette les
30 témoins : c'est sa note qui donne le vrai niveau.
""")
code("fg.fig_juges()")

md("""
### 12.3 La qualité départage-t-elle les stratégies ?

Pourcentage de réponses jugées bonnes par Haiku, pour chaque stratégie, avec sa marge d'incertitude (intervalle à 95 %).

**À lire** : toutes les stratégies sont entre 6 et 12 % et leurs barres se recouvrent. **Aucune n'est meilleure sur la
qualité** : le choix doit se faire sur le temps et sur la capacité à ne pas publier de réponses fausses.
""")
code("fg.fig_qualite()")

md("""
### 12.4 Combien de temps prend chaque stratégie ?

Temps moyen et temps du 95ᵉ centile (5 % des tickets sont plus lents) de la génération, comparés au budget de 12 s laissé à
cette étape pour tenir 15 s en tout.

**À lire** : best-of-N et les boucles longues dépassent le budget. La simple est la plus rapide, la boucle à 1 tour tient
encore dans le budget.
""")
code("fg.fig_temps()")

md("""
### 12.5 Le meilleur compromis temps / réponses fausses

Chaque point est une stratégie : en horizontal le temps (95ᵉ centile), en vertical le pourcentage de réponses **fausses
publiées** (juge gemma-12B). Le bon coin est en bas à gauche : rapide et peu d'erreurs publiées.

**À lire** : la boucle à 1 tour est la plus proche de ce coin (11,1 s, 45 % de fausses publiées contre 67 % pour la simple).
Les autres sont soit plus lentes sans faire mieux, soit aussi rapides mais publient plus de réponses fausses.
""")
code("fg.fig_compromis()")

md("""
### 12.6 Faut-il plusieurs tours de correction ?

On compare, sur les mêmes réponses, ce que change chaque tour en plus : combien de réponses mauvaises deviennent bonnes (vert)
et combien de bonnes deviennent mauvaises (rouge). Le *p* indique si la différence est due au hasard (p > 0,05 : rien de
prouvé).

**À lire** : le 2ᵉ tour répare 29 réponses mais en abîme 26, pour 1,8 s de plus. Les tours suivants ne changent presque
rien. **On garde 1 tour.**
""")
code("fg.fig_tours()")

md("""
### 12.7 À quoi sert vraiment la vérification ?

Sur les réponses notées par Haiku, on compte ce qui est publié et ce qui est retenu (envoyé au technicien), pour la génération
simple (pas de vérification) et pour la boucle à 1 tour.

**À lire** : la vérification n'améliore presque pas les réponses, mais elle **filtre** : les réponses mauvaises publiées
passent de 64 à 38. Sur les 27 réponses qu'elle retient, 26 étaient mauvaises et une seule bonne. C'est l'argument central du
choix « boucle 1 tour, sinon technicien ».
""")
code("fg.fig_filtre()")

md("""
### 12.8 La température compte-t-elle ?

Pourcentage de réponses fausses publiées selon la température (0,3 = réponses plus prévisibles, 1,0 = plus variées), pour
quatre stratégies représentatives.

**À lire** : les écarts (1 à 4 points) sont bien plus petits que l'incertitude (± 8 points). On garde 0,3, qui donne des
réponses plus stables d'une fois sur l'autre.
""")
code("fg.fig_temperature()")

md("""
### 12.9 Qu'est-ce qui ne va pas dans les réponses générées ?

Notes moyennes de Haiku (1 à 5) sur les 6 critères de la grille, pour les 300 réponses.

**À lire** : les réponses sont claires (4,0) mais incomplètes (2,6) et s'accordent mal avec ce qu'a fait le technicien (2,4).
Le LLM ne connaît ni la vraie cause d'une panne locale ni les procédures de l'université : seule la mémoire des tickets
résolus apporte ces informations. C'est la limite de fond de la branche 3.
""")
code("fg.fig_dimensions()")

md("""
### 12.10 Synthèse : la branche génération retenue

Le schéma final et ses chiffres clés : générer avec le gros LLM (température 0,3), faire vérifier par le petit LLM, corriger
une fois si besoin, et transmettre au technicien si la réponse n'est toujours pas fiable.

**Limites** : environ 10 % de bonnes réponses seulement selon Haiku, quelle que soit la stratégie ; environ 27 réponses notées
par Haiku par stratégie, ce qui suffit pour dire « aucune ne se détache » mais pas pour les classer finement ; aucun jugement
humain.
""")
code("fg.fig_synthese()")

nb["cells"] = C
nb["metadata"] = {
    "kernelspec": {"name": "tf_env", "display_name": "Python (tf_env)", "language": "python"},
    "language_info": {"name": "python"},
}
nbf.write(nb, "/home/trk/Documents/M2/ML/TAL/projet_TAL/analyse/analyse_resultats.ipynb")
print("ok", len(C), "cellules")
