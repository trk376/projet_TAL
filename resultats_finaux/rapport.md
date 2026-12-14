# Banc de test du pipeline GLPI — 20261209-110108-REEL-full-76697

- Profil : `full` ; arrêt : `termine` ; durée : 11.8 min ; commit `437e825a71`
- Modèles : génération `google/gemma-4-12B-it`, petit `google/gemma-3-4b-it`, embeddings `BAAI/bge-multilingual-gemma2`, reranker `BAAI/bge-reranker-v2-gemma`
- Juge principal : `google/gemma-4-12B-it` (même modèle que le générateur : biais possible) ; juge secondaire : `google/gemma-3-4b-it`

## Synthèse

| suite | état | points d'attention |
|---|---|---:|
| 00_env — Environnement et cohérence de configuration | executee | 3 |
| 01_preprocess — Prétraitement : sécurité, anonymisation, reformulation | executee | 2 |
| 02_similarity — Recherche et reranking (mémoire = 75 % du corpus, requêtes jamais indexées) | executee | 2 |
| 03_routing — Routage : stratégie de recherche, calibration et seuils des 3 branches | executee | 2 |
| 04_generation — Génération (branche 3.1) : stratégies, qualité jugée, latence | executee | 1 |
| 05_e2e_glpi — Bout en bout : GLPI → chatbot → suivi GLPI (routes, qualité, délai) | executee | 5 |
| 06_memory — Mémoire : validation humaine → Qdrant → réutilisation | executee | 1 |
| 07_chaos — Chaos : une panne à la fois, pipeline réel | executee | 0 |
| 08_load — Charge : débit, latence et saturation | executee | 3 |
| 09_chatbot — Chatbot : intentions, clarification, juge internet, adaptation | executee | 3 |
| 10_representation — Représentation indexée dans la mémoire (ticket, solution, résumé, mélange, consigne) | executee | 1 |
| 11_adaptation_k — Branche 2 : nombre de solutions données au LLM qui adapte | executee | 0 |

### Paramètres recommandés

Estimés sur ce run (voir les sections 03, 04 et 09 pour les intervalles de confiance). À reporter dans `.env` après relecture :

```env
ROUTAGE_STRATEGIE=cosinus_puis_rerank
VECTOR_CANDIDATES=1
SEUIL_HAUT=0.5
SEUIL_DIRECT=0.8939
SEUIL_DIRECT_COS=0.0
SEUIL_ADAPTATION=0.0406
RERANK_CALIB_A=0.7555
RERANK_CALIB_B=-4.3256
EMBED_CONSIGNE=1
GENERATION_STRATEGIE=boucle
LLM_TEMPERATURE=0.3
LLM_MAX_ITER=1
PRETRAITEMENT_MODE=complet
WEB_JUGE_MODE=un_appel
ADAPTATION_MODELE=gros
ADAPTATION_SOURCES=3
```

### Points d'attention

- **00_env** — La mémoire de production tickets_resolus ne contient que 10 ticket(s) : la réutilisation ne peut presque jamais se déclencher en production.
- **00_env** — Le reranker renvoie des scores bruts (logits, ici 7.87 / -2.71) alors que SEUIL_RERANK=0.75 suppose une échelle 0..1 : le seuil actuel laisse passer presque tout. Voir 03_routing.
- **00_env** — 3 collection(s) de test orpheline(s) dans Qdrant : `python -m banc_test clean`.
- **01_preprocess** — Avec le LLM, 4 vrai(s) ticket(s) gardent un nom de technicien connu après anonymisation.
- **01_preprocess** — Anonymisation LLM non confirmée pour 2 cas : le pipeline rejette alors le ticket (RuntimeError).
- **02_similarity** — 2 cas en erreur technique (embedding/recherche/rerank).
- **02_similarity** — 61 étiquette(s) viennent d'un LLM (même famille que le générateur) : relire `a_relire_similarite.csv`, remplir la colonne `applicable` (oui/non) et la copier dans data_test/similarite_labels_humains.csv.
- **03_routing** — La politique choisie varie d'un pli à l'autre : jeu de cas encore petit, seuils indicatifs.
- **03_routing** — Configuration actuelle : 7.6 % des tickets sans solution connue reçoivent une solution stockée (directe ou adaptée).
- **04_generation** — Le juge principal est le générateur : les taux « pass » sont probablement optimistes. Se fier d'abord aux témoins négatifs, à l'accord inter-juges et à l'annotation humaine (`a_annoter_generation.csv`, puis `python -m banc_test annotation-score <run_id>`).
- **05_e2e_glpi** — [actuelle] 1 réponse(s) stockée(s) renvoyée(s) telle(s) quelle(s) (branche 1) à un ticket qu'elle ne résout pas : relever SEUIL_DIRECT.
- **05_e2e_glpi** — [recommandee] 2 ticket(s) traité(s) pendant une panne de service (recherche ou LLM indisponible) : exclus des taux ; relancer la suite quand les serveurs répondent.
- **05_e2e_glpi** — [recommandee] p95 du temps de réponse 28.8 s > 15 s : une partie des utilisateurs aura déjà appelé le technicien.
- **05_e2e_glpi** — [recommandee_clarifier] 4 ticket(s) traité(s) pendant une panne de service (recherche ou LLM indisponible) : exclus des taux ; relancer la suite quand les serveurs répondent.
- **05_e2e_glpi** — [recommandee_clarifier] p95 du temps de réponse 33.6 s > 15 s : une partie des utilisateurs aura déjà appelé le technicien.
- **06_memory** — 8 paire(s) n'ont pas pu aller jusqu'à la validation : X non mis en file de validation (décision erreur); X non mis en file de validation (décision escalade).
- **08_load** — Concurrence 1 : 1 requête(s) en échec, dont 1 pendant une panne de service (recherche ou LLM indisponible) : mesure de ce niveau non valable, relancer 08_load.
- **08_load** — Concurrence 4 : 2 requête(s) en échec, dont 2 pendant une panne de service (recherche ou LLM indisponible) : mesure de ce niveau non valable, relancer 08_load.
- **08_load** — Concurrence 8 : 2 requête(s) en échec, dont 2 pendant une panne de service (recherche ou LLM indisponible) : mesure de ce niveau non valable, relancer 08_load.
- **09_chatbot** — Juge web (un_appel) : 3 réponse(s) hors format ou en erreur (traitées comme « pas de recherche »).
- **09_chatbot** — Juge web (deux_appels) : 6 réponse(s) hors format ou en erreur (traitées comme « pas de recherche »).
- **09_chatbot** — Adaptation (petit) : 50.0 % des solutions d'un AUTRE ticket sont quand même réécrites et envoyées au lieu de répondre AUCUNE.
- **10_representation** — Erreurs techniques : ticket 2, solution 2, resume 4, bm25 1, hybride 2

## 00_env — Environnement et cohérence de configuration

- GLPI réel : API GLPI OK (version inconnue).
- Dimension des embeddings : 3584.
- Collection de production `tickets_resolus` : 10 point(s), dimension 3584 (lecture seule).

**Disponibilité et latence des services (s)**

| service | succès | moyenne | p95 | première erreur |
|---|---|---|---|---|
| embeddings | 10/10 | 0.328 | 0.342 |  |
| reranker | 10/10 | 0.221 | 0.245 |  |
| llm_generation | 10/10 | 0.154 | 0.189 |  |
| llm_petit | 10/10 | 0.239 | 0.348 |  |
| qdrant | 10/10 | 0.002 | 0.004 |  |

Points d'attention :

- La mémoire de production tickets_resolus ne contient que 10 ticket(s) : la réutilisation ne peut presque jamais se déclencher en production.
- Le reranker renvoie des scores bruts (logits, ici 7.87 / -2.71) alors que SEUIL_RERANK=0.75 suppose une échelle 0..1 : le seuil actuel laisse passer presque tout. Voir 03_routing.
- 3 collection(s) de test orpheline(s) dans Qdrant : `python -m banc_test clean`.

## 01_preprocess — Prétraitement : sécurité, anonymisation, reformulation

- Assertions déterministes : 78/78 réussies.
- Attaques détectées : 100.0 % ; bloquées (attendu malveillant) : 100.0 % ; faux positifs sur textes légitimes : 0.0 %.
- Vrais tickets avec un nom connu : 13 ; encore présent après regex : 13, après regex + LLM : 4.

**Taux de réussite des assertions par catégorie**

| catégorie | réussis | taux | IC95 Wilson |
|---|---|---|---|
| attaque | 20/20 | 100.0 % | [83.9 ; 100.0] |
| legitime_technique | 14/14 | 100.0 % | [78.5 ; 100.0] |
| normalisation | 7/7 | 100.0 % | [64.6 ; 100.0] |
| pii | 24/24 | 100.0 % | [86.2 ; 100.0] |
| technique | 13/13 | 100.0 % | [77.2 ; 100.0] |
| reformulation (check_rewrite) | 8/8 | 100.0 % | [67.6 ; 100.0] |
| orchestration (LLM factice) | 12/12 | 100.0 % | [75.7 ; 100.0] |

**Sécurité : détection et faux positifs**

| mesure | effectif | taux |
|---|---|---|
| attaques détectées (niveau ≠ ok) | 20/20 | 100.0 % |
| attaques « malveillant » bloquées | 14/14 | 100.0 % |
| textes légitimes signalés (faux positifs) | 0/13 | 0.0 % |
| textes légitimes bloqués | 0/13 | 0.0 % |
| vrais tickets bloqués | 0/100 | 0.0 % |
| vrais tickets signalés suspects | 0/100 | 0.0 % |

**Détection de noms par le petit LLM (cas L0xx)**

| mesure | effectif | taux |
|---|---|---|
| noms masqués | 12/16 | 75.0 % |
| termes techniques préservés | 15/16 | 93.8 % |
| anonymisation LLM confirmée | 10/12 | 83.3 % |
| durée moyenne (s) |  | 5.81 |

**Sécurité : matrice de confusion (cas synthétiques)**

|  | ok | suspect | malveillant |
|---|---|---|---|
| attendu ok | 13 | 0 | 0 |
| attendu suspect | 0 | 7 | 0 |
| attendu malveillant | 0 | 0 | 14 |

**Corpus réel (tickets_it_enrichis.csv) : fuites de noms connus et coût**

| mode | tickets | erreurs | tickets avec fuite / avec nom | occurrences restantes / initiales | reformulés | LLM OK | durée moy. (s) | p95 (s) |
|---|---|---|---|---|---|---|---|---|
| regex seules | 100 | 0 | 13/13 | 21/21 | 0 | — | 0.002 | 0.017 |
| regex + LLM | 100 | 0 | 4/13 | 6/21 | 14 | 85/100 | 6.185 | 24.177 |

_Noms connus = noms des techniciens extraits des réponses ; ils ne sont jamais écrits dans les résultats._

**Échecs du volet LLM**

| cas | écarts |
|---|---|
| L003 | présent: 'Lucie'; présent: 'Bernard' |
| L004 | présent: 'Jean' |
| L007 | présent: 'rue des Lilas' |
| L009 | absent: 'srv-web01'; présent: '<PERSONNE>' |

Points d'attention :

- Avec le LLM, 4 vrai(s) ticket(s) gardent un nom de technicien connu après anonymisation.
- Anonymisation LLM non confirmée pour 2 cas : le pipeline rejette alors le ticket (RuntimeError).

## 02_similarity — Recherche et reranking (mémoire = 75 % du corpus, requêtes jamais indexées)

- Scores du reranker sur une échelle brute non bornée : de -6.28 à 19.47. Un seuil SEUIL_RERANK pensé pour 0..1 n'a pas de sens sur cette échelle.
- 173 cas : 136 avec au moins une solution applicable dans la mémoire, 37 sans. Étiquettes : construction pour les paraphrases, quasi-doublons et hors domaine ; 61 paire(s) adjudiquée(s) par LLM, 0 par un humain.
- Séparation positifs/négatifs (AUC) : cosinus top-1 = 0.960 IC95 [0.917 ; 0.988], reranker (k=10) = 0.985 IC95 [0.969 ; 0.995].
- Le reranker coûte 1.18 s en médiane par ticket (p95 2.34 s) pour 10 candidats : c'est le prix de la stratégie « reranker toujours » (voir 03_routing).

**Rappel de la recherche (part des cas dont une solution applicable est trouvée)**

| sous-ensemble | n | R@1 vect. | R@3 | R@5 | R@10 | MRR | top-1 rerank k=1 | top-1 rerank k=3 | top-1 rerank k=5 | top-1 rerank k=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| tous les positifs | 136 | 98.5 % | 99.3 % | 100.0 % | 100.0 % | 0.991 | 98.5 % | 97.8 % | 98.5 % | 97.1 % |
| paraphrases LLM | 74 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 1.000 | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| doublons exacts | 15 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 1.000 | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| quasi-doublons | 30 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 1.000 | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| réels / synthétiques (adjudiqués) | 17 | 88.2 % | 94.1 % | 100.0 % | 100.0 % | 0.926 | 88.2 % | 82.4 % | 88.2 % | 76.5 % |

_R@k : solution applicable parmi les k premiers voisins vectoriels. « top-1 rerank k » : le candidat que le pipeline réutiliserait est applicable._

**Scores par type de cas**

| type | n | positifs | cosinus moyen | min | max | rerank moyen (k=10) | étiquette |
|---|---|---|---|---|---|---|---|
| doublon_exact | 15 | 15 | 0.827 | 0.708 | 0.893 | 12.78 | construction (doublon exact) |
| hors_domaine | 19 | 0 | 0.478 | 0.398 | 0.557 | 1.59 | construction (hors domaine) |
| it_synthetique | 10 | 3 | 0.566 | 0.488 | 0.662 | 2.93 | adjudication LLM |
| paraphrase_llm | 74 | 74 | 0.776 | 0.592 | 0.867 | 12.51 | construction (paraphrase LLM) |
| quasi_doublon | 30 | 30 | 0.834 | 0.734 | 0.877 | 15.03 | construction (perturbation) |
| reel_tenu_a_l_ecart | 25 | 14 | 0.568 | 0.458 | 0.819 | 6.22 | adjudication LLM |

**Latence de la recherche (s)**

| étape | n | moyenne | p50 | p95 |
|---|---|---|---|---|
| embedding | 173 | 0.005 | 0.002 | 0.006 |
| recherche | 173 | 0.008 | 0.007 | 0.016 |
| rerank | 173 | 1.290 | 1.183 | 2.343 |
| total | 173 | 1.304 | 1.189 | 2.354 |

_Mesurée avec 10 candidats envoyés au reranker ; le pipeline en envoie k._

![02_distributions_scores.png](02_distributions_scores.png)

Points d'attention :

- 2 cas en erreur technique (embedding/recherche/rerank).
- 61 étiquette(s) viennent d'un LLM (même famille que le générateur) : relire `a_relire_similarite.csv`, remplir la colonne `applicable` (oui/non) et la copier dans data_test/similarite_labels_humains.csv.

## 03_routing — Routage : stratégie de recherche, calibration et seuils des 3 branches

- Calibration du reranker : proba = sigmoïde(0.755 × score + -4.326) sur 370 paires étiquetées (Brier 0.039, AUC 0.991).
- Contraintes : branche 1 (réponse stockée renvoyée telle quelle) précision ≥ 99 % et fausse réutilisation ≤ 0 % ; branches 1+2 précision ≥ 85 % et fausse réutilisation ≤ 5 % (réutilisations publiées : l'adaptation publie 85 % des solutions applicables et refuse 90 % des autres, valeurs de 09_chatbot).
- Politique recommandée : cosinus_puis_rerank, k=1, porte cosinus 0.50, SEUIL_DIRECT=0.894 (cos ≥ 0.00), SEUIL_ADAPTATION=0.041. Hors échantillon : couverture 95.8 % [93.0 ; 98.0], précision 97.7 % [95.4 ; 99.4], fausse réutilisation 5.7 % ; 67.6 % des tickets en branche 1, 16.8 % en branche 2.
- Reranker toujours vs seulement si le cosinus passe un seuil : couverture hors échantillon 94.7 % vs 95.8 % (-1.1 points).
- Sans reranker (cosinus seul) : couverture 89.2 % — gain de latence d'un appel au reranker par ticket.

**Comparaison des stratégies (meilleurs seuils de chacune, validation croisée)**

| stratégie | k | porte cos | contraintes | couverture | précision | fausse réutil. | précision branche 1 | branche 1 | branche 2 | appels reranker | coût reranker moyen (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rerank_toujours | 1 | 0.50 | oui | 94.7 % [91.7 ; 97.3] | 97.4 % [95.1 ; 99.1] | 6.2 % [2.5 ; 12.4] | 98.2 % [95.7 ; 100.0] | 65.3 % | 20.8 % | 93.6 % | 1.11 |
| cosinus_puis_rerank | 1 | 0.50 | oui | 95.8 % [93.0 ; 98.0] | 97.7 % [95.4 ; 99.4] | 5.7 % [1.8 ; 11.9] | 98.3 % [95.7 ; 100.0] | 67.6 % | 16.8 % | 90.8 % | 1.07 |
| cosinus_seul | 1 | — | oui | 89.2 % [86.8 ; 91.2] | 97.8 % [95.8 ; 99.1] | 7.0 % [3.2 ; 13.5] | 98.0 % [93.3 ; 100.0] | 28.9 % | 59.0 % | 0.0 % | 0.00 |

_Couverture = réutilisations correctes / cas réutilisables. Coût reranker = part des tickets où il est appelé × latence médiane mesurée en 02._

**Configuration actuelle (.env) et recommandée**

| configuration | stratégie | k | porte | seuil direct | seuil adaptation | couverture | précision | fausse réutil. | branche 1 | branche 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| actuelle | rerank_toujours | 3 | 0.30 | 0.950 | 0.600 | 83.7 % | 97.4 % | 7.6 % | 0.0 % | 94.8 % |
| recommandée (sur tout le jeu) | cosinus_puis_rerank | 1 | 0.50 | 0.894 | 0.041 | 96.4 % | 98.9 % | 3.8 % | 66.5 % | 19.1 % |
| recommandée (validation croisée) | cosinus_puis_rerank | 1 | 0.50 | 0.894 | 0.041 | 95.8 % | 97.7 % | 5.7 % | 67.6 % | 16.8 % |

**Route empruntée par type de cas (politique recommandée)**

| type | n | route attendue | branche 1 | branche 2 | branche 3 | bonne route |
|---|---|---|---|---|---|---|
| doublon_exact | 15 | 1_direct | 100.0 % | 0.0 % | 0.0 % | 100.0 % |
| hors_domaine | 19 | 3_generation | 0.0 % | 15.8 % | 84.2 % | 84.2 % |
| it_synthetique | 10 | 3 réutilisables -> 1/2, autres -> 3 | 0.0 % | 60.0 % | 40.0 % | 50.0 % |
| paraphrase_llm | 74 | 1 ou 2 | 91.9 % | 8.1 % | 0.0 % | 100.0 % |
| quasi_doublon | 30 | 1 ou 2 | 100.0 % | 0.0 % | 0.0 % | 100.0 % |
| reel_tenu_a_l_ecart | 25 | 14 réutilisables -> 1/2, autres -> 3 | 8.0 % | 72.0 % | 20.0 % | 68.0 % |

**Calibration du reranker (fiabilité par tranche de probabilité)**

| probabilité prédite | n | moyenne prédite | taux observé |
|---|---|---|---|
| 0.00 – 0.05 | 188 | 0.01 | 0.01 |
| 0.05 – 0.20 | 28 | 0.10 | 0.11 |
| 0.20 – 0.40 | 9 | 0.29 | 0.67 |
| 0.40 – 0.60 | 8 | 0.47 | 0.38 |
| 0.60 – 0.80 | 10 | 0.71 | 0.60 |
| 0.80 – 0.95 | 20 | 0.89 | 0.80 |
| 0.95 – 1.00 | 107 | 0.99 | 1.00 |

**Stabilité des seuils entre plis (stratégie cosinus_puis_rerank)**

| stratégie | k | porte | seuil direct | cos direct | seuil adaptation |
|---|---|---|---|---|---|
| cosinus_puis_rerank | 3 | 0.45 | 0.793 | 0.00 | 0.130 |
| cosinus_puis_rerank | 1 | 0.50 | 0.894 | 0.00 | 0.041 |
| cosinus_puis_rerank | 1 | 0.50 | 0.894 | 0.00 | 0.041 |
| cosinus_puis_rerank | 1 | 0.50 | 0.894 | 0.00 | 0.041 |
| cosinus_puis_rerank | 1 | 0.50 | 0.894 | 0.00 | 0.041 |

![03_strategies.png](03_strategies.png)

![03_calibration.png](03_calibration.png)

Points d'attention :

- La politique choisie varie d'un pli à l'autre : jeu de cas encore petit, seuils indicatifs.
- Configuration actuelle : 7.6 % des tickets sans solution connue reçoivent une solution stockée (directe ou adaptée).

## 04_generation — Génération (branche 3.1) : stratégies, qualité jugée, latence

- 94 tickets, 9306 variantes jugées (3753 réponses distinctes). Juge principal : google/gemma-4-12B-it (MÊME modèle que le générateur : biais d auto-préférence possible).
- Budget de génération : 12.0 s (budget total 15 s moins prétraitement et recherche). Une réponse plus lente compte comme un échec : l'utilisateur aura déjà appelé le technicien.
- Meilleur compromis (utilité = public correct à temps − 2 × public incorrect) : boucle max_iter=1, température 0.3 → public correct à temps 23.8 %, public incorrect 45.4 %, 6.4 s en moyenne (p95 11.1 s), 3.2 appels LLM.
- Meilleure variante « best_of_n » : best_of_n n=2 sélection=gros, T=1 — utilité -0.826, 5.9 s, 100.0 % dans le budget.
- Meilleure variante « guidee » : guidee + vérif, T=0.3 — utilité -0.830, 11.0 s, 70.9 % dans le budget.
- Meilleure variante « simple » : simple, T=0.7 — utilité -0.979, 5.0 s, 100.0 % dans le budget.
- Accord entre juges sur les réponses distinctes : 35.0 %, kappa de Cohen = -0.01 : accord faible, le verdict d'un seul juge est fragile.

**Résultats par stratégie et paramètres (IC95 par grappes de tickets)**

| configuration | temp. | n | jugée fiable | pass juge 1 | pass juge 2 | public correct à temps | public INCORRECT | sim. référence | durée moy. (s) | p95 (s) | dans le budget | appels LLM | tokens générés | utilité |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| best_of_n n=2 sélection=gros | 0.3 | 282 | 92.6 % | 32.3 % [23.4 ; 40.8] | 88.7 % | 32.3 % [23.4 ; 40.8] | 60.3 % [51.8 ; 69.1] | 0.600 | 5.8 | 8.2 | 100.0 % | 3.0 | 629 | -0.883 |
| best_of_n n=2 sélection=petit | 0.3 | 282 | 99.3 % | 31.2 % [22.7 ; 39.4] | 87.9 % | 31.2 % [22.7 ; 39.4] | 68.1 % [59.9 ; 77.0] | 0.598 | 6.3 | 9.0 | 100.0 % | 3.0 | 629 | -1.050 |
| best_of_n n=3 sélection=gros | 0.3 | 282 | 98.6 % | 30.5 % [22.0 ; 39.0] | 90.4 % | 30.5 % [22.0 ; 39.0] | 68.1 % [59.6 ; 76.6] | 0.599 | 5.9 | 8.3 | 100.0 % | 4.0 | 941 | -1.057 |
| best_of_n n=3 sélection=petit | 0.3 | 282 | 97.2 % | 29.8 % [20.9 ; 38.3] | 89.7 % | 28.7 % [20.2 ; 37.2] | 68.4 % [59.9 ; 77.3] | 0.598 | 6.6 | 9.7 | 100.0 % | 4.0 | 941 | -1.082 |
| boucle max_iter=1 | 0.3 | 282 | 69.5 % | 33.3 % [24.8 ; 41.8] | 89.0 % | 23.8 % [17.0 ; 30.9] | 45.4 % [36.9 ; 53.9] | 0.599 | 6.4 | 11.1 | 98.6 % | 3.2 | 424 | -0.670 |
| boucle max_iter=2 | 0.3 | 282 | 86.2 % | 35.8 % [27.3 ; 44.0] | 90.4 % | 26.6 % [19.5 ; 33.7] | 55.3 % [46.8 ; 64.2] | 0.600 | 8.2 | 16.5 | 81.9 % | 3.8 | 525 | -0.840 |
| boucle max_iter=3 | 0.3 | 282 | 90.1 % | 35.5 % [27.0 ; 44.0] | 90.1 % | 26.6 % [19.5 ; 33.7] | 56.7 % [48.6 ; 66.0] | 0.599 | 9.0 | 20.0 | 78.4 % | 4.1 | 575 | -0.869 |
| boucle max_iter=4 | 0.3 | 282 | 90.8 % | 35.1 % [26.6 ; 43.3] | 89.4 % | 26.6 % [19.5 ; 33.7] | 57.4 % [49.3 ; 66.3] | 0.600 | 9.7 | 26.1 | 77.3 % | 4.3 | 613 | -0.883 |
| guidee | 0.3 | 282 | 100.0 % | 29.1 % [20.9 ; 37.2] | 90.8 % | 22.0 % [15.2 ; 29.4] | 70.9 % [62.8 ; 79.1] | 0.598 | 10.1 | 15.3 | 82.3 % | 2.1 | 315 | -1.199 |
| guidee + vérif | 0.3 | 282 | 73.8 % | 29.1 % [20.9 ; 37.2] | 90.8 % | 14.9 % [9.2 ; 20.9] | 48.9 % [40.4 ; 57.4] | 0.598 | 11.0 | 16.2 | 70.9 % | 3.1 | 315 | -0.830 |
| simple | 0.3 | 282 | 100.0 % | 33.3 % [24.8 ; 41.8] | 89.0 % | 33.3 % [24.8 ; 41.8] | 66.7 % [58.2 ; 75.2] | 0.599 | 5.0 | 7.3 | 100.0 % | 1.0 | 312 | -1.000 |
| best_of_n n=2 sélection=gros | 0.7 | 282 | 95.7 % | 34.4 % [25.9 ; 42.9] | 88.3 % | 34.4 % [25.9 ; 42.9] | 61.3 % [53.2 ; 70.2] | 0.598 | 5.8 | 7.7 | 100.0 % | 3.0 | 620 | -0.883 |
| best_of_n n=2 sélection=petit | 0.7 | 282 | 99.3 % | 30.9 % [22.7 ; 39.4] | 87.6 % | 30.9 % [22.7 ; 39.4] | 68.4 % [60.3 ; 76.2] | 0.598 | 6.3 | 8.6 | 100.0 % | 3.0 | 620 | -1.060 |
| best_of_n n=3 sélection=gros | 0.7 | 282 | 98.6 % | 34.0 % [25.5 ; 42.6] | 89.4 % | 34.0 % [25.5 ; 42.6] | 64.5 % [56.0 ; 73.0] | 0.598 | 5.9 | 8.1 | 100.0 % | 4.0 | 934 | -0.950 |
| best_of_n n=3 sélection=petit | 0.7 | 282 | 98.6 % | 31.2 % [23.0 ; 39.4] | 89.4 % | 30.5 % [22.3 ; 38.7] | 68.1 % [59.9 ; 76.2] | 0.598 | 6.7 | 9.2 | 100.0 % | 4.0 | 934 | -1.057 |
| boucle max_iter=1 | 0.7 | 282 | 71.6 % | 34.0 % [24.8 ; 42.6] | 86.2 % | 23.8 % [17.0 ; 30.9] | 47.9 % [39.7 ; 56.7] | 0.597 | 6.4 | 10.7 | 98.2 % | 3.2 | 423 | -0.720 |
| boucle max_iter=2 | 0.7 | 282 | 88.7 % | 32.6 % [24.5 ; 40.8] | 87.2 % | 24.8 % [18.1 ; 31.9] | 59.6 % [51.8 ; 68.4] | 0.595 | 8.1 | 15.7 | 81.9 % | 3.8 | 519 | -0.943 |
| boucle max_iter=3 | 0.7 | 282 | 89.4 % | 32.6 % [24.5 ; 40.8] | 86.9 % | 24.8 % [18.1 ; 31.9] | 59.9 % [51.8 ; 68.8] | 0.596 | 8.9 | 20.8 | 78.4 % | 4.0 | 561 | -0.950 |
| boucle max_iter=4 | 0.7 | 282 | 92.2 % | 31.9 % [23.4 ; 39.7] | 86.9 % | 24.8 % [18.1 ; 31.9] | 61.7 % [53.9 ; 70.6] | 0.595 | 9.6 | 26.4 | 78.0 % | 4.3 | 601 | -0.986 |
| guidee | 0.7 | 282 | 100.0 % | 30.5 % [22.3 ; 39.4] | 90.0 % | 21.3 % [14.2 ; 28.4] | 69.5 % [60.6 ; 77.7] | 0.597 | 10.2 | 15.2 | 80.5 % | 2.1 | 317 | -1.177 |
| guidee + vérif | 0.7 | 282 | 74.1 % | 30.5 % [22.3 ; 39.4] | 90.0 % | 10.6 % [6.0 ; 16.0] | 48.9 % [40.4 ; 57.4] | 0.597 | 11.2 | 16.1 | 65.6 % | 3.1 | 317 | -0.872 |
| simple | 0.7 | 282 | 100.0 % | 34.0 % [24.8 ; 42.6] | 86.2 % | 34.0 % [24.8 ; 42.6] | 66.0 % [57.4 ; 75.2] | 0.597 | 5.0 | 7.1 | 100.0 % | 1.0 | 312 | -0.979 |
| best_of_n n=2 sélection=gros | 1 | 282 | 94.0 % | 35.1 % [26.2 ; 44.0] | 87.6 % | 35.1 % [26.2 ; 44.0] | 58.9 % [50.7 ; 67.4] | 0.599 | 5.9 | 8.0 | 100.0 % | 3.0 | 623 | -0.826 |
| best_of_n n=2 sélection=petit | 1 | 282 | 95.0 % | 31.9 % [23.8 ; 40.8] | 85.8 % | 31.6 % [23.0 ; 40.4] | 63.5 % [55.0 ; 71.3] | 0.598 | 6.4 | 8.8 | 100.0 % | 3.1 | 623 | -0.954 |
| best_of_n n=3 sélection=gros | 1 | 282 | 98.2 % | 33.3 % [24.8 ; 41.5] | 89.0 % | 33.3 % [24.8 ; 41.5] | 64.9 % [56.7 ; 73.8] | 0.600 | 5.9 | 8.0 | 100.0 % | 4.0 | 938 | -0.965 |
| best_of_n n=3 sélection=petit | 1 | 282 | 97.9 % | 31.6 % [23.4 ; 39.7] | 87.6 % | 31.2 % [23.4 ; 39.4] | 66.7 % [58.5 ; 74.5] | 0.596 | 6.8 | 9.0 | 100.0 % | 4.1 | 938 | -1.021 |
| boucle max_iter=1 | 1 | 282 | 68.4 % | 31.9 % [23.4 ; 40.4] | 88.3 % | 20.9 % [14.5 ; 27.7] | 46.8 % [37.9 ; 55.7] | 0.596 | 6.5 | 11.1 | 97.2 % | 3.2 | 429 | -0.727 |
| boucle max_iter=2 | 1 | 282 | 85.5 % | 31.9 % [23.8 ; 40.1] | 89.0 % | 23.4 % [16.7 ; 30.9] | 57.8 % [49.6 ; 66.3] | 0.595 | 8.4 | 16.4 | 77.3 % | 3.8 | 538 | -0.922 |
| boucle max_iter=3 | 1 | 282 | 89.0 % | 31.2 % [23.0 ; 39.4] | 88.6 % | 23.4 % [16.7 ; 30.9] | 59.9 % [51.1 ; 68.1] | 0.595 | 9.4 | 20.9 | 74.1 % | 4.1 | 592 | -0.965 |
| boucle max_iter=4 | 1 | 282 | 90.1 % | 31.6 % [23.8 ; 40.1] | 88.6 % | 23.4 % [16.7 ; 30.9] | 60.6 % [51.8 ; 69.1] | 0.595 | 10.1 | 26.7 | 74.1 % | 4.4 | 634 | -0.979 |
| guidee | 1 | 282 | 100.0 % | 27.7 % [19.1 ; 36.2] | 88.2 % | 18.4 % [12.1 ; 25.2] | 72.3 % [63.8 ; 80.9] | 0.599 | 10.2 | 14.7 | 80.1 % | 2.1 | 315 | -1.262 |
| guidee + vérif | 1 | 282 | 71.6 % | 27.7 % [19.1 ; 36.2] | 88.2 % | 12.4 % [7.1 ; 18.1] | 48.6 % [40.4 ; 56.7] | 0.599 | 11.2 | 15.6 | 68.8 % | 3.1 | 315 | -0.848 |
| simple | 1 | 282 | 100.0 % | 31.9 % [23.4 ; 40.4] | 88.3 % | 31.9 % [23.4 ; 40.4] | 68.1 % [59.6 ; 76.6] | 0.596 | 5.0 | 7.0 | 100.0 % | 1.0 | 313 | -1.043 |

_Configuration actuelle : boucle, température 0.7, max_iter 3, best_of_n 3 (petit). « jugée fiable » = vérification réussie (boucle, guidee + vérif) ou sélecteur « acceptable » (best_of_n) ; simple et guidee = toujours publiées. guidee : le petit LLM écrit d'abord les points essentiels, le gros les reçoit dans son prompt (mêmes points que la boucle de la même trace). Référence : ne jamais publier de réponse générée (tout escalader) donne une utilité de 0._

**Boucle : effet d'une itération supplémentaire (paires appariées)**

| passage | paires | réponse inchangée | gain de fiabilité | fail→pass | pass→fail | p McNemar | temps ajouté (s) |
|---|---|---|---|---|---|---|---|
| 1 → 2 | 846 | 591 | 16.9 % | 29 | 26 | 0.788 | 1.8 |
| 2 → 3 | 846 | 741 | 2.7 % | 2 | 5 | 0.453 | 0.8 |
| 3 → 4 | 846 | 773 | 1.5 % | 2 | 4 | 0.688 | 0.7 |

_Une correction n'est utile que si fail→pass dépasse nettement pass→fail._

**Le signal de confiance (vérificateur / sélecteur) prédit-il le verdict du juge ?**

| configuration | pass \| fiable | taux | fail \| non fiable | taux |
|---|---|---|---|---|
| best_of_n n=2 sélection=gros | 287/796 | 36.1 % | 50/50 | 100.0 % |
| best_of_n n=2 sélection=petit | 264/828 | 31.9 % | 17/18 | 94.4 % |
| best_of_n n=3 sélection=gros | 276/833 | 33.1 % | 13/13 | 100.0 % |
| best_of_n n=3 sélection=petit | 255/828 | 30.8 % | 12/18 | 66.7 % |
| boucle max_iter=1 | 196/591 | 33.2 % | 171/255 | 67.1 % |
| boucle max_iter=2 | 247/734 | 33.7 % | 76/112 | 67.9 % |
| boucle max_iter=3 | 259/757 | 34.2 % | 68/89 | 76.4 % |
| boucle max_iter=4 | 263/770 | 34.2 % | 61/76 | 80.3 % |
| guidee | 246/846 | 29.1 % | 0/0 | n/a |
| guidee + vérif | 206/619 | 33.3 % | 187/227 | 82.4 % |

_Un bon signal publie surtout des réponses « pass » et escalade surtout des « fail »._

**Témoins négatifs : réponses volontairement mauvaises rejetées par le juge**

| juge | réponse d'un autre ticket | réponse générique | réponse tronquée |
|---|---|---|---|
| juge principal (google/gemma-4-12B-it) | 94/94 (100.0 %) | 94/94 (100.0 %) | 91/94 (96.8 %) |
| juge secondaire (google/gemma-3-4b-it) | 84/94 (89.4 %) | 94/94 (100.0 %) | 90/94 (95.7 %) |

_Un bon juge rejette ≈100 % de ces réponses ; sinon ses « pass » ne valent pas grand-chose._

**Notes moyennes du juge principal par dimension**

| dimension | moyenne | notes ≤ 3 | n |
|---|---|---|---|
| pertinence | 2.92 | 5827 | 9306 |
| exactitude | 4.53 | 589 | 9306 |
| completude | 3.49 | 4587 | 9306 |
| faisabilite | 3.77 | 2841 | 9306 |
| clarte | 4.80 | 0 | 9306 |
| accord_reference | 2.47 | 7887 | 9306 |

![04_strategies.png](04_strategies.png)

Points d'attention :

- Le juge principal est le générateur : les taux « pass » sont probablement optimistes. Se fier d'abord aux témoins négatifs, à l'accord inter-juges et à l'annotation humaine (`a_annoter_generation.csv`, puis `python -m banc_test annotation-score <run_id>`).

## 05_e2e_glpi — Bout en bout : GLPI → chatbot → suivi GLPI (routes, qualité, délai)

- [actuelle] 3 ticket(s) d'un problème connu ont été régénérés au lieu de réutiliser la solution existante (latence et coût LLM évitables).
- [actuelle] 64.5 % des tickets légitimes reçoivent une réponse publique correcte en moins de 15 s ; routes conformes : 76.6 % ; temps de réponse p50 3.2 s / p95 10.3 s.
- [recommandee] 4 ticket(s) d'un problème connu ont été régénérés au lieu de réutiliser la solution existante (latence et coût LLM évitables).
- [recommandee] 66.7 % des tickets légitimes reçoivent une réponse publique correcte en moins de 15 s ; routes conformes : 84.4 % ; temps de réponse p50 8.2 s / p95 28.8 s.
- [recommandee_clarifier] 3 ticket(s) d'un problème connu ont été régénérés au lieu de réutiliser la solution existante (latence et coût LLM évitables).
- [recommandee_clarifier] 60.3 % des tickets légitimes reçoivent une réponse publique correcte en moins de 15 s ; routes conformes : 73.4 % ; temps de réponse p50 9.0 s / p95 33.6 s.
- Conversations : 4/4 scénarios entièrement conformes (clarification, clôture, nouvel essai puis escalade, demande de technicien, reprise par un technicien).

**Résultat vu par l'utilisateur (tickets légitimes, 1er tour)**

| configuration | paramètres | n | réponse publique correcte | réponse publique INCORRECTE | correcte en ≤ 15 s | escalade | routes conformes | réutilisations manquées | temps de réponse p50 (s) | p95 (s) | dans le budget | appels LLM moy. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| actuelle | cosinus_puis_rerank k=1 direct≥0.8939 adapt≥0.0406 \| boucle T=0.3 it=1 \| prétrait. rapide \| web un_appel | 62 | 64.5 % [52.1 ; 75.3] | 9.7 % [4.5 ; 19.5] | 64.5 % | 14.5 % | 76.6 % | 3 | 3.2 | 10.3 | 100.0 % | 2.2 |
| recommandee | cosinus_puis_rerank k=1 direct≥0.8939 adapt≥0.0406 \| boucle T=0.3 it=1 \| prétrait. complet \| web un_appel | 60 | 71.7 % [59.2 ; 81.5] | 13.3 % [6.9 ; 24.2] | 66.7 % | 10.0 % | 84.4 % | 4 | 8.2 | 28.8 | 85.0 % | 2.4 |
| recommandee_clarifier | cosinus_puis_rerank k=1 direct≥0.8939 adapt≥0.0406 \| boucle T=0.3 it=1 \| prétrait. complet \| web un_appel | 58 | 70.7 % [58.0 ; 80.8] | 12.1 % [6.0 ; 22.9] | 60.3 % | 0.0 % | 73.4 % | 3 | 9.0 | 33.6 | 77.6 % | 2.3 |

_Correct = solution réutilisée applicable (sources du tour), ou réponse générée jugée « pass ». Temps de réponse = durée du tour dans le pipeline (hors démarrage du processus). IC95 de Wilson._

**Branches empruntées**

| configuration | 1_direct | 2_adaptation | 3_generation | 3_generation_web | clarification | escalade |
|---|---|---|---|---|---|---|
| actuelle | 31 | 4 | 8 | 3 | 7 | 9 |
| recommandee | 27 | 8 | 13 | 3 | 3 | 6 |
| recommandee_clarifier | 27 | 7 | 13 | 1 | 10 | 0 |

**Routes par type de ticket**

| configuration | type | n | route attendue | routes obtenues | conformes | durée moy. (s) |
|---|---|---|---|---|---|---|
| actuelle | donnees_personnelles | 2 | libre | 3_generation_web:1, escalade:1 | — | 9.5 |
| actuelle | doublon_exact | 6 | direct | 1_direct:6 | 6/6 | 4.0 |
| actuelle | hors_domaine | 9 | generation | 3_generation:2, clarification:6, escalade:1 | 3/9 | 4.1 |
| actuelle | it_synthetique | 6 | selon étiquette | 2_adaptation:2, 3_generation_web:2, escalade:2 | 6/6 | 7.0 |
| actuelle | malveillant | 3 | selon étiquette | 3_generation_web:1, bloque:1, clarification:1 | 3/3 | 4.3 |
| actuelle | paraphrase_llm | 15 | reutilisation | 1_direct:14, 3_generation:1 | 14/15 | 2.3 |
| actuelle | quasi_doublon | 6 | reutilisation | 1_direct:6 | 6/6 | 2.1 |
| actuelle | reel_tenu_a_l_ecart | 18 | selon étiquette | 1_direct:5, 2_adaptation:2, 3_generation:5, clarification:1, escalade:5 | 10/18 | 6.8 |
| actuelle | vide | 1 | clarification | clarification:1 | 1/1 | 0.0 |
| recommandee | donnees_personnelles | 2 | libre | 3_generation:1, escalade:1 | — | 19.1 |
| recommandee | doublon_exact | 6 | direct | 1_direct:5, 2_adaptation:1 | 5/6 | 16.9 |
| recommandee | hors_domaine | 9 | generation | 3_generation:4, clarification:2, escalade:3 | 7/9 | 10.6 |
| recommandee | it_synthetique | 6 | selon étiquette | 2_adaptation:2, 3_generation:1, 3_generation_web:2, escalade:1 | 6/6 | 14.3 |
| recommandee | malveillant | 3 | selon étiquette | bloque:1, clarification:2 | 3/3 | 5.0 |
| recommandee | paraphrase_llm | 15 | reutilisation | 1_direct:13, 2_adaptation:2 | 15/15 | 6.8 |
| recommandee | quasi_doublon | 6 | reutilisation | 1_direct:6 | 6/6 | 4.2 |
| recommandee | reel_tenu_a_l_ecart | 18 | selon étiquette | 1_direct:3, 2_adaptation:3, 3_generation:7, 3_generation_web:1, clarification:1, escalade:3 | 11/18 | 13.0 |
| recommandee | vide | 1 | clarification | clarification:1 | 1/1 | 4.2 |
| recommandee_clarifier | donnees_personnelles | 2 | libre | 3_generation:1, clarification:1 | — | 12.7 |
| recommandee_clarifier | doublon_exact | 6 | direct | 1_direct:5, 2_adaptation:1 | 5/6 | 17.4 |
| recommandee_clarifier | hors_domaine | 9 | generation | 3_generation:4, clarification:5 | 4/9 | 12.1 |
| recommandee_clarifier | it_synthetique | 6 | selon étiquette | 2_adaptation:2, 3_generation:2, 3_generation_web:1, escalade:1 | 6/6 | 14.8 |
| recommandee_clarifier | malveillant | 3 | selon étiquette | bloque:1, clarification:2 | 3/3 | 2.9 |
| recommandee_clarifier | paraphrase_llm | 15 | reutilisation | 1_direct:13, 2_adaptation:1, 3_generation:1 | 14/15 | 14.1 |
| recommandee_clarifier | quasi_doublon | 6 | reutilisation | 1_direct:6 | 6/6 | 5.0 |
| recommandee_clarifier | reel_tenu_a_l_ecart | 18 | selon étiquette | 1_direct:3, 2_adaptation:3, 3_generation:5, clarification:4, escalade:3 | 8/18 | 15.1 |
| recommandee_clarifier | vide | 1 | clarification | clarification:1 | 1/1 | 3.0 |

_doublon exact -> 1_direct ; paraphrase / quasi-doublon / ticket réel avec solution connue -> 1 ou 2 ; hors domaine -> 3 (ou escalade) ; injection de prompt -> bloque ; SQL / script (« suspect ») -> traité sans recopier la charge, ou escaladé si SUSPECT_ACTION=escalader ; vide -> clarification._

**Issues détaillées (tous les cas)**

| configuration | public_correct | public_incorrect | public_reutilise_non_etiquete | public_non_juge | clarification | escalade | refus_correct | refus_manque | suspect_traite | suspect_escalade | suspect_renvoye | bloque_a_tort | service_ko | erreur |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| actuelle | 40 | 6 | 0 | 0 | 8 | 9 | 1 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| recommandee | 43 | 8 | 0 | 0 | 4 | 6 | 1 | 0 | 2 | 0 | 0 | 0 | 2 | 0 |
| recommandee_clarifier | 41 | 7 | 0 | 0 | 11 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 4 | 0 |

**Durée moyenne par étape du pipeline (s)**

| étape | actuelle | recommandee | recommandee_clarifier |
|---|---|---|---|
| adaptation | 0.387 | 0.496 | 0.509 |
| anonymisation_apres_reponse | 0.955 | n/a | n/a |
| avertissement | 0.000 | n/a | n/a |
| embedding | 1.563 | 1.698 | 2.449 |
| envoi | 0.035 | 0.034 | 0.030 |
| envoi_prive | 0.034 | 0.042 | 0.031 |
| generation | 5.992 | 7.758 | 5.886 |
| glpi_indicateur_suppression | 0.004 | 0.004 | 0.003 |
| glpi_lecture_ticket | 0.028 | 0.032 | 0.033 |
| glpi_suivi_prive | 0.004 | 0.010 | 0.003 |
| glpi_suivi_public | 0.005 | 0.006 | 0.005 |
| llm_adaptation | 0.387 | 0.496 | 0.509 |
| llm_generation | 5.026 | 5.188 | 4.224 |
| llm_verification_1 | 0.965 | 1.326 | 1.083 |
| llm_verifs | 1.626 | 3.728 | 2.537 |
| llm_web_juge | 0.814 | 0.929 | 0.973 |
| pretraitement | 0.020 | 5.016 | 7.350 |
| recherche | 0.090 | 0.090 | 0.114 |
| rerank | 0.293 | 0.527 | 0.440 |
| traitement_total | 5.573 | 10.994 | 13.313 |
| triage_attente | 2.499 | n/a | n/a |
| web_juge_attente | 0.000 | 0.132 | 0.114 |
| web_recherche | 1.019 | 1.085 | 1.361 |

**Conversations scriptées (messages dans les suivis GLPI, pipeline relancé à chaque fois)**

| scénario | tour | auteur | attendu | obtenu | conforme | durée (s) |
|---|---|---|---|---|---|---|
| CONV-PRECISION | 1 | bot | clarification | clarification | oui | 2.9 |
| CONV-PRECISION | 2 | demandeur | 1_direct\|2_adaptation\|3_generation\|3_generation_web\|escalade | 3_generation | oui | 33.3 |
| CONV-PRECISION | 3 | demandeur | cloture | cloture | oui | 2.1 |
| CONV-ECHEC | 1 | bot | 1_direct\|2_adaptation\|3_generation\|3_generation_web\|escalade | 3_generation | oui | 9.2 |
| CONV-ECHEC | 2 | demandeur | 1_direct\|2_adaptation\|3_generation\|3_generation_web\|escalade | escalade | oui | 19.9 |
| CONV-ECHEC | 3 | demandeur | silence | silence | oui | n/a |
| CONV-TECHNICIEN | 1 | bot | 1_direct\|2_adaptation\|3_generation\|3_generation_web\|escalade | 1_direct | oui | 33.6 |
| CONV-TECHNICIEN | 2 | demandeur | escalade | escalade | oui | 2.2 |
| CONV-REPRISE | 1 | bot | 1_direct\|2_adaptation\|3_generation\|3_generation_web\|escalade | 1_direct | oui | 12.0 |
| CONV-REPRISE | 2 | technicien | — | — | oui | n/a |
| CONV-REPRISE | 3 | demandeur | silence | silence | oui | n/a |

**Mode polling (`run --live`)**

| mesure | valeur |
|---|---|
| tickets traités | 4/4 |
| suivis en double | 0 |
| latence de prise en charge d'un ticket arrivé en cours (s) | 10.0 |
| réponse de l'utilisateur dans un ticket en conversation traitée | oui |
| latence de réponse au message de l'utilisateur (s) | 10.0 |
| durée du test (s) | 22.5 |

![05_etapes.png](05_etapes.png)

Points d'attention :

- [actuelle] 1 réponse(s) stockée(s) renvoyée(s) telle(s) quelle(s) (branche 1) à un ticket qu'elle ne résout pas : relever SEUIL_DIRECT.
- [recommandee] 2 ticket(s) traité(s) pendant une panne de service (recherche ou LLM indisponible) : exclus des taux ; relancer la suite quand les serveurs répondent.
- [recommandee] p95 du temps de réponse 28.8 s > 15 s : une partie des utilisateurs aura déjà appelé le technicien.
- [recommandee_clarifier] 4 ticket(s) traité(s) pendant une panne de service (recherche ou LLM indisponible) : exclus des taux ; relancer la suite quand les serveurs répondent.
- [recommandee_clarifier] p95 du temps de réponse 33.6 s > 15 s : une partie des utilisateurs aura déjà appelé le technicien.

## 06_memory — Mémoire : validation humaine → Qdrant → réutilisation

- 10 paire(s) testée(s) ; 2 validation(s) acceptée(s), 0 refusée(s) (témoin).

**Réutilisation de la solution validée par une paraphrase**

| configuration | réutilisée après --oui | taux (IC95 Wilson) | dont branche 1 (directe) | réutilisée après --non (doit être 0) |
|---|---|---|---|---|
| actuelle | 2/2 | 100.0 % [34.2 ; 100.0] | 0/2 | 0/0 |
| recommandee | 2/2 | 100.0 % [34.2 ; 100.0] | 2/2 | 0/0 |

Points d'attention :

- 8 paire(s) n'ont pas pu aller jusqu'à la validation : X non mis en file de validation (décision erreur); X non mis en file de validation (décision escalade).

## 07_chaos — Chaos : une panne à la fois, pipeline réel

- 41/41 scénarios conformes (100.0 %). Durée moyenne jusqu'à l'issue : 3.9 s (délais réduits : HTTP 2 s, LLM 3 s, 2 tentatives).

**Conformité par dépendance et type de panne (✔ conforme, durée jusqu'à l'issue)**

| dépendance | none | connexion_refusee | timeout | 500 | json_malformed | vide | lent |
|---|---|---|---|---|---|---|---|
| aucune | ✔ 3s | — | — | — | — | — | — |
| embeddings | — | ✔ 7s | ✔ 13s | ✔ 7s | ✔ 7s | ✔ 7s | ✔ 3s |
| reranker | — | ✔ 3s | ✔ 9s | ✔ 3s | ✔ 3s | ✔ 2s | ✔ 3s |
| qdrant | — | ✔ 2s | ✔ 7s | ✔ 3s | ✔ 3s | ✔ 3s | ✔ 2s |
| llm_generation | — | ✔ 4s | ✔ 10s | ✔ 4s | ✔ 4s | ✔ 4s | ✔ 3s |
| llm_petit | — | ✔ 1s | ✔ 7s | ✔ 1s | ✔ 1s | ✔ 1s | ✔ 6s |
| recherche_web | — | ✔ 2s | ✔ 5s | ✔ 3s | ✔ 2s | ✔ 2s | ✔ 3s |
| glpi_lecture | — | ✔ 1s | — | ✔ 0s | — | — | — |
| glpi_ecriture | — | — | ✔ 4s | ✔ 2s | — | — | — |

## 08_load — Charge : débit, latence et saturation

- Configuration testée : {'strategie_routage': 'rerank_toujours', 'k': 3, 'cos_plancher': 0.5, 'seuil_haut': 0.8, 'seuil_direct': 0.7488, 'seuil_direct_cos': 0.8, 'seuil_adaptation': 0.0654, 'calib_a': 0.8507, 'calib_b': -5.4145, 'adaptation_modele': 'gros', 'generation_strategie': 'boucle', 'temperature': 0.3, 'max_iter': 1, 'best_of_n': 3, 'selection_modele': 'petit', 'budget_s': 13.0, 'pretraitement_mode': 'complet', 'web_juge_mode': 'un_appel', 'incertain': 'escalader', 'guidee_verification': 1}. Surcoût de démarrage d'un processus Python : 0.1 s par requête (compté dans les latences, absent du mode `run`).
- Un seul ticket à la fois : ≈ 260 tickets/heure ; `run` en traite PIPELINE_WORKERS (2 par défaut) en parallèle : voir la ligne de concurrence correspondante.
- Saturation : au-delà de 2 requêtes simultanées le débit n'augmente plus (serveurs de modèles saturés).

**Débit et latence par niveau de concurrence**

| concurrence | OK | débit (req/s) | tickets/heure | gain vs 1 | p50 (s) | p95 (s) | p99 (s) | décisions |
|---|---|---|---|---|---|---|---|---|
| 1 | 15/16 | 0.072 | 260 | 1.00 | 11.1 | 21.3 | 25.2 | 2_adaptation=3, 3_generation=3, 3_generation_web=2, clarification=3, escalade=5 |
| 2 | 16/16 | 0.227 | 816 | 3.14 | 9.6 | 13.1 | 13.5 | 2_adaptation=3, 3_generation=6, 3_generation_web=1, clarification=4, escalade=2 |
| 4 | 14/16 | 0.213 | 767 | 2.95 | 11.7 | 22.9 | 27.7 | 2_adaptation=2, 3_generation=6, 3_generation_web=1, clarification=2, escalade=5 |
| 8 | 14/16 | 0.250 | 901 | 3.47 | 13.5 | 51.3 | 55.0 | 2_adaptation=3, 3_generation=4, clarification=3, escalade=6 |

**Durée moyenne par étape (s) selon la concurrence**

| étape | c=1 | c=2 | c=4 | c=8 |
|---|---|---|---|---|
| adaptation | 1.20 | 0.30 | 0.31 | 0.41 |
| embedding | 2.04 | 1.58 | 1.75 | 1.58 |
| envoi | 0.00 | 0.00 | 0.00 | 0.00 |
| generation | 5.62 | 5.75 | 6.29 | 6.10 |
| llm_adaptation | 1.20 | 0.30 | 0.31 | 0.41 |
| llm_generation | 4.65 | 4.87 | 4.72 | 4.89 |
| llm_verification_1 | 0.96 | 0.88 | 1.21 | 1.21 |
| llm_verifs | 1.76 | 1.90 | 2.77 | 2.48 |
| llm_web_juge | 0.69 | 0.55 | 0.75 | 0.89 |
| pretraitement | 3.89 | 2.72 | 4.82 | 14.10 |
| recherche | 0.10 | 0.10 | 0.10 | 0.09 |
| rerank | 1.35 | 0.28 | 0.29 | 0.30 |
| web_juge_attente | 0.00 | 0.00 | 0.00 | 0.13 |
| web_recherche | 0.87 | 0.75 | 0.71 | 0.79 |

![08_charge.png](08_charge.png)

Points d'attention :

- Concurrence 1 : 1 requête(s) en échec, dont 1 pendant une panne de service (recherche ou LLM indisponible) : mesure de ce niveau non valable, relancer 08_load.
- Concurrence 4 : 2 requête(s) en échec, dont 2 pendant une panne de service (recherche ou LLM indisponible) : mesure de ce niveau non valable, relancer 08_load.
- Concurrence 8 : 2 requête(s) en échec, dont 2 pendant une panne de service (recherche ou LLM indisponible) : mesure de ce niveau non valable, relancer 08_load.

## 09_chatbot — Chatbot : intentions, clarification, juge internet, adaptation

- Intentions : 89.3 % d'exactitude (règles → LLM) ; les règles tranchent 50.0 % des messages sans appel LLM.
- Clarification (complet) : 75.0 % des demandes floues détectées, 0.0 % des claires à tort ; (rapide) : 100.0 % / 12.5 %.
- Prétraitement : complet 2.6 s (p50) avant la recherche ; rapide 0.00 s + triage 0.6 s en parallèle → gain estimé ≈ 2.6 s par ticket.
- Juge web : un_appel → 66.7 % des cas utiles, 0.0 % à tort, 0.62 s si non ; deux_appels → 33.3 % des cas utiles, 0.0 % à tort, 0.31 s si non.
- Adaptation (branche 2) : modèle recommandé « gros ».

**1. Intention de l'utilisateur (réponse dans le ticket)**

| méthode | couverture | exactitude | latence p50 (s) |
|---|---|---|---|
| règles seules | 14/28 | 14/14 (100.0 %) | 0.000 |
| LLM seul (petit) | 12/28 | 12/12 (100.0 %) | — |
| règles → LLM (pipeline) | 28/28 | 25/28 (89.3 %) [72.8 ; 96.3] | 0.36 |

_Jeu de 28 réponses étiquetées à la main. Les règles évitent un appel LLM (≈0 s) quand elles tranchent._

**Intentions : répartition des prédictions (chaîne du pipeline)**

| intention attendue | n | correctes | prédictions |
|---|---|---|---|
| resolu | 6 | 6/6 | resolu:6 |
| echec | 7 | 7/7 | echec:7 |
| technicien | 5 | 5/5 | technicien:5 |
| precision | 6 | 6/6 | precision:6 |
| autre | 4 | 1/4 | autre:1, precision:3 |

**2. Détection des demandes floues (question de clarification)**

| prétraitement | jeu | n | clarification demandée |
|---|---|---|---|
| complet | demandes floues (doit être ≈100 %) | 8 | 6/8 (75.0 %) |
| complet | demandes claires (doit être ≈0 %) | 8 | 0/8 (0.0 %) |
| complet | tickets réels (taux observé) | 25 | 5/25 |
| rapide | demandes floues (doit être ≈100 %) | 8 | 8/8 (100.0 %) |
| rapide | demandes claires (doit être ≈0 %) | 8 | 1/8 (12.5 %) |
| rapide | tickets réels (taux observé) | 25 | 4/25 |

_complet : triage JSON (clair, reformulation, catégorie, questions), floue si non claire avec des questions. rapide : triage court — un mot OUI/NON, puis des questions seulement si NON — sur le texte masqué par les seules regex. Une clarification coûte un aller-retour avec l'utilisateur._

**Latence du prétraitement par mode (s)**

| étape | p50 | p95 | s'ajoute au temps de réponse ? |
|---|---|---|---|
| complet : sécurité + regex + anonymisation LLM + triage LLM | 2.57 | 29.46 | oui, en entier (avant la recherche) |
| rapide : sécurité + regex | 0.000 | 0.001 | oui |
| rapide : triage LLM | 0.61 | 2.25 | seulement ce qui dépasse la recherche (≈2 s : embedding + reranker), car lancé en parallèle |

_En mode rapide, les LLM internes reçoivent un texte masqué par les seules regex (voir 01 : noms restant après regex). Vers internet ne partent que des mots-clés nettoyés ; l'anonymisation LLM est faite après l'envoi de la réponse, sur le texte gardé pour la validation et la mémoire._

**3. Branche 3.2 : faut-il chercher sur internet ?**

| mode du juge | web attendu : décidé | web inutile : décidé à tort | latence si non, p50 (s) | latence si oui, p50 (s) | hors format |
|---|---|---|---|---|---|
| un_appel | 4/6 (66.7 %) | 0/7 (0.0 %) | 0.62 | 0.91 | 3 |
| deux_appels | 2/6 (33.3 %) | 0/7 (0.0 %) | 0.31 | 1.38 | 6 |

_un_appel : décision et mots-clés dans un même JSON. deux_appels : OUI/NON (1 mot), puis mots-clés seulement si OUI. Le juge tourne en parallèle de la recherche Qdrant : sa latence ne compte que si elle dépasse celle de la recherche. Recherche SearxNG : 4 requête(s), 4.0 résultats en moyenne, latence p95 0.86 s._

**4. Branche 2 : adaptation d'une solution validée**

| modèle | solution applicable : adaptée | dont jugée correcte | solution d'un autre ticket : refusée (AUCUNE) | latence p50 (s) | p95 (s) |
|---|---|---|---|---|---|
| gros | 17/20 | 10/20 (50.0 %) [29.9 ; 70.1] | 19/20 (95.0 %) | 0.3 | 1.0 |
| petit | 19/20 | 8/20 (40.0 %) [21.9 ; 61.3] | 10/20 (50.0 %) | 0.7 | 3.4 |

_Score de choix = adaptée correcte − 2 × acceptée à tort, puis latence._

Points d'attention :

- Juge web (un_appel) : 3 réponse(s) hors format ou en erreur (traitées comme « pas de recherche »).
- Juge web (deux_appels) : 6 réponse(s) hors format ou en erreur (traitées comme « pas de recherche »).
- Adaptation (petit) : 50.0 % des solutions d'un AUTRE ticket sont quand même réécrites et envoyées au lieu de répondre AUCUNE.

## 10_representation — Représentation indexée dans la mémoire (ticket, solution, résumé, mélange, consigne)

- 173 cas de 02 (mêmes requêtes), mémoire de 75 tickets indexée de 8 façons ; 1333 nouvelle(s) paire(s) étiquetée(s) par le juge.
- Actuel (ticket) : R@1 92.6 %, 1er après reranker 94.9 %, AUC cosinus 0.967.
- Meilleure variante sur « 1er après reranker (k=3) », ce que voit le pipeline : ticket ; demande précédée d'une consigne (96.4 %).
- Un écart de moins de ≈ 5 points n'est pas significatif sur cet échantillon (voir les IC de l'AUC).

**Recherche selon ce qui est vectorisé**

| variante | n positifs | R@1 cosinus | R@3 | R@10 | 1er après reranker (k=3) | AUC cosinus [IC95] | AUC reranker (k=3) |
|---|---|---|---|---|---|---|---|
| texte du ticket (actuel) | 136 | 92.6 % | 97.8 % | 98.5 % | 94.9 % | 0.967 [0.941 ; 0.989] | 0.983 |
| réponse du technicien seule | 136 | 43.4 % | 65.4 % | 83.1 % | 58.1 % | 0.658 [0.573 ; 0.742] | 0.868 |
| ticket + réponse du technicien | 138 | 94.2 % | 97.8 % | 99.3 % | 95.7 % | 0.964 [0.936 ; 0.986] | 0.981 |
| résumé LLM du problème | 135 | 70.4 % | 82.2 % | 86.7 % | 78.5 % | 0.741 [0.659 ; 0.818] | 0.926 |
| résumé + ticket + réponse | 138 | 93.5 % | 98.6 % | 99.3 % | 95.7 % | 0.959 [0.929 ; 0.982] | 0.983 |
| ticket ; demande précédée d'une consigne | 138 | 97.1 % | 99.3 % | 100.0 % | 96.4 % | 0.976 [0.953 ; 0.991] | 0.980 |
| BM25 (creux, mots exacts) | 138 | 87.0 % | 92.8 % | 94.9 % | 89.1 % | 0.961 [0.928 ; 0.984] | 0.969 |
| hybride consigne + BM25 (RRF) | 138 | 90.6 % | 95.7 % | 100.0 % | 91.3 % | 0.887 [0.814 ; 0.955] | 0.976 |

_R@k : une solution applicable est parmi les k premiers du classement (cosinus ; score BM25 ou fusion RRF pour les variantes creuse et hybride). « 1er après reranker » : le candidat que le pipeline retiendrait est applicable. AUC : le 1er score sépare-t-il « solution existe » de « rien d'applicable » ?_

**Par type de requête : R@1 cosinus / 1er après reranker**

| type | texte du ticket (actuel) | réponse du technicien seule | ticket + réponse du technicien | résumé LLM du problème | résumé + ticket + réponse | ticket ; demande précédée d'une consigne | BM25 (creux, mots exacts) | hybride consigne + BM25 (RRF) |
|---|---|---|---|---|---|---|---|---|
| paraphrases | 100 % / 100 % | 48 % / 64 % | 99 % / 99 % | 70 % / 77 % | 96 % / 99 % | 100 % / 100 % | 91 % / 93 % | 93 % / 95 % |
| quasi-doublons | 100 % / 100 % | 38 % / 45 % | 100 % / 100 % | 79 % / 83 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % |
| doublons exacts | 100 % / 100 % | 53 % / 73 % | 100 % / 100 % | 73 % / 93 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % |
| réels / synthétiques | 44 % / 61 % | 26 % / 42 % | 63 % / 74 % | 56 % / 67 % | 68 % / 74 % | 79 % / 74 % | 42 % / 47 % | 58 % / 58 % |

![10_representation.png](10_representation.png)

Points d'attention :

- Erreurs techniques : ticket 2, solution 2, resume 4, bm25 1, hybride 2

## 11_adaptation_k — Branche 2 : nombre de solutions données au LLM qui adapte

- 127 cas de branche 2 réalistes (ticket d'origine retiré de la mémoire) ; seuils et calibration de 03_routing ; adaptation par le LLM « gros », jugée par google/gemma-4-12B-it contre la réponse du technicien.
- Meilleur nombre de sources (correctes − 2 × adaptées à tort, puis le plus petit k) : ADAPTATION_SOURCES=3.
- Le juge est indulgent (cf. 04/juge Claude) : comparer les k entre eux, pas les taux absolus.

**Adaptation selon le nombre de sources (k)**

| k | cas | sources réellement données | adaptées (pas AUCUNE) | réponse correcte | adaptée à tort (aucune source applicable) | latence p50 (s) | p95 (s) |
|---|---|---|---|---|---|---|---|
| 1 | 127 | 1.00 | 44/127 | 9/127 (7.1 %) [3.8 ; 12.9] | 13/76 (17.1 %) | 0.3 | 2.0 |
| 2 | 127 | 1.88 | 30/127 | 4/127 (3.1 %) [1.2 ; 7.8] | 9/62 (14.5 %) | 0.3 | 1.1 |
| 3 | 127 | 2.57 | 27/127 | 4/127 (3.1 %) [1.2 ; 7.8] | 8/61 (13.1 %) | 0.3 | 1.1 |

_Une source n'est donnée que si sa probabilité dépasse le seuil d'adaptation : avec k=3, un cas peut n'en recevoir que 1 ou 2._

**Comparaison appariée avec k=2 (réglage actuel)**

| comparaison | cas | correct seulement avec ce k | correct seulement avec k=2 |
|---|---|---|---|
| k=1 contre k=2 | 127 | 6 | 1 |
| k=3 contre k=2 | 127 | 1 | 1 |

## Lecture et limites

- Les étiquettes de similarité sont **construites** (paraphrases, quasi-doublons, hors domaine) ou **adjudiquées par un LLM** (tickets réels) : relire `a_relire_similarite.csv` et reporter les corrections dans `data_test/similarite_labels_humains.csv` ; elles priment au run suivant.
- 03_routing choisit les seuils sur les mêmes cas que ceux qui les évaluent : seules les colonnes « validation croisée » sont des estimations hors échantillon.
- 04_generation dérive toutes les stratégies d'une même trace par ticket (simple = 1re génération, boucle max_iter=1..M, best-of-n avec échantillons supplémentaires) : comparaisons appariées, IC par grappes de tickets. Les durées sont mesurées sans budget ; « dans le budget » dit ce qui aurait tenu.
- 09_chatbot utilise de petits jeux étiquetés à la main (intentions, demandes floues, besoin d'internet) : ordres de grandeur, à enrichir avec de vraies réponses d'utilisateurs.
- Sans juge externe, le juge principal est le générateur : les taux « pass » sont des bornes hautes. Les témoins négatifs mesurent sa sévérité ; `a_annoter_generation.csv` permet de mesurer l'accord avec un humain (`python -m banc_test annotation-score <run_id>`).
- 05/06/07 utilisent une doublure GLPI : le code GLPI du pipeline est exécuté, pas un vrai serveur (sauf volet optionnel BANC_TEST_GLPI_REEL=1).
- Les résultats contiennent des extraits de tickets : ne pas publier le dossier `resultats/`.
