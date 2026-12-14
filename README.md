# Assistant de support GLPI — recherche de tickets résolus, LLM et banc de test

Un assistant qui répond seul aux tickets GLPI simples, **en moins de 15 s** : il retrouve d'abord la solution d'un
ticket déjà résolu (mémoire Qdrant), l'adapte si le problème est seulement proche, et sinon génère une réponse vérifiée ;
une réponse non fiable est transmise au technicien. Le dépôt contient aussi le **banc de test** qui a servi à choisir
chaque réglage, et les résultats finaux.

## Le pipeline final en bref

```
GLPI (nouveau ticket, ou réponse de l'utilisateur dans un ticket)        ← interrogé toutes les 5 s
  → message « ⏳ L'assistant analyse votre demande… » (sans mail) + barre de progression (plugin GLPI)
  → prétraitement rapide : règles de sécurité (attaque → ticket bloqué), masquage des données personnelles par regex,
    tri « demande claire ? » par le petit LLM en parallèle de la recherche
  → embedding de la demande AVEC consigne de recherche → Qdrant (cosinus, 1 candidat) → reranker → probabilité p
  ├─ p ≥ 0,89  branche 1 : solution du technicien renvoyée telle quelle, sans LLM           (~2-3 s)
  ├─ p ≥ 0,04  branche 2 : le gros LLM adapte la solution (ou répond AUCUNE → branche 3)    (~2-3 s)
  └─ sinon     question de clarification si la demande est floue, sinon branche 3 :
               internet si utile (mots-clés seulement) → génération (gros LLM, T = 0,3)
               → vérification (petit LLM) → 1 correction → fiable ? publiée : transmise au technicien (~9 s)
  → réponse publiée dans le ticket ; anonymisation LLM après l'envoi, avant tout stockage
  → l'utilisateur répond : « ça marche » → résolu ; « toujours pareil » → autre essai puis technicien ;
    « je veux un technicien » → escalade ; un technicien écrit → l'assistant se retire
  → un technicien valide la réponse dans GLPI (bouton « Ajouter à la mémoire ») → elle enrichit la mémoire Qdrant
```

Tous les réglages retenus sont dans [`meilleur_pipeline.env`](meilleur_pipeline.env), chacun justifié par le banc de test.
Résultats sur le banc (≈ 65 tickets, vrais serveurs de modèles) : temps de réponse médian 3 s, 95 % en moins de 11 s,
aucun au-delà de 15 s ; 40 réponses correctes, 6 incorrectes, 9 transmises au technicien ; réutilisation de la mémoire :
précision 0,94, F1 0,89. Limites : la génération seule ne donne qu'environ 10 % de réponses vraiment bonnes (juge Claude
Haiku), la valeur vient de la mémoire de tickets résolus ; voir [`resultats_finaux/`](resultats_finaux/) et le notebook.

## Contenu du dépôt

| chemin | rôle |
|---|---|
| `pipeline_glpi.py` | le service : surveille GLPI, appelle le chatbot, publie les réponses, gère conversations, validation et mémoire |
| `chatbot.py` | le chatbot, indépendant de GLPI : recherche, routage (branches 1 / 2 / 3), génération, clarification, conversation |
| `pretraitement.py` | sécurité (injections, SQL, scripts), anonymisation (regex + petit LLM), tri de la demande |
| `recherche_web.py` | branche internet : juge « faut-il chercher ? » et client SearxNG (seuls des mots-clés sortent) |
| `ingestqdrant.py` | remplit la mémoire `tickets_resolus` avec des tickets résolus et la solution du technicien |
| `glpi_plugin/assistantia/` | plugin GLPI : barre de progression en direct, boutons de validation pour les techniciens |
| `Dockerfile`, `docker-compose.yml`, `deploiement/` | installation avec Docker : service, Qdrant, SearxNG, GLPI de démonstration, script du plugin |
| `meilleur_pipeline.env` | réglages du pipeline final (à charger par-dessus `.env`) |
| `banc_test/`, `tests_banc_test/` | banc de test (11 suites, voir plus bas) et tests unitaires |
| `resultats_finaux/` | rapport du dernier run complet du banc, ses graphiques, résumé du jugement par Claude Haiku |
| `analyse/` | notebook d'analyse commenté (`analyse_resultats.ipynb`), figures pour les slides, scripts qui les génèrent |
| `bench_boucle.py`, `simtest.py`, `glpitest.py` | anciens scripts d'expérimentation (boucle LLM, similarité, comptes GLPI de test) |

## Installation

Deux façons d'installer, mêmes prérequis :

- **avec Docker** (recommandé pour déployer chez un service informatique) : tout s'installe en quelques commandes ;
- **sans Docker** (développement, banc de test, notebook) : environnement Python sur la machine.

### Ce qu'il faut avant de commencer

| élément | rôle | remarque |
|---|---|---|
| **GLPI** 11 ou 12 | les tickets | API REST activée (Configuration > Générale > API) |
| **un client API GLPI** | fournit l'**App-Token** | Configuration > Générale > API > Ajouter un client API |
| **un compte GLPI pour le bot** | lit les tickets, publie les réponses | profil technicien (lire tous les tickets, ajouter des suivis publics et privés) ; son **User-Token** est dans Préférences > Clés d'accès distant |
| **4 serveurs de modèles** compatibles OpenAI | recherche et génération | embeddings `BAAI/bge-multilingual-gemma2`, reranker `BAAI/bge-reranker-v2-gemma` (`/rerank`), gros LLM (Gemma 3 27B), petit LLM (Gemma 3 4B) ; à l'université : **VPN** ou réseau interne |
| **un CSV de tickets résolus** | remplit la mémoire | une colonne demande, une colonne solution du technicien (voir plus bas) |
| SearxNG (facultatif) | recherche internet | fourni par le `docker-compose.yml` (`--profile web`) |

Pas de GPU : les modèles tournent sur leurs serveurs. Le service lui-même est léger (Python, un processus).

### Configurer `.env`

```bash
git clone git@github.com:trk376/projet_TAL.git && cd projet_TAL
cp .env.example .env && chmod 600 .env
```

À renseigner dans `.env` (ignoré par Git ; ne jamais le partager) :

| variable | valeur |
|---|---|
| `GLPI_URL` | adresse de l'API, ex. `https://glpi.mon-univ.fr/apirest.php` |
| `GLPI_APP_TOKEN`, `GLPI_USER_TOKEN` | jetons du client API et du compte du bot |
| `EMBED_URL`, `EMBED_MODEL` | serveur et modèle d'embeddings |
| `RERANK_URL`, `RERANK_MODEL` | serveur et modèle du reranker |
| `GENERATION_LLM_BASE_URL`, `GENERATION_LLM_MODEL` | gros LLM |
| `SMALL_LLM_BASE_URL`, `SMALL_LLM_MODEL` | petit LLM |
| `WEB_SEARCH_URL` | SearxNG (vide = pas de recherche internet) |
| `DOCKER_GLPI_URL` | **avec Docker seulement** : GLPI vu depuis le conteneur (voir ci-dessous) |

Les réglages du pipeline (seuils, stratégies, mode rapide…) n'ont pas à être touchés : ils sont dans
[`meilleur_pipeline.env`](meilleur_pipeline.env), chargé par-dessus `.env`. Toutes les variables sont détaillées
plus bas (« Détails : variables de configuration »).

### Préparer les tickets résolus (la mémoire)

La qualité des réponses vient surtout de cette mémoire : y mettre les tickets réellement résolus, avec la solution
écrite par le technicien. CSV en UTF-8, une ligne par ticket :

```csv
id,probleme,solution
1042,"Outlook ne synchronise plus mes mails depuis ce matin","Supprimer puis recréer le profil Outlook…"
```

- `probleme` : titre + description de la demande ; `solution` : ce que le technicien a fait (les lignes sans
  solution sont ignorées). D'autres noms de colonnes se choisissent avec `--column`, `--solution-column`, `--id-column`.
- Éviter les « solutions » qui n'en sont pas (« je passe vous voir », « merci de m'indiquer vos disponibilités ») :
  elles seraient renvoyées telles quelles à une demande identique.
- `--anonymiser` masque les noms et données personnelles (regex + petit LLM) du ticket et de la solution avant
  stockage ; recommandé si le CSV n'est pas déjà anonymisé.
- Sans `--solution-column`, l'ancien mode fait écrire la solution par le LLM (déconseillé en production).

### Option A : avec Docker (recommandé pour déployer)

Il faut Docker (avec `docker compose`) sur une machine qui joint GLPI et les serveurs de modèles.

1. **Adresse de GLPI vue depuis le conteneur** : ajouter dans `.env`
   - GLPI sur un serveur : `DOCKER_GLPI_URL=https://glpi.mon-univ.fr/apirest.php`
   - GLPI sur la même machine (port 8081) : `DOCKER_GLPI_URL=http://host.docker.internal:8081/apirest.php`
2. **Construire et vérifier** :
   ```bash
   docker compose build
   docker compose run --rm assistant python pipeline_glpi.py verifier-glpi   # GLPI joignable, jetons valides ?
   docker compose up -d qdrant
   docker compose run --rm assistant python -m banc_test smoke              # Qdrant et modèles répondent ?
   ```
3. **Remplir la mémoire** (CSV déposé dans le dossier `donnees/` du projet) :
   ```bash
   docker compose run --rm assistant python ingestqdrant.py \
     --dataset /donnees/tickets_resolus.csv --solution-column solution --anonymiser
   ```
4. **Démarrer** (le service et Qdrant redémarrent seuls après une panne ou un redémarrage) :
   ```bash
   docker compose up -d
   docker compose logs -f assistant          # journaux ; Ctrl+C quitte l'affichage seulement
   ```
5. **Installer le plugin GLPI** (étape suivante).

| service | rôle | lancé par |
|---|---|---|
| `assistant` | le service (`pipeline_glpi.py run --live`) avec les réglages de `meilleur_pipeline.env` | `docker compose up -d` |
| `qdrant` | la mémoire ; données dans le volume `qdrant-data` | `docker compose up -d` |
| `searxng` | recherche internet ; mettre `WEB_SEARCH_URL=http://searxng:8080` dans `.env` | `docker compose --profile web up -d` |
| `glpi`, `glpi-db` | un GLPI de démonstration (port 8081), à installer ensuite dans le navigateur | `docker compose --profile glpi up -d` |

La file de validation et les journaux sont dans le volume `assistant-data`. Commandes utiles :
`docker compose exec assistant python pipeline_glpi.py en-attente`, `… historique <ticket>`,
`docker compose restart assistant` après une modification de `.env`, `docker compose down` pour tout arrêter
(les données restent dans les volumes).

### Option B : sans Docker (développement, banc de test)

Python 3.10+ et Docker pour Qdrant (ou une instance Qdrant existante, via `QDRANT_URL`).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-test.txt
pip install jupyterlab                      # seulement pour ouvrir le notebook d'analyse
docker run -d --name qdrant -p 6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
python pipeline_glpi.py verifier-glpi && python -m banc_test smoke
python ingestqdrant.py --dataset tickets_resolus.csv --solution-column solution --anonymiser
```

Les fois suivantes : `docker start qdrant` (et `docker start glpi-db glpi` pour un GLPI local en conteneur). Lancer
ensuite le service comme dans « Lancer le service ».

### Plugin GLPI `assistantia` (barre de progression et boutons de validation)

Le plugin (GLPI 11 ou 12) ajoute dans la page des tickets :

- une **barre de progression** en direct pendant que l'assistant prépare sa réponse, puis l'affichage de la réponse
  sans recharger la page à la main ;
- pour les techniciens, les **boutons de validation** et le badge « réponses à valider » (voir « Valider les
  réponses depuis GLPI »).

Installation, une fois (puis après chaque mise à jour du plugin) :

- **GLPI en conteneur Docker** :
  `CONTENEUR=<nom du conteneur GLPI> bash deploiement/installer_plugin.sh` (pour le GLPI de démonstration :
  `bash deploiement/installer_plugin.sh`, après avoir terminé son installation dans le navigateur) ;
- **GLPI installé sur un serveur** : copier `glpi_plugin/assistantia` dans le dossier `plugins/` de GLPI (droits de
  l'utilisateur du serveur web), puis l'installer et l'activer dans Configuration > Plugins, ou en ligne de commande :
  `php bin/console plugin:install -u <admin> assistantia && php bin/console plugin:enable assistantia`.

Le plugin ne touche pas à la base de GLPI (aucune table) : il lit les suivis et n'écrit que les décisions de
validation, en note privée. Le message d'attente et sa suppression n'envoient aucun mail (`_disablenotif`) ; seule
la vraie réponse notifie le demandeur. `GLPI_INDICATEUR_ATTENTE=0` désactive le message d'attente.

## Lancer le service

Avec Docker : `docker compose up -d` (voir Option A). Sans Docker :

```bash
python pipeline_glpi.py verifier-glpi        # jetons et API GLPI, sans toucher aux tickets
python -m banc_test smoke                    # chaque serveur de modèles répond ?
set -a; source meilleur_pipeline.env; set +a # réglages du pipeline final (priment sur .env)
python pipeline_glpi.py run --live           # Ctrl+C pour arrêter ; journaux dans pipeline_glpi.log
```

- `run --live` répond à **tous** les tickets au statut « Nouveau » : sur une instance de test, mettre les anciens
  tickets à la corbeille avant.
- Créer les tickets de test avec **un autre compte que celui du bot** (ex. `post-only`), sinon les réponses de
  l'utilisateur dans le ticket sont prises pour celles du bot et ignorées.
- Sans `--live`, rien n'est écrit (affichage seulement). Essais sans GLPI :
  `python pipeline_glpi.py chat` (interactif) ou `python pipeline_glpi.py once --texte "Le VPN ne se connecte plus"`.
- Suivi : `historique <ticket_id>` (route et durée de chaque étape), `en-attente` (réponses générées à valider),
  `valider <id> --oui --live` (ajoute la réponse validée à la mémoire Qdrant).

### Valider les réponses depuis GLPI

Chaque réponse **nouvelle** publiée par l'assistant (branche 2 adaptée, branche 3 générée) attend la décision d'un
technicien avant d'entrer dans la mémoire :

1. **Signalement** : le service ajoute au ticket une note **privée** « [Assistant IA] Réponse à valider », invisible
   pour le demandeur et **sans mail** (`GLPI_VALIDATION_NOTIFIER=1` pour notifier quand même). Côté technicien, un
   badge « 🧠 N réponses à valider » apparaît en bas à gauche de toutes les pages GLPI, avec la liste des tickets.
2. **Décision** : sur la page du ticket, un encadré propose **« Ajouter à la mémoire »** ou **« Ne pas ajouter »**.
   Le clic enregistre une note privée signée par le technicien (sans mail). Réservé à l'interface standard avec le
   droit de voir les suivis privés.
3. **Application** : le service (`run --live`) relit les décisions toutes les `GLPI_VALIDATION_INTERVALLE` secondes
   (30 par défaut), applique l'équivalent de `valider <id> --oui|--non --live` (anonymisation puis écriture dans
   Qdrant), puis publie une note privée « réponse ajoutée / non ajoutée » ; l'encadré passe alors au vert.

Une décision n'est retenue que si elle est privée, postérieure à la note « à valider », au texte exact du plugin et
pas écrite par le demandeur. En cas d'échec (Qdrant ou LLM indisponible), elle est retentée au passage suivant. La
CLI (`valider`) reste utilisable et met aussi l'encadré à jour. `GLPI_VALIDATION_BOUTONS=0` désactive le tout.

## Relancer les tests

```bash
python -m pytest -q tests_banc_test          # tests unitaires et d'intégration (≈ 4 min, sans réseau)
python -m banc_test run --profile quick --simulate   # tout le banc sur des doublures locales (sans VPN)
python -m banc_test smoke                    # sur VPN : les services répondent ?
python -m banc_test run --profile full --yes # run complet réel (plusieurs heures) → resultats/<run_id>/rapport.md
python -m banc_test run --resume <run_id> --suite 05_e2e_glpi --yes   # rejouer une suite dans un run existant
```

Pour mesurer le pipeline final de bout en bout, charger `meilleur_pipeline.env` avant (`set -a; source …; set +a`) :
la configuration « actuelle » de la suite 05 est alors exactement celle-ci.

Jugement indépendant de la qualité par Claude Code (modèle Haiku, sur abonnement Claude ; des textes de tickets
anonymisés sortent alors vers Anthropic) :

```bash
python -m banc_test juge-claude-preparer <run_id> --n 300   # échantillon + témoins volontairement mauvais
bash resultats/<run_id>/juge_claude/lancer.sh               # relançable : reprend les lots manquants
python -m banc_test juge-claude-noter <run_id>              # → resultats/<run_id>/juge_claude/resultat.md
```

Le notebook [`analyse/analyse_resultats.ipynb`](analyse/analyse_resultats.ipynb) est enregistré avec ses sorties :
il se lit sans rien relancer (`jupyter lab analyse/analyse_resultats.ipynb`). Pour le recalculer sur un nouveau run,
changer `RUN` dans sa première cellule ; `analyse/generer_notebook.py` le reconstruit et
`analyse/figures_generation.py` refait les figures des slides. Les dossiers `resultats/` et `data_test/` (extraits de
tickets) ne sont pas publiés : seuls les résultats agrégés du dernier run sont dans `resultats_finaux/`.

## Banc de test

Le banc (`banc_test/`) teste chaque partie du pipeline puis le pipeline GLPI entier (le vrai
`pipeline_glpi.py` lancé en sous-processus, conversations comprises), mesure qualité, routes et
temps de réponse, et cherche les paramètres optimaux : stratégie de routage et seuils des branches
(`ROUTAGE_STRATEGIE`, `VECTOR_CANDIDATES`, `COS_PLANCHER`/`SEUIL_HAUT`, `SEUIL_DIRECT`,
`SEUIL_DIRECT_COS`, `SEUIL_ADAPTATION`, `RERANK_CALIB_A/B`), stratégie de génération
(`GENERATION_STRATEGIE` dont `guidee`, `LLM_TEMPERATURE`, `LLM_MAX_ITER`, `BEST_OF_N`, `SELECTION_MODELE`,
`GUIDEE_VERIFICATION`), modèle d'adaptation (`ADAPTATION_MODELE`), mode de prétraitement
(`PRETRAITEMENT_MODE`) et du juge web (`WEB_JUGE_MODE`). La suite 09 tourne avant 05 pour que ses
recommandations soient testées de bout en bout.

```bash
PY=python                                             # l'interpréteur de l'environnement installé
$PY -m banc_test plan                                 # coût estimé de chaque profil
$PY -m banc_test run --profile quick --simulate       # hors VPN : doublures locales, valide la plomberie
$PY -m banc_test smoke                                # sur VPN : chaque service répond ?
$PY -m banc_test run --profile quick --yes            # premier run réel (~20-40 min)
$PY -m banc_test run --profile full --yes             # run complet (plusieurs heures)
$PY -m banc_test run --profile full --yes --resume <run_id>   # reprise après arrêt / Ctrl-C
$PY -m banc_test report <run_id>                      # régénère le rapport
$PY -m banc_test compare <run_a> <run_b>              # écarts des valeurs clés entre deux runs
$PY -m banc_test annotation-score <run_id>            # accord humain / juges (voir plus bas)
$PY -m banc_test clean                                # supprime les collections Qdrant test_* orphelines
$PY -m pytest tests_banc_test -m "not slow"           # tests unitaires du banc (-m slow : intégration)
```

Options de `run` : `--suite 02_similarity,03_routing` (une partie seulement), `--max-hours`,
`--workers`, `--resume`, `--no-cache`. Un run réel exige `--yes`. Qdrant local doit tourner
(`docker start qdrant`).

### Ce que mesure chaque suite

| suite | question | métriques principales |
|---|---|---|
| 00_env | les services répondent-ils, la config est-elle cohérente ? | latence p50/p95, dimension des embeddings vs collection, échelle du reranker |
| 01_preprocess | le prétraitement masque-t-il les données personnelles et bloque-t-il les tickets malveillants ? | assertions déterministes, détection/blocage/faux positifs (matrice de confusion), fuites de noms sur le corpus réel, avec et sans petit LLM |
| 02_similarity | la recherche trouve-t-elle le bon ticket ? | R@k, MRR, AUC cosinus / reranker (IC95), distributions positifs/négatifs, latence embedding / Qdrant / reranker |
| 03_routing | reranker toujours, ou seulement au-dessus d'un seuil cosinus, ou pas du tout ? quels seuils pour les branches 1 et 2 ? | calibration du reranker (logit → probabilité, Brier), comparaison des 3 stratégies (couverture, précision, fausse réutilisation, appels et coût du reranker), seuils sous contraintes (branche 1 : précision ≥ 0,97 et fausse réutilisation ≤ 1 % ; branches 1+2 : ≥ 0,85 et ≤ 5 %), validation croisée 5 plis, route par type de cas (doublon exact → branche 1) |
| 04_generation | branche 3.1 : simple, boucle ou best-of-n ? avec quels paramètres ? | public correct **à temps** / public incorrect / escalade, utilité, durée p50/p95 et part dans le budget (~15 s), McNemar par itération, le vérificateur / sélecteur prédit-il le juge ?, témoins négatifs, accord entre juges |
| 05_e2e_glpi | le pipeline entier fonctionne-t-il, assez vite ? | ticket GLPI (doublure) → route prise (conforme ?) → suivi ; justesse, temps de réponse vs budget, conversations scriptées (clarification → précision → réponse → « ça marche » ; échec → nouvel essai → escalade ; demande de technicien ; reprise par un technicien), polling (doublons, ticket tardif, réponse de l'utilisateur) ; config actuelle vs recommandée |
| 06_memory | la boucle de validation fonctionne-t-elle ? | `valider --oui` → Qdrant → une paraphrase prend la branche 1 ou 2 avec ce ticket en source ; `--non` ne doit rien ajouter |
| 07_chaos | que se passe-t-il quand un service tombe ? | une panne à la fois (refus, timeout, 500, JSON invalide, vide, lent) : repli sur la génération (recherche), escalade publique (LLM de génération), échec contrôlé sans envoi (petit LLM : anonymisation impossible), web facultatif, pas d'envoi en double |
| 08_load | quelle capacité ? | débit, latence p50/p95/p99 par niveau de concurrence, saturation, tickets/heure |
| 09_chatbot | les briques conversationnelles sont-elles fiables ? | intention de l'utilisateur (règles / LLM), détection des demandes floues, juge « besoin d'internet », adaptation (branche 2) gros vs petit LLM et refus « AUCUNE » quand la solution ne s'applique pas |
| 10_representation | que faut-il vectoriser dans la mémoire ? | ticket, solution, ticket + solution, résumé LLM, mélange, consigne devant la demande, BM25 et hybride : R@k, « 1er après reranker », AUC |
| 11_adaptation_k | combien de solutions donner au LLM qui adapte (branche 2) ? | réponses correctes / fausses publiées / « AUCUNE » pour k = 1, 2, 3 (ticket d'origine retiré de la mémoire) |

Le rapport (`resultats/<run_id>/rapport.md`) commence par une synthèse : état des suites,
points d'attention et **paramètres recommandés**, également écrits dans
`parametres_recommandes.env` (à relire avant de les copier : le réglage final retenu, avec ses arbitrages, est
`meilleur_pipeline.env`).

### Sans second LLM juge

Le juge principal est le modèle de génération (même famille que le générateur), le second juge est
le petit modèle. Pour limiter le biais : le juge note une grille (verdict calculé, pas déclaré), il
compare à la réponse réelle du technicien, et des **témoins négatifs** (réponse d'un autre ticket,
réponse générique, réponse tronquée) mesurent s'il sait dire non. Les taux « pass » restent des
bornes hautes. Pour les valider, remplir la colonne `bon_mauvais` (bon / mauvais) de
`a_annoter_generation.csv` (50 réponses, sans le verdict des juges), puis lancer
`annotation-score <run_id>` : kappa < 0,4 signifie que les taux du juge ne sont pas fiables.

Les étiquettes « même problème » des tickets réels sont adjudiquées par LLM : relire
`a_relire_similarite.csv` et reporter les corrections dans
`data_test/similarite_labels_humains.csv` ; elles priment au run suivant.

### Garde-fous

- Collections Qdrant : uniquement `test_*`, jamais `tickets_resolus` (lecture seule pour 00_env).
- GLPI : 05/06/07 utilisent une doublure GLPI locale qui exécute le vrai code GLPI du pipeline.
  Le volet sur un vrai GLPI de test est optionnel (`BANC_TEST_GLPI_REEL=1`, hôte dans
  `TEST_ALLOWED_HOSTS`) : un ticket `[BANC-TEST]` est créé, traité puis supprimé.
- Les résultats contiennent des extraits de tickets : ne publiez ni `resultats/` ni `data_test/` (seuls les résultats
  agrégés recopiés dans `resultats_finaux/` sont versionnés).

## Détails : services externes

- Python 3.10 ou plus récent.
- Pour `bench_boucle.py` et `ingestqdrant.py`, un serveur LLM compatible avec
  l'API OpenAI Chat Completions, accessible depuis l'ordinateur.
- Pour `ingestqdrant.py` et `simtest.py`, un service d'embeddings compatible
  avec `/v1/embeddings` et une instance Qdrant accessible.
- Pour `pipeline_glpi.py`, l'API REST GLPI, Qdrant, l'API d'embeddings,
  l'endpoint de reranking `/rerank` et les serveurs OpenAI-compatibles de
  génération et de tâches légères.
- Pour `glpitest.py`, une instance GLPI de test accessible, avec son API REST
  activée et les jetons d'API requis.

Ces services peuvent être fournis par votre établissement/équipe ou installés
localement. Si l'accès aux serveurs LLM, d'embeddings ou de reranking passe par
un VPN, connectez-vous au VPN avant de lancer les scripts. Les URLs des
services institutionnels sont laissées vides dans `.env.example` : obtenez-les
auprès de l'administrateur puis renseignez-les dans votre `.env` local. Ce sont
des paramètres de déploiement, à ne pas recopier dans le dépôt.

### Qdrant

Vous pouvez utiliser une instance Qdrant existante : il suffit de renseigner
son adresse dans `QDRANT_URL`. Il n'est pas nécessaire de créer la collection
à la main : `ingestqdrant.py` crée `tickets_resolus` si elle n'existe pas.
`simtest.py`, en revanche, a besoin d'une collection déjà alimentée par une
ingestion.

Pour lancer Qdrant en local avec Docker (données conservées dans
`qdrant_storage/`) :

```bash
mkdir -p qdrant_storage
docker run --name qdrant -p 6333:6333 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant
```

Configurez ensuite `QDRANT_URL=http://localhost:6333`.

### GLPI

Pour `pipeline_glpi.py`, la configuration d'exemple cible GLPI local sur le
port `8081` (`http://localhost:8081/apirest.php`). Activez l'API REST dans la
configuration générale de GLPI, créez un client API pour obtenir un
**App-Token**, puis renseignez `GLPI_APP_TOKEN` et soit `GLPI_USER_TOKEN`, soit
`GLPI_USERNAME` + `GLPI_PASSWORD` pour une connexion Basic au compte GLPI.
`GLPI_AUTH_MODE=password` force l'authentification par mot de passe ;
`GLPI_AUTH_MODE=user_token` force le User Token ; `auto` utilise le mot de
passe s'il est renseigné, sinon le User Token. Pour un essai local, un compte
autorisé peut être utilisé. N'utilisez pas de compte ou mot de passe par défaut
sur un serveur accessible au réseau. En mode `password`, utilisez HTTPS hors
localhost, car l'authentification Basic n'est pas chiffrée par elle-même. Le
compte doit avoir accès aux tickets concernés et aux suivis publics/privés. Le
pipeline vérifie la version via l'API et utilise le format REST historique
`/apirest.php`.

Le pipeline utilise deux rôles LLM distincts : `GENERATION_LLM_MODEL` génère
et corrige les réponses ; `SMALL_LLM_MODEL` réalise le prétraitement, crée les
critères et vérifie les réponses. `.env.example` propose Gemma 3 27B pour la
génération et Gemma 3 4B pour les tâches légères ; adaptez les noms aux modèles
effectivement exposés par vos serveurs. Le modèle d'embedding attendu est
`BAAI/bge-multilingual-gemma2` et le reranker est
`BAAI/bge-reranker-v2-gemma`. Les URLs sont propres à chaque installation.
Qdrant est supposé local sur le port `6333`; modifiez `QDRANT_URL` si nécessaire.

`glpitest.py` crée des comptes de test avec le mot de passe défini par
`GLPI_TEST_USER_PASSWORD`. Utilisez une valeur dédiée aux tests, jamais un
mot de passe personnel ou réutilisé. `--cleanup` supprime les utilisateurs
associés aux noms du CSV fourni.

## Détails : variables de configuration

Depuis un clone du dépôt, dans le dossier du projet :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
if [ ! -f .env ]; then cp .env.example .env; fi
chmod 600 .env
```

Sous Windows PowerShell, activez l'environnement avec
`.venv\Scripts\Activate.ps1`.

Renseignez dans `.env` les URLs de modèles fournies par votre équipe et les
identifiants secrets. Le script charge `.env` via `local_env.py`; les valeurs
du processus d'environnement peuvent aussi les surcharger. Ne transmettez pas
ce fichier dans un ticket, une capture ou un dépôt. Vérifiez son statut avec
`git check-ignore -v .env` (il doit être ignoré).

Variables principales :

| Variable | Utilisée par | Valeur |
| --- | --- | --- |
| `QDRANT_URL` | `ingestqdrant.py`, `simtest.py` | URL de base de Qdrant, par exemple `http://localhost:6333`. |
| `EMBED_URL` | `ingestqdrant.py`, `simtest.py` | URL de base du service d'embeddings, sans `/v1/embeddings`. |
| `GENERATION_LLM_BASE_URL`, `GENERATION_LLM_MODEL` | pipeline, benchmark, `ingestqdrant.py` | Serveur et modèle du grand LLM, utilisé pour générer et corriger les réponses. |
| `GENERATION_LLM_URL` | `pipeline_glpi.py`, `bench_boucle.py` | URL complète de chat du grand LLM, facultative si `GENERATION_LLM_BASE_URL` est défini. |
| `SMALL_LLM_BASE_URL`, `SMALL_LLM_MODEL` | pipeline, benchmark, `ingestqdrant.py` | Serveur et modèle du petit LLM, utilisé pour le prétraitement et les vérifications. |
| `SMALL_LLM_URL` | `pipeline_glpi.py`, `pretraitement.py` | URL complète de chat du petit LLM, facultative si `SMALL_LLM_BASE_URL` est défini. |
| `LLM_BASE_URL`, `LLM_URL`, `LLM_MODEL` | compatibilité | Anciennes variables d'URL/modèle, utilisées comme repli si les variables par rôle ne sont pas définies. |
| `GLPI_URL` | `glpitest.py` | URL de l'API REST GLPI, généralement terminée par `/apirest.php`. |
| `APP_TOKEN` | `glpitest.py` | App-Token du client API GLPI. |
| `ADMIN_TOKEN` | `glpitest.py` | User Token d'un compte administrateur GLPI. |
| `GLPI_TEST_USER_PASSWORD` | `glpitest.py` | Mot de passe temporaire des comptes créés par le test. |
| `GLPI_APP_TOKEN`, `GLPI_USER_TOKEN` | `pipeline_glpi.py` | Jetons du client API et de l'utilisateur GLPI. |
| `GLPI_AUTH_MODE`, `GLPI_USERNAME`, `GLPI_PASSWORD` | `pipeline_glpi.py` | Méthode d'authentification : User Token ou Basic login/mot de passe. |
| `GLPI_POLL_INTERVAL`, `GLPI_PAGE_SIZE` | `pipeline_glpi.py` | Fréquence du polling et taille de page GLPI. |
| `GLPI_INDICATEUR_ATTENTE`, `GLPI_TEXTE_ATTENTE` | `pipeline_glpi.py` | Message d'attente pendant le traitement (sans mail) ; le texte doit contenir « analyse votre demande » pour le plugin GLPI. |
| `GLPI_VALIDATION_BOUTONS`, `GLPI_VALIDATION_INTERVALLE`, `GLPI_VALIDATION_NOTIFIER` | `pipeline_glpi.py` | Validation par bouton dans GLPI (1 = active), délai de relecture des décisions (30 s), mail aux techniciens pour chaque réponse à valider (0 = non). |
| `EMBED_CONSIGNE` | `chatbot.py` | `1` : consigne de recherche devant la demande avant l'embedding (la mémoire reste indexée sans consigne) ; changer en même temps les seuils (suite 03). |
| `RERANK_URL`, `RERANK_MODEL` | `pipeline_glpi.py` | API `/rerank` et modèle BAAI du reranker. |
| `EMBED_MODEL` | `pipeline_glpi.py` | Modèle d'embedding BAAI. |
| `PREPROCESS_LLM_MODEL` | `pretraitement.py`, compatibilité | Ancien nom du modèle de prétraitement ; remplacé par `SMALL_LLM_MODEL`. |
| `ROUTAGE_STRATEGIE`, `VECTOR_CANDIDATES`, `COS_PLANCHER`, `SEUIL_HAUT` | `chatbot.py` | Quand appeler le reranker (voir `.env.example`). `SEUIL_RERANK` n'existe plus. |
| `SEUIL_DIRECT`, `SEUIL_DIRECT_COS`, `SEUIL_ADAPTATION`, `RERANK_CALIB_A/B` | `chatbot.py` | Seuils des branches 1 et 2 sur la probabilité calibrée ; à reprendre du banc (suite 03). |
| `GENERATION_STRATEGIE`, `LLM_TEMPERATURE`, `LLM_MAX_ITER`, `BEST_OF_N`, `SELECTION_MODELE`, `ADAPTATION_MODELE` | `chatbot.py` | Branches 2 et 3.1 ; à reprendre du banc (suites 04 et 09). |
| `GUIDEE_VERIFICATION` | `chatbot.py` | Stratégie `guidee` : vérifier la réponse sur les points du petit LLM (filtre) ou la publier directement. |
| `REPONSE_BUDGET_S`, `NON_CONVERGE_ACTION`, `GENERATION_INCERTAINE` | `chatbot.py` | Budget de temps d'un tour ; réponse générée non fiable : escalader (public + brouillon privé) ou poser des questions. |
| `PRETRAITEMENT_MODE` | `chatbot.py`, `pipeline_glpi.py` | `complet` : anonymisation + triage LLM avant la recherche ; `rapide` : regex, triage court (OUI/NON puis questions si NON) en parallèle de la recherche, anonymisation LLM après l'envoi de la réponse (texte gardé pour la validation et la mémoire). Vers internet ne partent que des mots-clés nettoyés. |
| `WEB_JUGE_MODE` | `recherche_web.py` | Juge web en un appel (JSON) ou deux (OUI/NON puis mots-clés si OUI). |
| `WEB_SEARCH_URL`, `WEB_DOMAINES`, `WEB_ACTIF` | `recherche_web.py` | Branche 3.2 (SearxNG) ; vide = désactivée. |
| `CLARIFICATION_MAX`, `MAX_TENTATIVES`, `CONVERSATION_MAX_TOURS`, `CONVERSATION_EXPIRATION_H`, `GLPI_CLORE_SI_RESOLU` | `chatbot.py`, `pipeline_glpi.py` | Conversation dans les suivis GLPI. |
| `PIPELINE_WORKERS`, `RECHERCHE_RETRIES`, `RERANK_TIMEOUT`, `LLM_RETRIES`, `EMBED_TIMEOUT` | `pipeline_glpi.py` | Parallélisme et délais courts du chemin chatbot (temps de réponse). |
| `PIPELINE_DB`, `PIPELINE_LOG_FILE` | `pipeline_glpi.py` | Base SQLite de suivi et fichier de logs rotatif. |
| `HTTP_TIMEOUT`, `LLM_TIMEOUT`, `HTTP_RETRIES`, `RETRY_DELAY`, `LOG_LEVEL` | `pipeline_glpi.py` | Timeouts, reprises et niveau de journalisation. |

`APP_TOKEN` et `ADMIN_TOKEN` restent des alias de compatibilité pour
`glpitest.py` et certains anciens `.env`; pour le nouveau pipeline, préférez
`GLPI_APP_TOKEN` et `GLPI_USER_TOKEN`. Les URL internes et clés sont vides dans
`.env.example`, qui ne doit contenir aucune valeur réelle.

## Parcours complet d'un ticket (chatbot)

Objectif : répondre seul aux demandes basiques, **en moins de ~15 s** (au-delà, l'utilisateur
appelle le technicien), sans dégrader la qualité (une mauvaise réponse fait aussi appeler le
technicien). Les réponses sont publiées directement ; le technicien ne valide que pour enrichir
la mémoire Qdrant.

```
nouveau ticket / réponse de l'utilisateur dans les suivis
  → message d'attente (sans notification) affiché pendant le traitement
  → prétraitement (sécurité, données personnelles masquées, demande floue ?)
  → floue ?                      → question de clarification (immédiate, sans LLM)
  → embedding (avec consigne si EMBED_CONSIGNE=1) → Qdrant top-k → reranker (selon ROUTAGE_STRATEGIE) → probabilité calibrée
  ├─ 1_direct     p ≥ SEUIL_DIRECT et cos ≥ SEUIL_DIRECT_COS : solution stockée telle quelle (~1-2 s)
  ├─ 2_adaptation p ≥ SEUIL_ADAPTATION : solutions stockées réécrites par un LLM
  │               (le LLM répond AUCUNE si elles ne s'appliquent pas → branche 3)
  └─ 3_generation sinon
       3.2 un petit LLM juge (en parallèle de la recherche) s'il faut chercher sur internet
           (bug récent, version précise, code d'erreur éditeur) → SearxNG → contexte
       3.1 génération : simple | boucle (vérification → correction) | best_of_n (n en parallèle + sélecteur)
           réponse jugée fiable → publiée ; sinon escalade (message public + brouillon privé)
```

1. **Détection.** `run` interroge GLPI toutes les `GLPI_POLL_INTERVAL` s (5 par défaut) :
   nouveaux tickets (statut 1) et conversations en attente d'une réponse de l'utilisateur.
   `PIPELINE_WORKERS` tickets sont traités en parallèle.
2. **Conversation.** Chaque message du bot est un suivi GLPI. Quand l'utilisateur répond dans
   le ticket, son message est classé (règles rapides puis petit LLM) :
   - `resolu` (« merci, ça marche ») → message de clôture (`GLPI_CLORE_SI_RESOLU=1` passe le
     ticket en résolu) ;
   - `echec` (« toujours la même erreur ») → nouvelle réponse en excluant la solution déjà
     essayée, puis escalade après `MAX_TENTATIVES` ;
   - `technicien` → escalade ;
   - `precision` / `autre` → la précision est ajoutée à la demande et le chatbot répond.
   Si un autre intervenant (technicien) écrit dans le ticket, le bot se retire. Au-delà de
   `CONVERSATION_MAX_TOURS` messages ou `CONVERSATION_EXPIRATION_H` heures, la conversation
   s'arrête.
3. **Escalade.** Message public à l'utilisateur (« un technicien va prendre le relais ») et note
   privée au technicien : demande anonymisée, réponses déjà proposées, brouillon éventuel.
   Une panne du LLM de génération mène aussi à une escalade : l'utilisateur n'est jamais
   laissé sans réponse.
4. **Budget de temps.** `REPONSE_BUDGET_S` borne les appels LLM d'un tour ; la boucle ne lance
   plus de correction une fois le budget dépassé. Les délais et nombres de tentatives réseau du
   chemin chatbot sont courts (`RECHERCHE_RETRIES`, `RERANK_TIMEOUT`, `LLM_RETRIES`).
5. **Sorties.** En dry-run (par défaut) rien n'est écrit : les messages prévus sont affichés.
   En `--live`, chaque message est publié avec `GLPI_AUTO_PREFIX` ; les réponses des branches 2
   et 3 entrent dans `reponses_en_attente` (branche 1 : solution déjà validée).
6. **Validation et mémoire.** Un technicien décide dans GLPI (boutons du plugin, voir « Valider les réponses
   depuis GLPI ») ou en ligne de commande : `en-attente` liste les réponses envoyées (branche, confirmation de
   l'utilisateur) et `valider <id> --oui --live` écrit dans Qdrant. Le bouton passe par ce même `valider`.

Garantie « au plus une fois » : un ticket et chaque tour de conversation sont réservés dans
SQLite avant tout travail ; un échec n'est jamais rejoué automatiquement. Seuls des textes
anonymisés sont stockés (`conversations`, `tours`, `journal_etapes`).

Essayer le chatbot en local, sans GLPI (dry-run) :

```bash
python3 pipeline_glpi.py chat --message "ça marche pas" \
    --message "Outlook affiche l'erreur 0x800CCC0E à l'envoi" --message "merci ça marche"
python3 pipeline_glpi.py chat     # interactif
```

Les paramètres sont à reprendre de `resultats/<run>/parametres_recommandes.env` après un run
du banc sur le VPN.

## Détails : premier essai pas à pas sur un GLPI de test

1. Installer Python 3.10+ et cloner le dépôt. Créer l'environnement virtuel et
   installer `requirements.txt` selon les commandes précédentes.
2. Obtenir auprès de l'administrateur GLPI l'URL de l'API, un App-Token de
   client actif et un User Token, ou un login/mot de passe autorisé. Obtenir
   également les URLs accessibles depuis votre machine pour Qdrant, le service
   d'embeddings, le LLM et le reranker. Vérifier l'accès VPN si nécessaire.
3. Créer `.env` depuis `.env.example`. Renseigner les URLs dans ce fichier,
   `GLPI_APP_TOKEN`, et soit `GLPI_USER_TOKEN`, soit les variables
   `GLPI_USERNAME`/`GLPI_PASSWORD`. Choisir `GLPI_AUTH_MODE=auto`,
   `user_token` ou `password`.
4. Vérifier d'abord la connexion GLPI sans accéder aux tickets :

   ```bash
   python3 pipeline_glpi.py verifier-glpi
   ```

   Puis tester le prétraitement/génération sur un texte local en dry-run :

   ```bash
   python3 pipeline_glpi.py once --texte "Le VPN ne se connecte plus"
   ```

5. Créer un ticket de test Nouveau dans GLPI. Essayer `once --ticket <id>`
   sans `--live`, puis examiner `historique <id>`. Vérifier le texte proposé
   et les accès de compte avant un essai live sur un ticket de test.
6. Quand le test unitaire est bon, `python3 pipeline_glpi.py run` surveille
   sans écrire. `python3 pipeline_glpi.py run --live` autorise les écritures
   GLPI ; utiliser cette option seulement quand le propriétaire de l'instance
   a validé le comportement.

Le compte Qdrant doit avoir la collection `tickets_resolus`, distance cosinus,
vecteurs créés avec le modèle d'embedding choisi et payloads contenant au
minimum `ticket`, `solution` et `statut="resolu"`. Cette collection est
généralement créée/remplie par `ingestqdrant.py`. L'API de reranking doit
accepter une requête JSON avec `model`, `query` et `documents`, puis renvoyer
des indices et scores dans une liste `results` (ou une liste `scores`).

Le fichier SQLite contient le texte prétraité et les réponses en attente ;
`pipeline_glpi.sqlite3*` et les logs sont ignorés par Git. Gardez ces fichiers
sur un disque privé et ne les partagez pas sans vérifier les règles de
protection des données.

## Exemples d'utilisation

```bash
# Essai rapide avec les tickets de démonstration
python bench_boucle.py --demo

# Benchmark sur un CSV qui contient une colonne "probleme"
python bench_boucle.py --dataset tickets.csv --column probleme --limit 20

# Insérer les tickets résolus dans Qdrant, avec la solution du technicien (sans LLM)
python ingestqdrant.py --dataset tickets_resolus.csv --solution-column solution --anonymiser
# Ancien mode : solution écrite par la boucle LLM, stockée seulement si elle converge
python ingestqdrant.py --dataset tickets_a_traiter.csv --limit 3

# Comparer les tickets de test à ceux de la collection Qdrant
python simtest.py --dataset tickets_test_similarite.csv --k 3

# Créer des tickets de test dans GLPI à partir de 5 lignes du CSV
python glpitest.py tickets.csv --count 5
```

### Tester le pipeline GLPI

1. Copier `.env.example` vers `.env`, renseigner `GLPI_APP_TOKEN` et
   `GLPI_USER_TOKEN`, puis vérifier que GLPI (`8081`), Qdrant (`6333`) et le VPN
   vers les endpoints de modèles sont accessibles.
2. Tester d'abord sans réseau GLPI ni écriture :

   ```bash
   python3 pipeline_glpi.py once --texte "Le VPN ne se connecte plus"
   ```

   Le mode par défaut affiche le suivi envisagé sans écrire dans GLPI ou Qdrant.
   Le prétraitement et la génération, eux, appellent leurs modèles configurés.
3. Créer manuellement dans l'interface GLPI un ticket de test au statut
   **Nouveau**, puis traiter uniquement son ID :

   ```bash
   python3 pipeline_glpi.py once --ticket 123
   ```

   Cela reste un dry-run. Vérifier la trace avec
   `python3 pipeline_glpi.py historique 123`.
4. Après vérification du dry-run, envoyer réellement le suivi sur le ticket de
   test :

   ```bash
   python3 pipeline_glpi.py once --ticket 123 --live
   ```

   Contrôler le suivi dans GLPI puis l'historique local. Un identifiant déjà
   réservé n'est pas rejoué, même après un redémarrage : pour le premier essai,
   réutiliser le même fichier SQLite et ne pas supprimer son enregistrement
   avant d'avoir vérifié le ticket.
5. Pour tester d'abord les jetons et la version sans accéder aux tickets :

   ```bash
   python3 pipeline_glpi.py verifier-glpi
   ```

6. Pour vérifier le polling automatique, lancer `python3 pipeline_glpi.py run`
   d'abord en dry-run, créer un autre ticket **Nouveau**, puis passer à
   `python3 pipeline_glpi.py run --live` seulement après avoir contrôlé les logs.
   Arrêter la boucle avec `Ctrl+C`.

Les logs sont affichés dans le terminal, écrits dans `pipeline_glpi.log` et
enregistrés étape par étape dans SQLite avec les durées. Pour le diagnostic,
utiliser `historique <ticket_id>` ; `en-attente` liste les réponses générées et
envoyées. `valider <id> --oui --live` est le seul chemin qui écrit une solution
validée dans Qdrant. `historique <ticket_id>` montre aussi la conversation et la route prise à
chaque tour. Les seuils sont à calibrer avec le banc (suite 03) avant utilisation réelle.

Pour l'ingestion, `--reset` supprime et recrée la collection; utilisez-le
uniquement si vous voulez effacer son contenu. Pour GLPI, `--all` traite toutes
les lignes et `--cleanup` supprime les comptes de test correspondant au
dataset.

## Formats des jeux de données

- `bench_boucle.py` accepte `.csv`, `.json`, `.jsonl` et `.txt`. Pour un CSV,
  indiquez la colonne de texte avec `--column`.
- `ingestqdrant.py` attend par défaut les colonnes `probleme` et `id`, plus la
  colonne de solution donnée par `--solution-column` ; `--column` et
  `--id-column` permettent d'en changer les noms.
- `simtest.py` attend `id`, `attendu` (`oui` ou `non`) et `ticket`. La colonne
  `id_source` sert à vérifier les correspondances positives; `type` est
  facultative.
- `glpitest.py` attend un CSV séparé par des points-virgules, avec les colonnes
  `id_probleme`, `nom_client`, `prenom_client` et
  `description_detaillee_pb_informatique`.

## Git et données

Le `.gitignore` exclut `.env`, les environnements virtuels, les caches Python
et les données locales `qdrant_storage/`. Les CSV ne sont pas ignorés :
vérifiez qu'ils ne contiennent pas de tickets confidentiels ou d'informations
personnelles avant de les pousser vers un dépôt distant.
