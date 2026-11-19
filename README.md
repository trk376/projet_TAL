# TAL — tests GLPI, benchmark LLM et recherche Qdrant

Ce dossier regroupe des scripts pour tester une boucle de résolution de tickets
par LLM, enregistrer des tickets résolus dans Qdrant, mesurer leur similarité
et tester une intégration avec GLPI.

## Fichiers principaux

- `bench_boucle.py` : génère une réponse à un ticket, crée des critères de
  vérification puis corrige la réponse si nécessaire. Écrit les résultats dans
  un CSV.
- `ingestqdrant.py` : traite des tickets, calcule leurs embeddings et stocke
  dans Qdrant ceux que la boucle LLM a résolus.
- `simtest.py` : recherche dans Qdrant les tickets similaires à un jeu de test
  et écrit les résultats dans un CSV.
- `glpitest.py` : crée des utilisateurs Self-Service de test dans GLPI, crée
  des tickets et ajoute un suivi administrateur. Ce script modifie les données
  GLPI; `--cleanup` supprime les utilisateurs de test correspondant au CSV.
- `pipeline_glpi.py` : surveille GLPI, nettoie/prétraite les nouveaux tickets,
  cherche des solutions dans Qdrant, les reclasse avec le reranker et génère
  une réponse si nécessaire. Les écritures GLPI/Qdrant exigent explicitement
  `--live`.
- `local_env.py` : charge les variables du fichier local `.env`.
- `.env.example` : modèle de configuration à copier vers `.env`.
- `requirements.txt` : dépendances Python.
- `resultats_bench.csv`, `resultats_similarite.csv` : fichiers de résultats
  d'exemple. D'autres fichiers CSV peuvent servir de jeux d'entrée.

## Prérequis

- Python 3.10 ou plus récent.
- Pour `bench_boucle.py` et `ingestqdrant.py`, un serveur LLM compatible avec
  l'API OpenAI Chat Completions, accessible depuis l'ordinateur.
- Pour `ingestqdrant.py` et `simtest.py`, un service d'embeddings compatible
  avec `/v1/embeddings` et une instance Qdrant accessible.
- Pour `pipeline_glpi.py`, l'API REST GLPI, Qdrant, l'API d'embeddings,
  l'endpoint de reranking `/rerank` et le serveur OpenAI-compatible de génération.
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

Le modèle d'embedding attendu est `BAAI/bge-multilingual-gemma2`, le LLM
principal est `google/gemma3-4b-it` et le reranker est
`BAAI/bge-reranker-v2-gemma`. Les URLs correspondantes sont propres à chaque
installation. Qdrant est supposé local sur le port `6333`; modifiez `QDRANT_URL`
si nécessaire.

`glpitest.py` crée des comptes de test avec le mot de passe défini par
`GLPI_TEST_USER_PASSWORD`. Utilisez une valeur dédiée aux tests, jamais un
mot de passe personnel ou réutilisé. `--cleanup` supprime les utilisateurs
associés aux noms du CSV fourni.

## Installation et configuration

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
| `LLM_BASE_URL` | `bench_boucle.py`, `ingestqdrant.py` | URL de base du serveur LLM, sans `/v1/chat/completions`. |
| `GLPI_URL` | `glpitest.py` | URL de l'API REST GLPI, généralement terminée par `/apirest.php`. |
| `APP_TOKEN` | `glpitest.py` | App-Token du client API GLPI. |
| `ADMIN_TOKEN` | `glpitest.py` | User Token d'un compte administrateur GLPI. |
| `GLPI_TEST_USER_PASSWORD` | `glpitest.py` | Mot de passe temporaire des comptes créés par le test. |
| `GLPI_APP_TOKEN`, `GLPI_USER_TOKEN` | `pipeline_glpi.py` | Jetons du client API et de l'utilisateur GLPI. |
| `GLPI_AUTH_MODE`, `GLPI_USERNAME`, `GLPI_PASSWORD` | `pipeline_glpi.py` | Méthode d'authentification : User Token ou Basic login/mot de passe. |
| `GLPI_POLL_INTERVAL`, `GLPI_PAGE_SIZE` | `pipeline_glpi.py` | Fréquence du polling et taille de page GLPI. |
| `RERANK_URL`, `RERANK_MODEL` | `pipeline_glpi.py` | API `/rerank` et modèle BAAI du reranker. |
| `EMBED_MODEL` | `pipeline_glpi.py` | Modèle d'embedding BAAI. |
| `LLM_URL`, `LLM_BASE_URL`, `LLM_MODEL`, `PREPROCESS_LLM_MODEL` | pipeline et `pretraitement.py` | Endpoint chat completions et modèles du prétraitement/génération. |
| `LLM_API_KEY` | `pretraitement.py` | Clé facultative si le serveur LLM l'exige. |
| `SEUIL_HAUT`, `SEUIL_RERANK` | `pipeline_glpi.py` | Seuils provisoires, à calibrer avec `simtest.py` et des essais du reranker. |
| `PIPELINE_DB`, `PIPELINE_LOG_FILE` | `pipeline_glpi.py` | Base SQLite de suivi et fichier de logs rotatif. |
| `HTTP_TIMEOUT`, `LLM_TIMEOUT`, `HTTP_RETRIES`, `RETRY_DELAY`, `LOG_LEVEL` | `pipeline_glpi.py` | Timeouts, reprises et niveau de journalisation. |

`APP_TOKEN` et `ADMIN_TOKEN` restent des alias de compatibilité pour
`glpitest.py` et certains anciens `.env`; pour le nouveau pipeline, préférez
`GLPI_APP_TOKEN` et `GLPI_USER_TOKEN`. Les URL internes et clés sont vides dans
`.env.example`, qui ne doit contenir aucune valeur réelle.

## Parcours complet d'un ticket

1. **Détection.** `run` ouvre une session GLPI et recherche les tickets dont
   le statut est Nouveau (valeur GLPI `1`). Il relit le ticket et ne traite que
   les identifiants absents de la base SQLite locale. Un ticket ajouté alors
   que `run` tourne sera généralement pris au cycle suivant.
2. **Protection et prétraitement.** Le HTML de `name` et `content` est décodé
   et nettoyé, puis titre et description sont combinés. Le module
   `pretraitement.py` applique ses contrôles de sécurité et masques de données
   personnelles ; son petit LLM peut reformuler une demande ambiguë. Une
   demande bloquée ou un échec du prétraitement n'est pas envoyé en réponse.
3. **Recherche vectorielle.** Le texte prétraité est envoyé à l'API
   `/v1/embeddings`, puis Qdrant cherche les trois voisins les plus proches
   avec le filtre `statut="resolu"`. Qdrant n'est pas modifié pendant cette
   recherche. Si le meilleur score cosinus est inférieur à `SEUIL_HAUT`, ou
   si aucun voisin n'existe, le ticket passe à la génération.
4. **Reranking ou réutilisation.** Au-dessus de `SEUIL_HAUT`, les candidats
   vectoriels sont envoyés à `RERANK_URL` avec le texte du ticket. Aucun
   classement lexical n'est utilisé actuellement. Si le meilleur score de
   reranking atteint `SEUIL_RERANK` et qu'une solution est disponible, cette
   solution est réutilisée sans appeler la boucle de génération. Sinon,
   l'absence du reranker ou une erreur réseau conduit à la génération. Ces
   seuils sont provisoires et doivent être calibrés sur des données adaptées.
5. **Génération et vérification.** `bench_boucle.trouver_soluce` produit une
   réponse, la vérifie et la corrige jusqu'à convergence ou jusqu'à la limite
   `LLM_MAX_ITER`.
6. **Sorties selon le résultat.**
   - En **dry-run** (par défaut), rien n'est écrit dans GLPI ou Qdrant ; le
     contenu prévu est affiché localement.
   - En `--live`, une solution **réutilisée** est publiée en suivi public avec
     le préfixe `GLPI_AUTO_PREFIX`. Elle n'entre pas dans la file de validation.
   - Si la réponse **générée converge**, elle est enregistrée dans SQLite puis
     publiée en suivi public ; elle entre dans `reponses_en_attente`.
   - Si la génération **ne converge pas**, aucun texte public n'est envoyé.
     En `--live`, seul un suivi privé contenant le brouillon est destiné au
     technicien. Cette réponse n'est pas ajoutée à la file.
7. **Validation et mémoire.** `en-attente` liste les réponses générées et
   envoyées. Seul `valider <id> --oui --live` calcule l'embedding et fait un
   upsert Qdrant avec `statut="resolu"`. `--non` refuse la réponse sans écriture
   Qdrant. La validation depuis l'interface GLPI n'est pas implémentée.

Les tickets réservés en mode live ne sont jamais rejoués automatiquement :
cela protège contre un doublon de suivi après redémarrage ou perte de réponse
HTTP, mais un échec doit être vérifié manuellement dans GLPI. Les suivis peuvent
être privés ou publics selon les permissions GLPI du compte API.

## Installer et tester le pipeline sur une autre machine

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

# Insérer les tickets résolus dans Qdrant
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
validée dans Qdrant. Les seuils de similarité sont provisoires et doivent être
ajustés avant utilisation réelle.

Pour l'ingestion, `--reset` supprime et recrée la collection; utilisez-le
uniquement si vous voulez effacer son contenu. Pour GLPI, `--all` traite toutes
les lignes et `--cleanup` supprime les comptes de test correspondant au
dataset.

## Formats des jeux de données

- `bench_boucle.py` accepte `.csv`, `.json`, `.jsonl` et `.txt`. Pour un CSV,
  indiquez la colonne de texte avec `--column`.
- `ingestqdrant.py` attend par défaut les colonnes `probleme` et `id`;
  `--column` et `--id-column` permettent d'en changer les noms.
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
