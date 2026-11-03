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
- Pour `glpitest.py`, une instance GLPI de test accessible, avec son API REST
  activée et les jetons d'API requis.

Ces services peuvent être fournis par votre établissement/équipe ou installés
localement. Si l'accès aux serveurs LLM ou embeddings passe par un VPN,
connectez-vous au VPN avant de lancer les scripts. Les adresses utilisées dans
votre `.env` local sont propres à votre environnement; remplacez-les par celles
auxquelles vous avez accès.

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

Utilisez une instance de test plutôt qu'une instance de production. Activez
l'API REST dans la configuration générale de GLPI, créez un client API pour
obtenir un **App-Token**, puis fournissez un **User Token** d'un compte
administrateur dans `ADMIN_TOKEN`. Ce compte doit pouvoir créer des
utilisateurs Self-Service, des tickets et des suivis.

`glpitest.py` crée des comptes de test avec le mot de passe défini par
`GLPI_TEST_USER_PASSWORD`. Utilisez une valeur dédiée aux tests, jamais un
mot de passe personnel ou réutilisé. `--cleanup` supprime les utilisateurs
associés aux noms du CSV fourni.

## Installation et configuration

Depuis le dossier du projet :

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Sous Windows PowerShell, activez l'environnement avec
`.venv\Scripts\Activate.ps1`.

Renseignez dans `.env` les variables nécessaires au script que vous utilisez :

| Variable | Utilisée par | Valeur |
| --- | --- | --- |
| `QDRANT_URL` | `ingestqdrant.py`, `simtest.py` | URL de base de Qdrant, par exemple `http://localhost:6333`. |
| `EMBED_URL` | `ingestqdrant.py`, `simtest.py` | URL de base du service d'embeddings, sans `/v1/embeddings`. |
| `LLM_BASE_URL` | `bench_boucle.py`, `ingestqdrant.py` | URL de base du serveur LLM, sans `/v1/chat/completions`. |
| `GLPI_URL` | `glpitest.py` | URL de l'API REST GLPI, généralement terminée par `/apirest.php`. |
| `APP_TOKEN` | `glpitest.py` | App-Token du client API GLPI. |
| `ADMIN_TOKEN` | `glpitest.py` | User Token d'un compte administrateur GLPI. |
| `GLPI_TEST_USER_PASSWORD` | `glpitest.py` | Mot de passe temporaire des comptes créés par le test. |

Ne mettez aucune vraie valeur dans `.env.example` et ne commitez pas `.env` :
il est exclu de Git. Le code actuel n'envoie pas de clé API aux services LLM ou
d'embeddings; si votre service en exige une, son authentification devra être
ajoutée au code avant utilisation.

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
