#!/usr/bin/env python3
"""
Script 1 : tickets (dataset 1) -> boucle LLM (bench_boucle.trouver_soluce) -> Qdrant.

Pour chaque ticket :
  1. on lance ta boucle génération/vérification/correction (petit modèle),
  2. si la boucle CONVERGE (cas résolu), on calcule l'embedding du ticket via l'API
     d'embeddings, puis on stocke (vecteur du ticket + solution) dans Qdrant,
  3. sinon on n'enregistre rien.

À placer dans le MÊME dossier que bench_boucle.py (on importe trouver_soluce).

Prérequis :
    pip install -r requirements.txt
    cp .env.example .env puis renseigner les URLs nécessaires
    Qdrant lancé (docker, port 6333) + VPN actif pour le LLM et l'API d'embeddings.

Mode recommandé en déploiement : les VRAIES solutions des techniciens (sans LLM) :
    python ingestqdrant.py --dataset tickets_resolus.csv --column probleme --solution-column solution
    python ingestqdrant.py ... --anonymiser    # masque aussi les noms (regex + petit LLM) avant stockage

Usage (solutions générées par la boucle LLM, ancien mode) :
    python ingest_qdrant.py --dataset tickets_a_traiter.csv
    python ingest_qdrant.py --dataset tickets_a_traiter.csv --limit 3 --reset
    python ingest_qdrant.py --dataset tickets_a_traiter.csv --force   # retraite même les tickets déjà stockés
"""

import argparse
import csv
import os
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone

import requests
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams

import bench_boucle                      # ta boucle (même dossier)
from bench_boucle import trouver_soluce

from local_env import load_environment

load_environment()

QDRANT_URL = os.getenv("QDRANT_URL", "").rstrip("/")
COLLECTION = "tickets_resolus"
EMBED_URL = os.getenv("EMBED_URL", "").rstrip("/")
EMBED_MODEL = "BAAI/bge-multilingual-gemma2"


# --------------------------------------------------------------------------- #
# Embeddings (API de type OpenAI : POST /v1/embeddings)
# --------------------------------------------------------------------------- #
def embed(text: str, url: str, model: str, retries: int = 3) -> list:
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(f"{url}/v1/embeddings",
                              json={"model": model, "input": text},
                              timeout=(5, float(os.getenv("EMBED_TIMEOUT", "60"))))
            r.raise_for_status()
            return r.json()["data"][0]["embedding"]
        except (requests.RequestException, KeyError, IndexError, ValueError) as e:
            last = e
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Échec de l'appel embeddings après {retries} essais : {last}")


def point_id(text: str) -> str:
    """Id déterministe : le même ticket donne toujours le même id (pas de doublon)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, text))


# --------------------------------------------------------------------------- #
# Qdrant
# --------------------------------------------------------------------------- #
def preparer_collection(client: QdrantClient, name: str, dim: int, reset: bool):
    if client.collection_exists(name):
        if reset:
            client.delete_collection(name)
            print(f"Collection '{name}' supprimée (--reset).")
        else:
            vectors = client.get_collection(name).config.params.vectors
            taille = getattr(vectors, "size", None)
            if taille is not None and taille != dim:
                sys.exit(f"La collection '{name}' a des vecteurs de taille {taille} mais le modèle "
                         f"d'embedding en produit {dim}. Relance avec --reset (ou change de collection).")
            print(f"Collection '{name}' existante conservée.")
            return
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    client.create_payload_index(
        collection_name=name, field_name="statut", field_schema=PayloadSchemaType.KEYWORD
    )
    print(f"Collection '{name}' créée (dimension {dim}, distance cosinus).")


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def charger(path: str, col_texte: str, col_id: str, col_solution: str | None = None):
    """(id, ticket, solution ou None) ; les lignes sans solution sont ignorées si col_solution."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for col in (col_texte, col_solution):
        if col and (not rows or col not in rows[0]):
            sys.exit(f"Colonne '{col}' introuvable. Colonnes du fichier : "
                     f"{list(rows[0].keys()) if rows else '(fichier vide)'}")
    tickets = [(r.get(col_id) or str(i), (r[col_texte] or "").strip(),
                (r[col_solution] or "").strip() if col_solution else None)
               for i, r in enumerate(rows, 1)]
    return [t for t in tickets if t[1] and (col_solution is None or t[2])]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Tickets -> boucle LLM -> Qdrant (cas résolus seulement)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--column", default="probleme", help="colonne contenant le ticket")
    ap.add_argument("--id-column", default="id")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--solution-column", help="colonne de la solution du technicien : stockée telle quelle, "
                    "sans LLM (mode recommandé)")
    ap.add_argument("--anonymiser", action="store_true",
                    help="masque les données personnelles (regex + petit LLM) du ticket et de la solution avant stockage")
    ap.add_argument("--max-iter", type=int, default=bench_boucle.MAX_ITER)
    ap.add_argument("--collection", default=COLLECTION)
    ap.add_argument("--qdrant-url", default=QDRANT_URL)
    ap.add_argument("--embed-url", default=EMBED_URL)
    ap.add_argument("--embed-model", default=EMBED_MODEL)
    ap.add_argument("--llm-url", default=bench_boucle.BASE_URL)
    ap.add_argument("--llm-model", default=bench_boucle.MODEL)
    ap.add_argument("--reset", action="store_true", help="supprime et recrée la collection")
    ap.add_argument("--force", action="store_true", help="retraite les tickets déjà présents")
    args = ap.parse_args()

    for name, value in (
        ("QDRANT_URL", args.qdrant_url),
        ("EMBED_URL", args.embed_url),
        ("LLM_BASE_URL", args.llm_url if not args.solution_column else "inutile"),
    ):
        if not value:
            ap.error(f"{name} doit être défini dans .env ou fourni en argument.")

    # La boucle lit ces variables globales de bench_boucle
    bench_boucle.BASE_URL = args.llm_url
    bench_boucle.MODEL = args.llm_model

    tickets = charger(args.dataset, args.column, args.id_column, args.solution_column)
    anonymiser = None
    if args.anonymiser:
        import pipeline_glpi
        if not pipeline_glpi.SMALL_LLM_URL:
            sys.exit("--anonymiser demande le petit LLM (SMALL_LLM_URL ou SMALL_LLM_BASE_URL).")
        anonymiser = pipeline_glpi.anonymiser_texte
    if args.limit:
        tickets = tickets[:args.limit]

    # 1. Test de l'API d'embeddings + récupération de la dimension
    print(f"Test de l'API d'embeddings ({args.embed_url}) ...")
    try:
        dim = len(embed("test", args.embed_url, args.embed_model))
    except Exception as e:
        sys.exit(f"API d'embeddings injoignable : {e}")
    print(f"  OK, dimension des vecteurs : {dim}")

    # 2. Qdrant
    client = QdrantClient(url=args.qdrant_url)
    preparer_collection(client, args.collection, dim, args.reset)

    # 3. Boucle sur les tickets
    print(f"\n{len(tickets)} tickets à traiter (LLM : {args.llm_model} @ {args.llm_url})\n")
    stockes, non_resolus, ignores, erreurs, durees = 0, 0, 0, 0, []

    for n, (tid, pb, solution_tech) in enumerate(tickets, 1):
        if anonymiser:
            try:
                pb = anonymiser(pb)
                solution_tech = anonymiser(solution_tech) if solution_tech else solution_tech
            except Exception as e:
                print(f"[{n:>3}/{len(tickets)}] ticket {tid} : ERREUR anonymisation : {e} -> non stocké")
                erreurs += 1
                continue
        pid = point_id(pb)
        prefixe = f"[{n:>3}/{len(tickets)}] ticket {tid}"

        if not args.force and client.retrieve(collection_name=args.collection, ids=[pid]):
            print(f"{prefixe} : déjà dans Qdrant, ignoré (--force pour retraiter)")
            ignores += 1
            continue

        t0 = time.perf_counter()
        try:
            if solution_tech is not None:   # solution du technicien : rien à générer
                reponse, converge, nb_verifs, stats = solution_tech, True, 0, []
            else:
                reponse, converge, nb_verifs, stats = trouver_soluce(pb, args.max_iter)
        except Exception as e:
            print(f"{prefixe} : ERREUR boucle LLM : {e}")
            erreurs += 1
            continue
        duree = time.perf_counter() - t0
        durees.append(duree)

        if not converge:
            print(f"{prefixe} : non résolu après {nb_verifs} vérifs ({duree:.1f}s) -> non stocké")
            non_resolus += 1
            continue

        try:
            vecteur = embed(pb, args.embed_url, args.embed_model)
            client.upsert(
                collection_name=args.collection,
                points=[PointStruct(
                    id=pid,
                    vector=vecteur,
                    payload={
                        "ticket_id": tid,
                        "ticket": pb,
                        "solution": reponse,
                        "statut": "resolu",
                        "nb_verifs": nb_verifs,
                        "duree_s": round(duree, 2),
                        "tokens_generes": sum(getattr(s, "completion_tokens", 0) for s in stats),
                        "date": datetime.now(timezone.utc).isoformat(),
                    },
                )],
            )
        except Exception as e:
            print(f"{prefixe} : ERREUR embedding/Qdrant : {e}")
            erreurs += 1
            continue

        print(f"{prefixe} : " + ("solution du technicien" if solution_tech is not None
                                 else f"résolu en {duree:.1f}s ({nb_verifs} vérifs)") + " -> stocké dans Qdrant")
        stockes += 1

    # 4. Résumé
    total = client.count(collection_name=args.collection, exact=True).count
    print("\n" + "=" * 60)
    print(f"Stockés : {stockes} | non résolus : {non_resolus} | déjà présents : {ignores} | erreurs : {erreurs}")
    if durees and not args.solution_column:
        print(f"Temps boucle LLM / ticket : moy {statistics.mean(durees):.1f}s | "
              f"min {min(durees):.1f}s | max {max(durees):.1f}s")
    print(f"Points dans la collection '{args.collection}' : {total}")
    print("Dashboard : " + args.qdrant_url + "/dashboard")


if __name__ == "__main__":
    main()