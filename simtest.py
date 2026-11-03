#!/usr/bin/env python3
"""
Script 2 : teste la similarité cosinus entre des tickets de test (dataset 2) et les tickets
résolus déjà stockés dans Qdrant (par ingest_qdrant.py).

Pour chaque ticket de test :
  - on calcule son embedding (API /v1/embeddings),
  - on interroge Qdrant (top k, score cosinus),
  - on compare au résultat attendu : colonne 'attendu' = oui (doit retrouver 'id_source') ou non.
Puis on teste plusieurs seuils pour voir lequel sépare le mieux les "oui" des "non".

Prérequis : pip install -r requirements.txt ; URLs configurées dans .env ;
Qdrant lancé ; VPN actif ; base remplie.

Usage :
    python test_similarite.py --dataset tickets_test_similarite.csv
    python test_similarite.py --dataset tickets_test_similarite.csv --seuil 0.8 --k 3
"""

import argparse
import csv
import os
import statistics
import sys
import time

import requests
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from local_env import load_environment

load_environment()

QDRANT_URL = os.getenv("QDRANT_URL", "").rstrip("/")
COLLECTION = "tickets_resolus"
EMBED_URL = os.getenv("EMBED_URL", "").rstrip("/")
EMBED_MODEL = "BAAI/bge-multilingual-gemma2"


def embed(text: str, url: str, model: str, retries: int = 3) -> list:
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(f"{url}/v1/embeddings",
                              json={"model": model, "input": text},
                              timeout=(5, 60))
            r.raise_for_status()
            return r.json()["data"][0]["embedding"]
        except (requests.RequestException, KeyError, IndexError, ValueError) as e:
            last = e
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Échec de l'appel embeddings après {retries} essais : {last}")


def chercher(client, collection, vecteur, k):
    res = client.query_points(
        collection_name=collection,
        query=vecteur,
        limit=k,
        with_payload=True,
        query_filter=Filter(must=[FieldCondition(key="statut", match=MatchValue(value="resolu"))]),
    )
    return res.points


def court(s: str, n: int = 55) -> str:
    s = (s or "").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def evaluer_seuil(rows, t):
    """Pour un seuil t : combien de 'oui' bien retrouvés, combien de 'non' bien rejetés."""
    oui = [r for r in rows if r["attendu"] == "oui"]
    non = [r for r in rows if r["attendu"] == "non"]
    oui_ok = sum(1 for r in oui if r["top1_score"] >= t and r["top1_ticket_id"] == r["id_source"])
    non_ok = sum(1 for r in non if r["top1_score"] < t)
    total = len(oui) + len(non)
    return oui_ok, len(oui), non_ok, len(non), (oui_ok + non_ok) / total if total else 0.0


def main():
    ap = argparse.ArgumentParser(description="Test de similarité cosinus sur Qdrant")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--k", type=int, default=3, help="nombre de voisins demandés")
    ap.add_argument("--seuil", type=float, default=None, help="seuil à appliquer dans l'affichage")
    ap.add_argument("--collection", default=COLLECTION)
    ap.add_argument("--qdrant-url", default=QDRANT_URL)
    ap.add_argument("--embed-url", default=EMBED_URL)
    ap.add_argument("--embed-model", default=EMBED_MODEL)
    ap.add_argument("--out", default="resultats_similarite.csv")
    args = ap.parse_args()

    for name, value in (
        ("QDRANT_URL", args.qdrant_url),
        ("EMBED_URL", args.embed_url),
    ):
        if not value:
            ap.error(f"{name} doit être défini dans .env ou fourni en argument.")

    client = QdrantClient(url=args.qdrant_url)
    if not client.collection_exists(args.collection):
        sys.exit(f"Collection '{args.collection}' introuvable : lance d'abord ingest_qdrant.py")
    n_base = client.count(collection_name=args.collection, exact=True).count
    if n_base == 0:
        sys.exit("La collection est vide : lance d'abord ingest_qdrant.py")

    with open(args.dataset, newline="", encoding="utf-8-sig") as f:
        tests = list(csv.DictReader(f))
    print(f"{n_base} tickets dans la base | {len(tests)} tickets de test | top {args.k}\n")

    rows = []
    for t in tests:
        try:
            pts = chercher(client, args.collection, embed(t["ticket"], args.embed_url, args.embed_model), args.k)
        except Exception as e:
            print(f"[{t['id']}] ERREUR : {e}")
            continue

        top1 = pts[0] if pts else None
        id_source = (t.get("id_source") or "").strip()
        rang = ""
        if t["attendu"] == "oui" and id_source:
            for i, p in enumerate(pts, 1):
                if str(p.payload.get("ticket_id")) == id_source:
                    rang = i
                    break
        rows.append({
            "id": t["id"],
            "attendu": t["attendu"],
            "id_source": id_source,
            "type": t.get("type", ""),
            "ticket": t["ticket"],
            "top1_score": top1.score if top1 else 0.0,
            "top1_ticket_id": str(top1.payload.get("ticket_id")) if top1 else "",
            "top1_ticket": top1.payload.get("ticket", "") if top1 else "",
            "rang_correct": rang,
            "scores_topk": " | ".join(f"{p.score:.3f}" for p in pts),
        })

    # --- Détail par ticket ---
    print(f"{'id':>3} {'attendu':<7} {'type':<26} {'score':>6} {'trouvé':>6} {'rang':>4}  ticket de test")
    for r in rows:
        trouve = r["top1_ticket_id"]
        marque = ""
        if args.seuil is not None:
            if r["attendu"] == "oui":
                bon = r["top1_score"] >= args.seuil and trouve == r["id_source"]
            else:
                bon = r["top1_score"] < args.seuil
            marque = "  OK" if bon else "  <-- raté"
        print(f"{r['id']:>3} {r['attendu']:<7} {r['type']:<26} {r['top1_score']:6.3f} "
              f"{trouve:>6} {str(r['rang_correct']):>4}  {court(r['ticket'])}{marque}")

    # --- Distribution des scores ---
    print("\nScore du meilleur voisin (top 1) :")
    for groupe in ("oui", "non"):
        sc = [r["top1_score"] for r in rows if r["attendu"] == groupe]
        if sc:
            print(f"  attendu = {groupe:<3} : n={len(sc):<3} min {min(sc):.3f} | moy {statistics.mean(sc):.3f} | max {max(sc):.3f}")
    types = sorted({r["type"] for r in rows if r["attendu"] == "non" and r["type"]})
    for ty in types:
        sc = [r["top1_score"] for r in rows if r["type"] == ty]
        print(f"    dont {ty:<26} : max {max(sc):.3f}")

    # --- Test de seuils ---
    print("\nSeuil | 'oui' retrouvés | 'non' rejetés | exactitude")
    for t in [x / 100 for x in range(30, 100, 5)]:
        a, na, b, nb, acc = evaluer_seuil(rows, t)
        print(f" {t:.2f} |   {a:>3}/{na:<3}       |   {b:>3}/{nb:<3}     |  {acc:5.0%}")

    grille = [x / 100 for x in range(30, 100)]
    scores = [(evaluer_seuil(rows, t)[4], t) for t in grille]
    best = max(s for s, _ in scores)
    meilleurs = [t for s, t in scores if s == best]
    print(f"\nMeilleure exactitude : {best:.0%} pour des seuils entre {min(meilleurs):.2f} et {max(meilleurs):.2f} "
          f"(milieu : {statistics.median(meilleurs):.2f})")
    print("À prendre avec prudence : petit échantillon, à confirmer avec plus de tickets.")

    # --- Export ---
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Résultats détaillés : {args.out}")


if __name__ == "__main__":
    main()