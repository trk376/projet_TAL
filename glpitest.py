#!/usr/bin/env python3
"""
Test de la boucle complète GLPI à partir de tickets.csv.

Colonnes attendues (séparateur ;) :
    id_probleme;nom_client;prenom_client;description_detaillee_pb_informatique

Pour chaque ligne tirée :
  1. le client (prenom + nom) est créé comme utilisateur Self-Service s'il n'existe pas
  2. le ticket est posté PAR ce client (il en est le demandeur)
  3. l'admin relit le ticket et ajoute un suivi

Variables d'environnement :
    GLPI_URL     (défaut http://localhost:8081/apirest.php)
    APP_TOKEN    obligatoire
    ADMIN_TOKEN  User Token de glpi (sinon login/mot de passe glpi/glpi)

Usage :
    python3 glpi_test_loop.py tickets.csv --count 5
    python3 glpi_test_loop.py tickets.csv --all
    python3 glpi_test_loop.py tickets.csv --cleanup   # supprime les clients du dataset
"""
import argparse
import csv
import os
import random
import re
import sys
import unicodedata

import requests

from local_env import load_environment

load_environment()

GLPI_URL = os.environ.get("GLPI_URL", "http://localhost:8081/apirest.php").rstrip("/")
APP_TOKEN = os.environ.get("APP_TOKEN", "")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN")
USER_PASSWORD = os.environ.get("GLPI_TEST_USER_PASSWORD", "")

COL_ID = "id_probleme"
COL_NOM = "nom_client"
COL_PRENOM = "prenom_client"
COL_DESC = "description_detaillee_pb_informatique"


# ---------- sessions ----------
def init_session(token=None, login=None, password=None):
    headers = {"App-Token": APP_TOKEN}
    auth = None
    if token:
        headers["Authorization"] = f"user_token {token}"
    else:
        auth = (login, password)
    r = requests.get(f"{GLPI_URL}/initSession", headers=headers, auth=auth, timeout=10)
    r.raise_for_status()
    return r.json()["session_token"]


def hdr(session):
    return {"Session-Token": session, "App-Token": APP_TOKEN,
            "Content-Type": "application/json"}


def kill_session(session):
    requests.get(f"{GLPI_URL}/killSession", headers=hdr(session), timeout=10)


def admin_session():
    if ADMIN_TOKEN:
        return init_session(token=ADMIN_TOKEN)
    return init_session(login="glpi", password="glpi")


# ---------- dataset ----------
def load_dataset(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    if rows and COL_DESC not in rows[0]:
        sys.exit(f"Colonnes trouvées : {list(rows[0].keys())} (attendu : {COL_DESC}, ...)")
    return rows


def make_login(row):
    """prenom.nom en minuscules, sans accents ni espaces : 'Jean-Marc Léon' -> jean-marc.leon"""
    def clean(s):
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
        return re.sub(r"[^a-z0-9-]", "", s.strip().lower().replace(" ", "-"))
    return f"{clean(row[COL_PRENOM])}.{clean(row[COL_NOM])}"


def to_ticket(row):
    desc = row[COL_DESC].strip()
    title = f"[{row[COL_ID]}] {desc[:60]}"
    return {"input": {"name": title, "content": desc, "type": 1, "urgency": 3}}


# ---------- utilisateurs ----------
def find_user(s_admin, name):
    r = requests.get(f"{GLPI_URL}/User", headers=hdr(s_admin),
                     params={"searchText[name]": name, "range": "0-50"}, timeout=10)
    r.raise_for_status()
    for u in r.json():
        if u.get("name") == name:
            return u["id"]
    return None


def self_service_profile_id(s_admin):
    r = requests.get(f"{GLPI_URL}/Profile", headers=hdr(s_admin),
                     params={"range": "0-50"}, timeout=10)
    r.raise_for_status()
    for p in r.json():
        if p["name"].lower().replace(" ", "-") == "self-service":
            return p["id"]
    return 1


def ensure_user(s_admin, row, profile_id, known):
    login = make_login(row)
    if login in known:
        return login
    if not find_user(s_admin, login):
        r = requests.post(f"{GLPI_URL}/User", headers=hdr(s_admin), timeout=10, json={
            "input": {
                "name": login,
                "realname": row[COL_NOM].strip(),
                "firstname": row[COL_PRENOM].strip(),
                "password": USER_PASSWORD,
                "password2": USER_PASSWORD,
                "_profiles_id": profile_id,
                "_entities_id": 0,
                "is_active": 1,
            }})
        if r.status_code >= 400:
            sys.exit(f"Création de {login} impossible : {r.text}")
        print(f"[setup] utilisateur créé : {login}")
    known.add(login)
    return login


def cleanup_users(s_admin, rows):
    for login in sorted({make_login(r) for r in rows}):
        uid = find_user(s_admin, login)
        if uid:
            requests.delete(f"{GLPI_URL}/User/{uid}", headers=hdr(s_admin),
                            params={"force_purge": "true"}, timeout=10)
            print(f"[cleanup] supprimé : {login}")


# ---------- boucle de test ----------
def run_once(s_admin, profile_id, known, row):
    login = ensure_user(s_admin, row, profile_id, known)

    # 1. création par le client
    s_user = init_session(login=login, password=USER_PASSWORD)
    try:
        r = requests.post(f"{GLPI_URL}/Ticket", headers=hdr(s_user),
                          json=to_ticket(row), timeout=10)
        r.raise_for_status()
        ticket_id = r.json()["id"]
        print(f"[{login}] ticket #{ticket_id} créé (problème {row[COL_ID]})")
    finally:
        kill_session(s_user)

    # 2. relecture + suivi par l'admin
    t = requests.get(f"{GLPI_URL}/Ticket/{ticket_id}", headers=hdr(s_admin), timeout=10).json()
    print(f"[admin] relu : statut={t['status']}")
    r = requests.post(f"{GLPI_URL}/ITILFollowup", headers=hdr(s_admin), timeout=10, json={
        "input": {"itemtype": "Ticket", "items_id": ticket_id,
                  "content": "Réponse automatique du test : ticket bien reçu."}})
    r.raise_for_status()
    print(f"[admin] suivi ajouté sur #{ticket_id}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", help="tickets.csv")
    p.add_argument("--count", type=int, default=1, help="nombre de tickets tirés au hasard")
    p.add_argument("--all", action="store_true", help="traiter tout le dataset")
    p.add_argument("--cleanup", action="store_true", help="supprime les clients du dataset")
    args = p.parse_args()

    if not APP_TOKEN:
        p.error("APP_TOKEN doit être défini dans .env.")
    if not ADMIN_TOKEN:
        p.error("ADMIN_TOKEN doit être défini dans .env.")
    if not args.cleanup and not USER_PASSWORD:
        p.error("GLPI_TEST_USER_PASSWORD doit être défini dans .env.")

    rows = load_dataset(args.dataset)
    if not rows:
        sys.exit("Dataset vide")

    s_admin = admin_session()
    try:
        if args.cleanup:
            cleanup_users(s_admin, rows)
            return
        profile_id = self_service_profile_id(s_admin)
        known = set()
        chosen = rows if args.all else random.sample(rows, min(args.count, len(rows)))
        for row in chosen:
            run_once(s_admin, profile_id, known, row)
    finally:
        kill_session(s_admin)


if __name__ == "__main__":
    main()