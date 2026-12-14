"""Validation depuis GLPI : note « à valider », décision du technicien (plugin), application."""
import sqlite3

import chatbot
import pipeline_glpi as pg

DEMANDEUR, TECH, BOT = "5", "7", "2"


class FauxGLPI:
    def __init__(self):
        self.suivis, self.supprimes, self.notifs = [], [], []
        self.prochain = 100

    def poster_suivi(self, ticket_id, content, prive, notifier=True):
        self.prochain += 1
        self.suivis.append({"id": self.prochain, "users_id": BOT, "content": content,
                            "is_private": int(prive)})
        self.notifs.append(notifier)
        return self.prochain

    def supprimer_suivi(self, suivi_id):
        self.supprimes.append(suivi_id)

    def lire_suivis(self, ticket_id):
        return list(self.suivis)

    def lire_ticket(self, ticket_id):
        return {"id": int(ticket_id), "status": 2, "users_id_recipient": DEMANDEUR}

    def identifiant_bot(self):
        return BOT

    def ajouter(self, content, auteur, prive):
        self.prochain += 1
        self.suivis.append({"id": self.prochain, "users_id": auteur, "content": content,
                            "is_private": int(prive)})
        return self.prochain


def decision(rid, choix="ajouter"):
    # texte exact écrit par glpi_plugin/assistantia/ajax/validation.php
    return f"[Assistant IA] Décision du technicien : ajouter … [decision #{rid} {choix}]"


def base_avec_reponse(tmp_path, ticket="9"):
    db = str(tmp_path / "t.db"); pg.creer_base(db)
    rid = pg.enregistrer_reponse(ticket, "pb", "rép", 0.3, 1, 2.0, 5, db, branche="3_generation")
    pg.confirmer_envoi(ticket, db)
    return db, rid


def test_note_a_valider_privee_sans_mail_et_remplacee(tmp_path):
    db, rid = base_avec_reponse(tmp_path)
    glpi = FauxGLPI()
    premier = pg.signaler_validation("9", glpi, db)
    assert glpi.suivis[0]["is_private"] == 1 and glpi.notifs == [False]
    assert f"[validation #{rid}]" in glpi.suivis[0]["content"]
    second = pg.signaler_validation("9", glpi, db)          # nouvelle réponse dans la conversation
    assert glpi.supprimes == [premier]
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT suivi_validation_id FROM reponses_en_attente").fetchone()[0] == second


def test_pas_de_note_si_envoi_non_confirme(tmp_path):
    db = str(tmp_path / "t.db"); pg.creer_base(db)
    pg.enregistrer_reponse("9", "pb", "rép", 0.3, 1, 2.0, 5, db)
    glpi = FauxGLPI()
    assert pg.signaler_validation("9", glpi, db) is None and glpi.suivis == []


def test_decisions_non_valables_ignorees():
    glpi = FauxGLPI()
    marqueur = glpi.ajouter("[Assistant IA] Réponse à valider [validation #3]", BOT, True)
    glpi.ajouter(decision(3), TECH, False)                                   # publique
    glpi.ajouter(decision(3), DEMANDEUR, True)                               # du demandeur
    glpi.ajouter(decision(4), TECH, True)                                    # autre réponse
    glpi.ajouter(pg.GLPI_PRIVATE_PREFIX + "brouillon [decision #3 ajouter]", BOT, True)  # texte de LLM
    assert pg.lire_decision_glpi(3, glpi.lire_suivis("9"), marqueur, DEMANDEUR) is None
    glpi.ajouter(decision(3, "refuser"), TECH, True)
    assert pg.lire_decision_glpi(3, glpi.lire_suivis("9"), marqueur, DEMANDEUR) == (False, TECH)


def test_decision_avant_la_note_ignoree():
    glpi = FauxGLPI()
    glpi.ajouter(decision(3), TECH, True)
    marqueur = glpi.ajouter("[Assistant IA] Réponse à valider [validation #3]", BOT, True)
    assert pg.lire_decision_glpi(3, glpi.lire_suivis("9"), marqueur, DEMANDEUR) is None


def test_application_une_seule_fois_avec_bilan(tmp_path, monkeypatch):
    db, rid = base_avec_reponse(tmp_path)
    glpi = FauxGLPI()
    pg.signaler_validation("9", glpi, db)
    appels = []
    monkeypatch.setattr(pg, "upsert_qdrant", lambda *a, **k: appels.append(a[0]))
    assert pg.appliquer_decisions_glpi(glpi, db) == 0        # pas encore de décision
    glpi.ajouter(decision(rid), TECH, True)
    assert pg.appliquer_decisions_glpi(glpi, db) == 1 and appels == ["9"]
    assert pg.appliquer_decisions_glpi(glpi, db) == 0 and appels == ["9"]
    bilan = glpi.suivis[-1]
    assert bilan["is_private"] == 1 and f"[memoire #{rid} ajoutee]" in bilan["content"]
    assert glpi.notifs[-1] is False
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT statut FROM reponses_en_attente").fetchone()[0] == "valide"


def test_refus_sans_ecriture_memoire(tmp_path, monkeypatch):
    db, rid = base_avec_reponse(tmp_path)
    glpi = FauxGLPI()
    pg.signaler_validation("9", glpi, db)
    monkeypatch.setattr(pg, "upsert_qdrant", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    glpi.ajouter(decision(rid, "refuser"), TECH, True)
    assert pg.appliquer_decisions_glpi(glpi, db) == 1
    assert f"[memoire #{rid} refusee]" in glpi.suivis[-1]["content"]


def test_echec_memoire_retente_plus_tard(tmp_path, monkeypatch):
    db, rid = base_avec_reponse(tmp_path)
    glpi = FauxGLPI()
    pg.signaler_validation("9", glpi, db)
    glpi.ajouter(decision(rid), TECH, True)

    def panne(*a, **k):
        raise RuntimeError("Qdrant indisponible")
    monkeypatch.setattr(pg, "upsert_qdrant", panne)
    assert pg.appliquer_decisions_glpi(glpi, db) == 0
    monkeypatch.setattr(pg, "upsert_qdrant", lambda *a, **k: None)
    assert pg.appliquer_decisions_glpi(glpi, db) == 1


def test_decision_ne_fait_pas_croire_a_une_reprise_technicien(tmp_path):
    db = str(tmp_path / "t.db"); pg.creer_base(db)
    pg.sauver_conversation("9", "attente_utilisateur", chatbot.EtatConversation(), db,
                           demandeur_id=DEMANDEUR, dernier_suivi_vu=100)
    glpi = FauxGLPI()
    glpi.ajouter(decision(1), TECH, True)
    assert pg.continuer_conversation("9", glpi, db) == "rien_de_nouveau"
    assert pg.lire_conversation("9", db)["etat"] == "attente_utilisateur"
