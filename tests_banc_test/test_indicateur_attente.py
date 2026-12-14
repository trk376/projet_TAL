"""Indicateur « l'assistant analyse… » : affiché pendant le traitement, toujours effacé ensuite."""
import pytest

import pipeline_glpi as pg


class FauxGLPI:
    def __init__(self, echec_post=False, echec_delete=False):
        self.postes, self.supprimes = [], []
        self.echec_post, self.echec_delete = echec_post, echec_delete

    def poster_suivi(self, ticket_id, content, prive, notifier=True):
        if self.echec_post:
            raise RuntimeError("GLPI indisponible")
        assert notifier is False, "le message d'attente ne doit jamais notifier"
        self.postes.append((ticket_id, content, prive))
        return 42

    def supprimer_suivi(self, suivi_id):
        if self.echec_delete:
            raise RuntimeError("GLPI indisponible")
        self.supprimes.append(suivi_id)


def test_affiche_public_puis_supprime(tmp_path):
    db = str(tmp_path / "t.db"); pg.creer_base(db)
    glpi = FauxGLPI()
    with pg.indicateur_attente("7", glpi, db) as fid:
        assert fid == 42 and not glpi.supprimes
    (tid, contenu, prive), = glpi.postes
    assert tid == "7" and prive is False and contenu.startswith(pg.GLPI_AUTO_PREFIX)
    assert glpi.supprimes == [42]


def test_supprime_meme_si_le_traitement_plante(tmp_path):
    db = str(tmp_path / "t.db"); pg.creer_base(db)
    glpi = FauxGLPI()
    with pytest.raises(ValueError):
        with pg.indicateur_attente("7", glpi, db):
            raise ValueError("échec du chatbot")
    assert glpi.supprimes == [42]


def test_un_echec_glpi_ne_bloque_pas_la_reponse(tmp_path):
    db = str(tmp_path / "t.db"); pg.creer_base(db)
    for glpi in (FauxGLPI(echec_post=True), FauxGLPI(echec_delete=True)):
        with pg.indicateur_attente("7", glpi, db):
            pass


def test_desactivable_et_absent_en_dry_run(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db"); pg.creer_base(db)
    with pg.indicateur_attente("7", None, db) as fid:
        assert fid is None
    monkeypatch.setattr(pg, "GLPI_INDICATEUR_ATTENTE", False)
    glpi = FauxGLPI()
    with pg.indicateur_attente("7", glpi, db):
        pass
    assert glpi.postes == [] and glpi.supprimes == []


def test_le_faux_glpi_du_banc_supprime_le_suivi():
    from banc_test.mock_services import MockServices
    with MockServices() as mock:
        env = mock.glpi_env()
        client = pg.GLPIClient.__new__(pg.GLPIClient)
        import requests
        client.session = requests.Session()
        client.base_url = env["GLPI_URL"].rstrip("/")
        client.app_token, client.session_token = env["GLPI_APP_TOKEN"], "mock-session"
        mock.add_ticket(5, "t", "<p>x</p>")
        fid = mock.state.next_followup
        with mock.state.lock:
            mock.state.glpi_followups.append({"id": fid, "items_id": 5, "users_id": 1, "content": "x"})
        client._headers = lambda: {"App-Token": "mock-app-token", "Session-Token": "mock-session"}
        client.supprimer_suivi(fid)
        assert mock.followups(5) == []


def test_sans_notification_cote_api_glpi():
    """Le JSON réellement envoyé à GLPI porte _disablenotif, à l'ajout comme à la suppression."""
    envoyes = []

    class Reponse:
        def raise_for_status(self): pass
        def json(self): return {"id": 9}

    class Session:
        def post(self, url, **kw): envoyes.append(("POST", url, kw["json"])); return Reponse()
        def delete(self, url, **kw): envoyes.append(("DELETE", url, kw["json"])); return Reponse()

    client = pg.GLPIClient.__new__(pg.GLPIClient)
    client.session, client.base_url, client.db_path = Session(), "http://glpi", ":memory:"
    client._headers = lambda: {}
    import unittest.mock as um
    with um.patch.object(pg, "mesurer", lambda t, e, f, d=None: f()):
        client.poster_suivi("3", "x", prive=False, notifier=False)
        client.poster_suivi("3", "réponse", prive=False)
        client.supprimer_suivi(9)
    assert envoyes[0][2]["input"]["_disablenotif"] is True
    assert "_disablenotif" not in envoyes[1][2]["input"]          # la vraie réponse notifie normalement
    assert envoyes[2] == ("DELETE", "http://glpi/ITILFollowup",
                          {"input": {"id": 9, "_disablenotif": True}, "force_purge": True})


def test_texte_attente_reconnu_par_le_plugin_glpi():
    from pathlib import Path
    php = (Path(pg.__file__).parent / "glpi_plugin/assistantia/ajax/etat.php").read_text()
    marqueur = php.split("ASSISTANTIA_MARQUEUR = '", 1)[1].split("'", 1)[0]
    assert marqueur in pg.GLPI_TEXTE_ATTENTE
