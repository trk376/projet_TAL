"""Les doublures HTTP répondent comme les vrais services et injectent les pannes demandées."""
import requests

from banc_test.mock_services import MockServices


def test_embeddings_rerank_chat_and_faults():
    with MockServices() as mock:
        r = requests.post(mock.base + "/v1/embeddings", json={"model": "m", "input": "imprimante hors ligne"},
                          timeout=5)
        assert len(r.json()["data"][0]["embedding"]) > 0
        r = requests.post(mock.base + "/rerank", json={"model": "m", "query": "imprimante",
                                                       "documents": ["imprimante hors ligne", "salle"]}, timeout=5)
        assert r.ok
        r = requests.post(mock.base + "/v1/chat/completions", json={
            "model": mock.small_model, "messages": [{"role": "user", "content": "Réponds OK."}]}, timeout=5)
        assert r.json()["choices"][0]["message"]["content"]
        mock.set_fault("embeddings", "500")
        r = requests.post(mock.base + "/v1/embeddings", json={"model": "m", "input": "x"}, timeout=5)
        assert r.status_code == 500
        mock.clear_faults()
        r = requests.post(mock.base + "/v1/embeddings", json={"model": "m", "input": "x"}, timeout=5)
        assert r.ok


def test_glpi_tickets_and_followups():
    with MockServices() as mock:
        mock.add_ticket(42, "[BANC-TEST] t", "<p>texte</p>")
        headers = {"App-Token": "a", "Authorization": "user_token u"}
        session = requests.get(mock.glpi_url + "/initSession", headers=headers, timeout=5).json()["session_token"]
        headers["Session-Token"] = session
        assert requests.get(mock.glpi_url + "/Ticket/42", headers=headers, timeout=5).json()["id"] == 42
        r = requests.post(mock.glpi_url + "/ITILFollowup", headers=headers, timeout=5, json={
            "input": {"itemtype": "Ticket", "items_id": 42, "content": "réponse", "is_private": 0}})
        assert r.status_code in (200, 201)
        assert len(mock.followups(42)) == 1
