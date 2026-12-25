from fastapi.testclient import TestClient

from api.app import create_app
from vigie.engine.engine import FraudEngine


def client():
    return TestClient(create_app(FraudEngine()))


TX = {"txn_id": "DX260830.000001", "timestamp": "2026-08-30T10:00:00", "txn_type": "TRANSFERT",
      "account_id": "C4N7QX2A", "counterparty_id": "CB2HT9KD", "counterparty_type": "USER",
      "amount": 5000, "balance_before": 152300, "device_id": "5e33124b8a19"}


def test_health():
    with client() as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"


def test_normal_then_account_takeover():
    with client() as c:
        assert c.post("/score", json=TX).json()["decision"] == "ACCEPTER"
        c.post("/events", json={"account_id": "C4N7QX2A", "timestamp": "2026-08-30T10:05:00",
                                "event_type": "REINIT_PIN", "device_id": "9f3c2a71be04"})
        c.post("/events", json={"account_id": "C4N7QX2A", "timestamp": "2026-08-30T10:06:00",
                                "event_type": "CONNEXION_NOUVEL_APPAREIL", "device_id": "9f3c2a71be04"})
        body = c.post("/score", json={**TX, "txn_id": "DX260830.000002", "timestamp": "2026-08-30T10:10:00",
                                      "counterparty_id": "CZ8RKM3T", "amount": 145000, "balance_before": 147250,
                                      "device_id": "9f3c2a71be04"}).json()
        assert body["decision"] == "BLOQUER"
        assert {"reinit_pin", "nouvel_appareil", "vidage_compte"} <= set(body["signals"])
        assert body["reasons"]
        assert c.get("/metrics").json()["operations_scorees"] == 2


def test_invalid_payload_rejected():
    with client() as c:
        assert c.post("/score", json={**TX, "amount": -10}).status_code == 422
        assert c.post("/score", json={**TX, "txn_type": "COFFRE"}).status_code == 422


def takeover(c, day, hour, minute):
    """Même tentative de prise de contrôle : appareil inconnu, même mule, 99 % du solde."""
    return c.post("/score", json={**TX, "txn_id": None, "timestamp": f"2026-08-{day}T{hour:02d}:{minute:02d}:00",
                                  "counterparty_id": "CZ8RKM3T", "amount": 145000, "balance_before": 147250,
                                  "device_id": "9f3c2a71be04"}).json()


def test_blocked_attempts_do_not_teach_the_engine():
    """Une opération bloquée n'a pas lieu : répéter la tentative ne rend pas le fraudeur « habituel »."""
    with client() as c:
        for d in range(10, 20):
            c.post("/score", json={**TX, "timestamp": f"2026-08-{d}T12:00:00"})
        c.post("/events", json={"account_id": "C4N7QX2A", "timestamp": "2026-08-20T10:05:00",
                                "event_type": "REINIT_PIN", "device_id": "9f3c2a71be04"})
        first = takeover(c, 20, 10, 10)
        assert first["decision"] == "BLOQUER"
        for minute in range(11, 15):
            assert takeover(c, 20, 10, minute)["decision"] == "BLOQUER"
        # Deux jours plus tard, la réinitialisation du PIN n'est plus récente : l'appareil et la mule
        # doivent encore être reconnus comme nouveaux.
        later = takeover(c, 22, 14, 0)
        assert {"nouvel_appareil", "nouveau_beneficiaire", "montant_anormal"} <= set(later["signals"])
        assert later["decision"] != "ACCEPTER"


def test_blocked_attempts_still_count_as_failed_attempts():
    """L'opération bloquée reste visible : elle compte dans la vélocité et les échecs répétés."""
    with client() as c:
        c.post("/score", json=TX)
        c.post("/events", json={"account_id": "C4N7QX2A", "timestamp": "2026-08-30T10:05:00",
                                "event_type": "REINIT_PIN", "device_id": "9f3c2a71be04"})
        answers = [takeover(c, 30, 10, minute) for minute in (10, 11, 12)]
        assert [a["decision"] for a in answers] == ["BLOQUER"] * 3
        assert "echecs_repetes" in answers[2]["signals"]


def test_known_status_is_recorded_as_is():
    """Rejeu d'historique : si le statut final est connu, c'est lui qui compte, pas la décision du moteur."""
    with client() as c:
        c.post("/score", json=TX)
        c.post("/events", json={"account_id": "C4N7QX2A", "timestamp": "2026-08-30T10:05:00",
                                "event_type": "REINIT_PIN", "device_id": "9f3c2a71be04"})
        done = {**TX, "timestamp": "2026-08-30T10:10:00", "counterparty_id": "CZ8RKM3T", "amount": 145000,
                "balance_before": 147250, "device_id": "9f3c2a71be04", "status": "REUSSIE"}
        assert c.post("/score", json=done).json()["decision"] == "BLOQUER"
        again = c.post("/score", json={**done, "timestamp": "2026-08-30T10:20:00"}).json()
        assert "nouveau_beneficiaire" not in again["signals"]
