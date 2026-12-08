import os

os.environ.setdefault("RVA_SOURCE", "demo")
os.environ.setdefault("RVA_DEVICE", "cpu")
os.environ.setdefault("RVA_USE_MP", "0")
os.environ.setdefault("RVA_CLASSES", "person")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_smoke_endpoints():
    from fastapi.testclient import TestClient
    from app.webapp import app

    with TestClient(app) as client:
        r = client.get("/healthz")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        r = client.get("/api/status")
        assert r.status_code == 200
        assert "detector" in r.json()

        r = client.get("/api/telemetry")
        assert r.status_code == 200
        assert "frames_processed" in r.json()

        r = client.get("/api/heatmap")
        assert r.status_code == 200

        r = client.get("/api/zones")
        assert r.status_code == 200

        r = client.get("/admin")
        assert r.status_code == 200

        r = client.get("/monitor")
        assert r.status_code == 200

        r = client.get("/api/export/history.csv")
        assert r.status_code == 200

        r = client.get("/api/meraki/status")
        assert r.status_code == 200


def test_smoke_zones_roundtrip():
    from fastapi.testclient import TestClient
    from app.webapp import app

    with TestClient(app) as client:
        zones = [{"name": "testzone", "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]]}]
        r = client.post("/api/zones", json={"zones": zones})
        assert r.status_code == 200
        r = client.get("/api/zones")
        assert any(z["name"] == "testzone" for z in r.json()["zones"])
