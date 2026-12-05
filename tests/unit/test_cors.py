from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import configure_cors

ORIGIN = "https://scribe-lab.example"


def preflight(origins):

    app = FastAPI()
    app.post("/v1/query")(lambda: {})
    configure_cors(app, origins)

    return TestClient(app).options(
        "/v1/query",
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-API-Key, X-Client-Id",
        },
    )


def test_configured_origin_gets_the_cors_headers():

    resp = preflight([ORIGIN])

    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == ORIGIN
    assert "x-client-id" in resp.headers["access-control-allow-headers"].lower()


def test_another_origin_is_not_allowed():

    resp = preflight(["https://otro.example"])

    assert "access-control-allow-origin" not in resp.headers


def test_without_origins_there_is_no_cors():

    resp = preflight([])

    assert "access-control-allow-origin" not in resp.headers
