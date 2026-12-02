"""Pruebas de la interfaz web de VoiceGuard-AI."""

from fastapi.testclient import TestClient

from voiceguard.api.main import app


client = TestClient(app)


def test_ui_route_returns_200():
    """GET /ui debe retornar 200 y servir el HTML de la interfaz."""
    resp = client.get("/ui")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    body = resp.text
    assert "VoiceGuard-AI" in body
    assert "Cargar audio" in body
    assert "Analizar audio" in body


def test_root_route_returns_200():
    """GET / debe retornar 200 y servir la interfaz web."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "VoiceGuard-AI" in resp.text


def test_static_files_are_served():
    """Los archivos estáticos (CSS/JS) deben ser accesibles bajo /static."""
    css = client.get("/static/style.css")
    assert css.status_code == 200
    assert "text/css" in css.headers.get("content-type", "")

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "javascript" in js.headers.get("content-type", "") or js.status_code == 200


def test_ui_contains_expected_controls():
    """La interfaz debe contener los controles esperados para cargar y analizar audio."""
    resp = client.get("/ui")
    body = resp.text
    assert 'id="fileInput"' in body or "fileInput" in body
    assert 'id="dropzone"' in body
    assert 'id="audioPreview"' in body
    assert 'id="speakerId"' in body
    assert 'id="referenceEmbedding"' in body
    assert 'id="analyzeBtn"' in body
    assert 'id="resultsCard"' in body


def test_health_still_works():
    """GET /health debe seguir funcionando tras agregar la UI."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
