"""
tests/test_api_key_session_security.py

Verifies Gemini model catalog updates, strict per-session API key isolation,
redaction, refusal of shared default session key binding, and memory scrubbing.
"""

import asyncio
import json
from fastapi.testclient import TestClient

from dashboard.server import app, session_manager
import vla.google_vla_agent as vla_mod
from vla.cost_tracker import DEFAULT_MODEL, PRICING_TABLE, redact_api_key, sanitize_api_key


EXPECTED_NEW_MODELS = (
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-robotics-er-2-preview",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
)


def test_supported_models_catalog_and_pricing():
    assert DEFAULT_MODEL == "gemini-3.8-flash"
    for model_id in EXPECTED_NEW_MODELS:
        assert model_id in PRICING_TABLE, f"Missing model in PRICING_TABLE: {model_id}"
        assert PRICING_TABLE[model_id]["input_per_million"] > 0
        assert PRICING_TABLE[model_id]["output_per_million"] > 0


def test_no_process_global_legacy_sdk_and_secret_redaction():
    assert vla_mod.HAS_LEGACY_GENAI is False
    assert sanitize_api_key("your_gemini_api_key_here") == ""

    fake_key = "AIzaSySecretDemoKey1234567890"
    fake_aq = "AQ.DemoShortLivedTokenExample123456"
    noisy = f"HTTP 400 at https://example.com?key={fake_key} header x-goog-api-key: {fake_aq}"
    cleaned = redact_api_key(noisy, fake_key)
    assert fake_key not in cleaned
    assert fake_aq not in cleaned
    assert "[REDACTED]" in cleaned


def test_api_key_strict_session_isolation_and_redaction():
    client = TestClient(app)
    sid_a = "sess_isolated_user_alpha_0001"
    sid_b = "sess_isolated_user_beta_0002"
    secret_a = "AIzaSyAlphaPrivateSessionOnly9999"

    # Reject binding a key without an explicit non-default session_id
    no_sid_resp = client.post("/api/vla/set_key", json={"api_key": secret_a, "model": "gemini-4-hydrogen"})
    assert no_sid_resp.status_code == 400

    # Bind key strictly to session A with a new model
    set_resp = client.post(
        "/api/vla/set_key",
        json={"api_key": secret_a, "model": "gemini-4-hydrogen", "session_id": sid_a},
    )
    assert set_resp.status_code == 200
    assert set_resp.json()["has_key"] is True
    assert set_resp.json()["model"] == "gemini-4-hydrogen"
    assert secret_a not in json.dumps(set_resp.json())

    sess_a = session_manager.get_or_create(sid_a)
    sess_b = session_manager.get_or_create(sid_b)

    # Confirm both agent and interpreter models synced cleanly ONLY in session A
    assert sess_a.vla_agent.api_key == secret_a
    assert sess_a.vla_agent.model_name == "gemini-4-hydrogen"
    assert sess_a.vla_agent.interpreter.api_key == secret_a
    assert sess_a.vla_agent.interpreter.model_name == "gemini-4-hydrogen"

    # Confirm session B has zero visibility or access to session A's key
    assert sess_b.vla_agent.api_key == ""
    assert sess_b.vla_agent.interpreter.api_key == ""

    info_a = client.get("/api/session/info", headers={"X-Session-ID": sid_a}).json()
    info_b = client.get("/api/session/info", headers={"X-Session-ID": sid_b}).json()
    assert info_a["has_api_key"] is True
    assert info_b["has_api_key"] is False
    assert secret_a not in json.dumps(info_a)
    assert secret_a not in json.dumps(info_b)

    telem_a = client.get("/api/telemetry", headers={"X-Session-ID": sid_a}).json()
    logs_a = client.get("/api/logs", headers={"X-Session-ID": sid_a}).json()
    assert secret_a not in json.dumps(telem_a)
    assert secret_a not in json.dumps(logs_a)

    # Confirm suspension scrubs in-memory API key immediately
    asyncio.run(sess_a.suspend("Security scrub test"))
    assert sess_a.vla_agent.api_key == ""
    assert sess_a.vla_agent.interpreter.api_key == ""


def test_studio_html_has_upgraded_models_session_only_privacy_and_no_pause_button():
    client = TestClient(app)
    resp = client.get("/studio")
    assert resp.status_code == 200
    html = resp.text
    for model_id in EXPECTED_NEW_MODELS:
        assert f'value="{model_id}"' in html
    assert "sessionStorage" in html
    assert "btn-pause-guide" not in html
    assert 'id="btn-pause"' not in html


    # Confirm clearing via set_key("", ...) works cleanly
    client.post(
        "/api/vla/set_key",
        json={"api_key": secret_a, "model": "gemini-robotics-er-2-preview", "session_id": sid_a},
    )
    assert sess_a.vla_agent.model_name == "gemini-robotics-er-2-preview"
    clear_resp = client.post(
        "/api/vla/set_key",
        json={"api_key": "", "model": "gemini-robotics-er-2-preview", "session_id": sid_a},
    )
    assert clear_resp.status_code == 200
    assert clear_resp.json()["has_key"] is False
    assert sess_a.vla_agent.api_key == ""
    assert sess_a.vla_agent.interpreter.api_key == ""


def test_studio_html_has_upgraded_models_session_only_privacy_and_no_pause_button():
    client = TestClient(app)
    resp = client.get("/studio")
    assert resp.status_code == 200
    html = resp.text
    for model_id in EXPECTED_NEW_MODELS:
        assert f'value="{model_id}"' in html
    assert "sessionStorage" in html
    assert "btn-pause-guide" not in html
    assert 'id="btn-pause"' not in html

