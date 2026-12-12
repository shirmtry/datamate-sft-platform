import threading

import pytest
import requests

from datamate.api_agent import ApiBlocked, ExternalTrainAgent


class Response:
    def __init__(self, status, payload=None, headers=None, body="synthetic-secret"):
        self.status_code = status
        self._payload = payload or {}
        self.headers = headers or {}
        self.text = body

    def json(self):
        return self._payload


class Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def agent(provider="groq", responses=()):
    value = ExternalTrainAgent.__new__(ExternalTrainAgent)
    value.provider = provider
    value.model = "synthetic-model"
    value.session = Session(responses)
    value.request_log = []
    value._request_lock = threading.Lock()
    value._next_request_at = 0.0
    return value


def test_429_retries_are_bounded_and_then_return_supported_groq_response(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-secret")
    monkeypatch.setattr("datamate.api_agent.time.sleep", lambda _seconds: None)
    value = agent(responses=[Response(429, headers={"Retry-After": "2"}),
                             Response(200, {"model": "synthetic-model", "choices": [
                                 {"message": {"content": "SELECT 1"}}], "usage": {"total_tokens": 3}})])

    text, metadata = value._request([{"role": "user", "content": "TRAIN only"}])

    assert text == "SELECT 1"
    assert metadata["endpoint"] == "/chat/completions"
    assert value.MAX_COMPLETION_TOKENS == 3072
    assert len(metadata["request_attempts"]) == 2
    assert metadata["request_attempts"][0]["retry_delay_seconds"] == 2
    assert len(value.session.calls) == 2
    assert all("Authorization" in call[1]["headers"] for call in value.session.calls)
    assert "synthetic-secret" not in str(value.request_log)
    assert all("response" not in item and "prompt" not in item for item in value.request_log)


def test_403_is_terminal_and_does_not_retry_or_log_response_body(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-secret")
    value = agent("configured", [Response(403, body="synthetic-secret")])

    with pytest.raises(ApiBlocked, match="HTTP 403"):
        value._request([])

    assert len(value.session.calls) == 1
    assert value.request_log == [{"provider": "configured", "endpoint": "/responses",
                                  "attempt": 1, "http_status": 403}]
    assert "synthetic-secret" not in str(value.request_log)


def test_repeated_429_stops_at_maximum_attempts(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-secret")
    monkeypatch.setattr("datamate.api_agent.time.sleep", lambda _seconds: None)
    value = agent(responses=[Response(429), Response(429), Response(429)])

    with pytest.raises(ApiBlocked, match="after bounded retries"):
        value._request([])

    assert len(value.session.calls) == value.MAX_REQUEST_ATTEMPTS == 3
    assert [item["http_status"] for item in value.request_log] == [429, 429, 429]
    assert "synthetic-secret" not in str(value.request_log)


def test_temporary_transport_error_retries_but_does_not_log_exception_text(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-secret")
    monkeypatch.setattr("datamate.api_agent.time.sleep", lambda _seconds: None)
    value = agent(responses=[requests.Timeout("synthetic-secret"),
                             Response(200, {"choices": [{"message": {"content": "SELECT 1"}}]})])

    text, _ = value._request([])

    assert text == "SELECT 1"
    assert len(value.session.calls) == 2
    assert value.request_log[0]["transport_error"] == "Timeout"
    assert "synthetic-secret" not in str(value.request_log)
