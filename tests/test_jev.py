import io
import json
import urllib.error

import pytest

from jev_compaction import jev

SECRET = "sk-test-not-a-real-key"


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def no_keys(monkeypatch, tmp_path):
    for name, _, _ in jev.ROUTES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(jev, "OPENROUTER_KEY_FILE", str(tmp_path / "no_such_key"))
    return monkeypatch


def test_key_file_is_last_resort_and_stripped(no_keys, tmp_path):
    key_file = tmp_path / "openrouter_key"
    key_file.write_text(SECRET + "\r\n", encoding="utf-8")
    no_keys.setattr(jev, "OPENROUTER_KEY_FILE", str(key_file))
    sent = capture(no_keys)
    jev.ask("s", {})
    assert sent["url"] == "https://openrouter.ai/api/alpha/decisions"
    assert sent["auth"] == f"Bearer {SECRET}"


def test_env_key_beats_key_file(no_keys, tmp_path):
    key_file = tmp_path / "openrouter_key"
    key_file.write_text("file-key-not-used", encoding="utf-8")
    no_keys.setattr(jev, "OPENROUTER_KEY_FILE", str(key_file))
    no_keys.setenv("OPENROUTER_API_KEY", SECRET)
    sent = capture(no_keys)
    jev.ask("s", {})
    assert sent["auth"] == f"Bearer {SECRET}"


def capture(monkeypatch, reply=b'{"answers": {"a:call": {"type": "noul", "noul": 0.9}}}'):
    sent = {}

    def urlopen(request, timeout):
        sent.update(url=request.full_url, body=json.loads(request.data),
                    auth=request.get_header("Authorization"))
        return FakeResponse(reply)
    monkeypatch.setattr(jev.urllib.request, "urlopen", urlopen)
    return sent


def test_missing_key_raises(no_keys):
    with pytest.raises(jev.JevError, match="TYPESAFE_API_KEY nor OPENROUTER_API_KEY"):
        jev.ask([], {})


def test_openrouter_route_sends_state_as_json_string(no_keys):
    no_keys.setenv("OPENROUTER_API_KEY", SECRET)
    sent = capture(no_keys)
    out = jev.ask([{"role": "user", "text": "hi"}], {"a:call": {"type": "noul", "instructions": "?"}})
    assert out["answers"]["a:call"]["noul"] == 0.9
    assert sent["url"] == "https://openrouter.ai/api/alpha/decisions"
    assert sent["body"]["model"] == "typesafe/jev-1.13"
    assert sent["body"]["state"] == '[{"role": "user", "text": "hi"}]'
    assert sent["auth"] == f"Bearer {SECRET}"


def test_official_key_wins_when_both_are_set(no_keys):
    no_keys.setenv("OPENROUTER_API_KEY", "other")
    no_keys.setenv("TYPESAFE_API_KEY", SECRET)
    sent = capture(no_keys)
    jev.ask("s", {})
    assert sent["url"] == "https://api.typesafe.ai/v1/systemone"
    assert sent["body"]["model"] == "jev-latest" and sent["auth"] == f"Bearer {SECRET}"


def test_http_error_carries_status_but_never_the_key(no_keys):
    no_keys.setenv("TYPESAFE_API_KEY", SECRET)

    def urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 422, "Bad", {}, io.BytesIO(b"bad question"))
    no_keys.setattr(jev.urllib.request, "urlopen", urlopen)
    with pytest.raises(jev.JevError) as err:
        jev.ask([], {})
    assert "HTTP 422" in str(err.value) and "bad question" in str(err.value)
    assert SECRET not in str(err.value)
