"""Secret redaction before anything goes to Jev, and in kept heads / lines / the decision log."""
import json

import pytest

from jev_compaction import hook
from jev_compaction.core import Config, build_state, compact, redact_secrets
from test_core import _calls_history, _run, fake_ask, res, use

PRIVATE_KEY = ("-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAxampleexampleexampleexample\n"
               "abcdefghijklmnop0123456789\n-----END RSA PRIVATE KEY-----")
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123def456ghi"
SECRETS = {   # sample text -> the part that must not survive
    "key sk-abcdefghijklmnopqrstuvwx1234 end": "sk-abcdefghijklmnopqrstuvwx1234",
    "stripe sk_live_51H8abcdefghijkl end": "sk_live_51H8abcdefghijkl",
    "gh ghp_" + "A1b2C3d4E5" * 4 + " end": "ghp_" + "A1b2C3d4E5" * 4,
    "gh gho_" + "Z9y8X7w6V5" * 4 + " end": "gho_" + "Z9y8X7w6V5" * 4,
    "gh ghs_" + "Q1w2E3r4T5" * 4 + " end": "ghs_" + "Q1w2E3r4T5" * 4,
    "pat github_pat_11ABCDEFG0abcdefghijklmnopqrstuv end": "github_pat_11ABCDEFG0abcdefghijklmnopqrstuv",
    "slack xoxb-1234567890-abcdefghijkl end": "xoxb-1234567890-abcdefghijkl",
    "aws AKIAIOSFODNN7EXAMPLE end": "AKIAIOSFODNN7EXAMPLE",
    "Authorization header: Bearer abcdef1234567890xyzTOKEN end": "abcdef1234567890xyzTOKEN",
    "jwt " + JWT + " end": JWT,
    "pem " + PRIVATE_KEY + " end": "MIIEowIBAAKCAQEAxampleexampleexampleexample",
    "config api_key = abcd1234efgh5678": "abcd1234efgh5678",
    "BOT_TOKEN=123456:ABCdefGhIJKlmNoPQRsTUVwxyZ": "123456:ABCdefGhIJKlmNoPQRsTUVwxyZ",
    'json {"password": "hunter2hunter2"}': "hunter2hunter2",
    "secret: 'topsecretvalue99'": "topsecretvalue99",
    "url https://deploy:p4ssw0rd@example.com/repo.git": "p4ssw0rd",
    "hook https://discord.com/api/webhooks/123456789012/AbCdEf-ghIJkl_mnOP end": "AbCdEf-ghIJkl_mnOP",
    "ALARM_WEBHOOK_URL=https://discord.com/api/webhooks/1/abc": "webhooks/1/abc",
}


@pytest.mark.parametrize("text,secret", list(SECRETS.items()))
def test_each_secret_kind_is_blanked(text, secret):
    out = redact_secrets(text)
    assert secret not in out, out
    assert "[redacted" in out


def test_key_value_keeps_the_key_and_blanks_the_value():
    assert redact_secrets("api_key = abcd1234efgh5678") == "api_key = [redacted]"
    assert redact_secrets("ALARM_WEBHOOK_URL=https://discord.com/api/webhooks/1/abc") == "ALARM_WEBHOOK_URL=[redacted]"
    assert redact_secrets("password: hunter2 and more") == "password: [redacted] and more"


def test_redaction_is_idempotent():
    for text in SECRETS:
        once = redact_secrets(text)
        assert redact_secrets(once) == once


@pytest.mark.parametrize("text", [
    "PVTI_lAHOBjeGrM4BkcG0zg9W9Hs", "PVT_kwHOBjeGrM4BkcG0 field PVTSSF_lAHOBjeGrM4BkcG0zg9W9Hs",
    "example-project-team PR #39 merged", "see pull/49 and issues/22#issuecomment-5883893975",
    "61 passed in 4.12s", "MERGED 5ba2c1f9d0 into main", "board: Done", "head 0e63b46",
    "task-manager-tool-1234567890abcd", "risk-assessment-for-the-quarterly-report-v2", "disk-usage-report-2026",
    "max_tokens=1024 and tokens: 500", "TOKEN_COUNT=5", "https://github.com/example-project/example-project-team/pull/49",
    "mail person@example.com about it", "AKIA1234", "eyJ is a prefix", "the password policy is documented",
    "ALARM_ENABLED=true", "uuid 3f2b8c1e-5d4a-4e7b-9a10-1c2d3e4f5a6b", "BEGIN of the block, PRIVATE notes",
])
def test_non_secrets_are_not_over_redacted(text):
    assert redact_secrets(text) == text


# --- the state and the questions that go to Jev ------------------------------------------------------

def _secret_messages():
    s = list(SECRETS.items())
    return [
        {"role": "user", "content": "use " + s[0][0] + " and " + s[9][0]},
        {"role": "assistant", "content": [{"type": "text", "text": "noted " + s[2][0]},
                                          use("c0", "Bash", command="curl -H 'Authorization: Bearer abcdef1234567890xyzTOKEN' " + s[3][0],
                                              env={"GITHUB": s[4][0], "nested": [s[5][0], {"deep": s[6][0]}]})]},
        {"role": "user", "content": [res("c0", "out " + s[7][0] + " " + s[10][0] + " " + s[15][0] + " " + s[16][0])]},
        {"role": "assistant", "content": [use("c1", "Read", file_path="/tmp/" + s[1][0].split()[1] + ".txt")]},
        {"role": "user", "content": [res("c1", s[11][0] + " " + s[12][0] + " " + s[13][0] + " " + s[14][0] + " " + s[17][0])]},
        {"role": "assistant", "content": "done"},
    ]


def test_nothing_secret_reaches_the_jev_payload_state_or_questions():
    captured = []

    def ask(state, questions):
        captured.append(json.dumps(state, ensure_ascii=False) + json.dumps(questions, ensure_ascii=False))
        return {"answers": {name: {"noul": 0.0} for name in questions}}
    compact(_secret_messages(), Config(keep_recent=0), ask)
    payload = "".join(captured)
    assert captured and "c0" in payload
    for secret in SECRETS.values():
        assert secret not in payload, secret
    assert "[redacted" in payload


def test_build_state_redacts_text_inputs_keys_and_short_results_but_not_the_originals():
    msgs = _secret_messages()
    before = json.dumps(msgs)
    state = json.dumps(build_state(msgs, Config()))
    for secret in SECRETS.values():
        assert secret not in state, secret
    assert json.dumps(msgs) == before           # the transcript itself is never touched


def test_redaction_happens_before_clipping_so_a_cut_cannot_leave_a_fragment():
    secret = "sk-" + "abcd1234" * 6
    msgs = [{"role": "user", "content": "x" * 1990 + secret + " tail"},
            {"role": "assistant", "content": [use("c0", "Bash", command="ls")]},
            {"role": "user", "content": [res("c0", "ok")]}]
    state = json.dumps(build_state(msgs, Config(max_state_chars=1500)))
    assert "sk-" not in state and "abcd1234" not in state


# --- kept heads, lines and the log -------------------------------------------------------------------

def test_lines_kept_output_keeps_the_line_with_the_value_redacted():
    text = "boot log\n" * 80 + "ALARM_WEBHOOK_URL=https://discord.com/api/webhooks/1/abc\n" + "more\n" * 80
    _, content, _, _ = _run(_calls_history(("Bash", {"command": "env"}, text)))
    out = content["p0"]
    assert "ALARM_WEBHOOK_URL=[redacted]" in out
    assert "webhooks/1/abc" not in out and "discord.com" not in out


def test_lines_kept_windows_redact_secrets_that_sit_beside_a_match():
    text = "y" * 450 + "\n" + "x" * 300 + " ghp_" + "A1b2C3d4E5" * 4 + " 61 passed " + "z" * 300
    _, content, _, _ = _run(_calls_history(("Bash", {"command": "run"}, text)))
    assert "61 passed" in content["p0"] and "ghp_" not in content["p0"]


def test_a_truncated_head_is_redacted_even_when_the_secret_straddles_the_cut():
    secret = "sk-" + "Zq7Lm2Xp" * 5
    text = "a" * 389 + " " + secret + " " + "b" * 2000
    msgs = _calls_history(("Bash", {"command": "cat log"}, text))
    result = compact(msgs, Config(keep_recent=2), fake_ask({"p0": (0.9, 0.1)}))
    out = next(b["content"] for m in result.messages if isinstance(m["content"], list)
               for b in m["content"] if b.get("tool_use_id") == "p0")
    assert "sk-" not in out and "Zq7Lm2Xp" not in out and "[redacted]" in out


def test_kept_written_content_head_is_redacted():
    big = "token=abcd1234efgh5678\n" + "line of code\n" * 200
    msgs = _calls_history(("Write", {"file_path": "app/.env", "content": big}, "File created successfully"))
    result = compact(msgs, Config(keep_recent=2, cwd="C:/projects/proj"), fake_ask({"p0": (0.9, 0.9)}))
    block = next(b for m in result.messages if isinstance(m["content"], list) for b in m["content"] if b.get("id") == "p0")
    assert "abcd1234efgh5678" not in block["input"]["content"] and "token=[redacted]" in block["input"]["content"]


def test_engine_verbatim_kept_content_is_untouched():
    msgs = _calls_history(("Bash", {"command": "echo"}, "token=abcd1234efgh5678 kept whole"))
    result = compact(msgs, Config(keep_recent=2), fake_ask({"p0": (0.9, 0.9)}))
    assert "token=abcd1234efgh5678 kept whole" in json.dumps(result.messages)


def test_the_decision_log_scrubs_secrets_from_reasons_and_failures(tmp_path):
    assert "abcd1234efgh5678" not in hook._scrub("HTTP 500: body token=abcd1234efgh5678 sk-abcdefghijklmnopqrstuvwx1234")
    log = tmp_path / "log.jsonl"

    def broken(state, questions):
        raise RuntimeError("upstream said api_key=abcd1234efgh5678")
    msgs = [{"role": "user", "text": "hi", "toolUses": []},
            {"role": "assistant", "text": "", "toolUses": [{"tool_use_id": "c0", "tool": "Bash", "input": {"command": "ls"}}]},
            {"role": "user", "text": "", "toolUses": [], "toolResults": [{"tool_use_id": "c0", "text": "x" * 900, "isError": False}]},
            {"role": "assistant", "text": "done", "toolUses": []}]
    out = hook.run(json.dumps({"trigger": "manual", "messages": msgs}), ask=broken, log_path=log,
                   off_path=tmp_path / "absent", config=Config(keep_recent=0))
    assert "abcd1234efgh5678" not in json.dumps(out) and "abcd1234efgh5678" not in log.read_text(encoding="utf-8")
