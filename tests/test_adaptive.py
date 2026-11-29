"""max_tokens_exceeded handling: smaller defaults, halving retry, retry count in stats."""
import json

import pytest

from jev_compaction.core import CompactionFailed, Config, build_state, compact, pair_calls, score_calls
from jev_compaction.jev import JevError

from test_core import fake_ask, history

TOO_BIG = JevError('HTTP 400 from https://x: {"detail":{"error_type":"max_tokens_exceeded"}}')


def req_chars(state, questions):
    return len(json.dumps(state)) + len(json.dumps(questions))


def limited_ask(limit, log=None, error=TOO_BIG):
    """Fake Jev: raises `error` for a request above `limit` chars, else answers (0.0, 0.0)."""
    inner = fake_ask({})

    def ask(state, questions):
        size = req_chars(state, questions)
        if log is not None:
            log.append((size, len(questions), state, questions))
        if size > limit:
            raise error
        return inner(state, questions)
    return ask


def big_state(n_chars):
    return [{"role": "user", "text": "y" * 500} for _ in range(n_chars // 520)]


def test_defaults_are_lower():
    config = Config()
    assert config.max_state_chars == 60_000 and config.max_calls_per_request == 12


def test_default_request_stays_under_32k_tokens_at_2_5_chars_per_token():
    msgs = [{"role": "user", "content": "z" * 3000} for _ in range(60)] + history(30, big=100)
    config = Config()
    state = build_state(msgs, config)               # far over 60k raw: must be clipped to fit
    seen = []
    score_calls(state, pair_calls(msgs), limited_ask(10**9, seen), config, stats={})
    assert len(json.dumps(state)) <= 60_000
    assert max(size for size, _, _, _ in seen) <= 32_000 * 2.5 * 0.95   # about 76k chars


def test_retry_halves_batch_and_state_until_it_fits():
    calls = pair_calls(history(12))
    state = big_state(55_000)
    log, stats = [], {}
    got = score_calls(state, calls, limited_ask(20_000, log), Config(), stats=stats)
    assert set(got) == {c.id for c in calls}
    assert stats["retries"] >= 1
    assert log[0][1] == 24 and log[0][0] > 20_000          # first try: full batch, full state
    assert max(size for size, _, _, _ in log[1:]) <= 20_000 or log[-1][0] <= 20_000
    assert len(log) - 1 <= 8                                # extra calls capped
    assert all(len(json.dumps(s)) < 55_000 for _, _, s, _ in log[1:])  # state shrank on retry


def test_success_first_time_reports_zero_retries():
    stats = {}
    score_calls(["S"], pair_calls(history(3)), fake_ask({}), Config(), stats=stats)
    assert stats["retries"] == 0


def test_single_call_that_still_fails_raises_compaction_failed():
    always = limited_ask(0)
    with pytest.raises(CompactionFailed, match="max_tokens_exceeded"):
        score_calls(["S"], pair_calls(history(4)), always, Config(), stats={})


def test_retry_budget_is_capped_at_eight_extra_calls():
    calls = pair_calls(history(12))
    log = []
    with pytest.raises(CompactionFailed):
        score_calls(big_state(55_000), calls, limited_ask(0, log), Config(), stats={})
    assert 1 < len(log) <= 1 + 8


def test_other_errors_are_not_retried():
    log = []
    with pytest.raises(CompactionFailed, match="HTTP 500"):
        score_calls(["S"], pair_calls(history(4)), limited_ask(0, log, error=JevError("HTTP 500 boom")),
                    Config(), stats={})
    assert len(log) == 1


def test_compact_reports_retries_in_stats():
    msgs = history(10, big=2000)
    config = Config(keep_recent=0)
    result = compact(msgs, config, limited_ask(4_000))
    assert result.stats["retries"] >= 1
    clean = compact(msgs, config, fake_ask({}))
    assert clean.stats["retries"] == 0


def many_calls_history(n, cmd=400):
    msgs = [{"role": "user", "content": "start the task"}]
    for i in range(n):
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"step {i} " + "t" * cmd},
                                                      {"type": "tool_use", "id": f"c{i}", "name": "Bash",
                                                       "input": {"command": "c" * cmd, "description": "d" * cmd}}]})
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"c{i}", "content": "ok"}]})
    msgs.append({"role": "assistant", "content": "done"})
    return msgs


def test_compact_windows_a_state_too_big_to_clip_into_the_limit():
    msgs = many_calls_history(400)                     # ~800 entries: clipping to 50 alone cannot fit 60k
    config = Config(keep_recent=0)
    with pytest.raises(CompactionFailed):
        build_state(msgs, config)                      # the old whole-conversation state is refused
    log = []
    result = compact(msgs, config, limited_ask(80_000, log))
    assert len(result.decisions) == 400 and result.stats["retries"] == 0
    assert all(len(json.dumps(state)) <= 60_000 for _, _, state, _ in log)
    for _, _, state, questions in log:                    # every asked call is in its own request's state
        ids = {name.rsplit(":", 1)[0] for name in questions}
        assert ids <= {e.get("call_id") for e in state if "call_id" in e}
        assert state[0] == {"role": "user", "text": "start the task"}
