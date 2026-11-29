from __future__ import annotations

import builtins
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from jev_compaction import jev
from jev_find.__main__ import main
from jev_find.index import Declaration, FileEntry, build_index, extract_declarations
from jev_find.rank import keyword_scores, narrow_index


def _repo(path: Path, files: dict[str, str]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "add", "-f", "-A"], check=True)
    return path


def test_declaration_extractors_report_source_lines() -> None:
    assert extract_declarations("a.py", "# note\nclass Invoice:\n    pass\n\nasync def settle():\n    pass\n") == [
        Declaration(2, "class", "Invoice"), Declaration(5, "def", "settle")
    ]
    assert extract_declarations("a.ts", "// note\nexport function loadInvoice() {}\nexport const saveInvoice = () => {};\n") == [
        Declaration(2, "function", "loadInvoice"), Declaration(3, "const", "saveInvoice")
    ]
    assert extract_declarations("a.sql", "-- note\nCREATE TABLE IF NOT EXISTS invoices (id int);\nCREATE OR REPLACE VIEW open_invoices AS SELECT 1;\n") == [
        Declaration(2, "table", "invoices"), Declaration(3, "view", "open_invoices")
    ]
    assert extract_declarations("a.md", "# Guide\ntext\n## Invoice processing\n") == [
        Declaration(1, "heading", "Guide"), Declaration(3, "heading", "Invoice processing")
    ]


def test_secret_names_are_never_opened_or_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _repo(tmp_path / "repo", {
        "src/search.py": "def find_invoice():\n    return None\n",
        ".env": "password=should-not-be-read\n",
        "secrets.json": '{"token": "should-not-be-read"}\n',
        "keys/service.pem": "private-key-content\n",
        "config/credential_store.yaml": "api_key: should-not-be-read\n",
    })
    real_open = builtins.open
    opened: list[str] = []

    def guarded_open(file: Any, *args: Any, **kwargs: Any):
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    entries = build_index(root)
    paths = {entry.path for entry in entries}
    assert paths == {"src/search.py"}
    assert not any(Path(path).name.casefold() in {".env", "secrets.json", "service.pem", "credential_store.yaml"} for path in opened)


def test_rare_words_rank_declarations_and_match_whole_parts(tmp_path: Path) -> None:
    entries = [
        FileEntry("src/rare.py", (Declaration(1, "def", "lookup_quasar"),)),
        FileEntry("src/a.py", (Declaration(1, "def", "load_user"),)),
        FileEntry("src/b.py", (Declaration(1, "def", "save_user"),)),
        FileEntry("src/c.py", (Declaration(1, "def", "check_user"),)),
        FileEntry("src/block.py", (Declaration(1, "def", "block_updates"),)),
        FileEntry("src/lock.py", (Declaration(1, "def", "lock_updates"),)),
    ]
    narrowed, _text = narrow_index("which user helper uses quasar", entries)
    assert narrowed[0].file.path == "src/rare.py"
    scores = keyword_scores("lock", entries)
    assert scores["src/lock.py"] > scores["src/block.py"]
    assert scores["src/block.py"] == 0.0


def test_large_file_keeps_the_matching_late_declaration(tmp_path: Path) -> None:
    filler = "\n".join(f"def helper_{number}(): pass" for number in range(1, 100))
    target_line = 4_800
    lines = ["# generated"] + filler.splitlines()
    lines.extend(["# filler"] * (target_line - len(lines) - 1))
    lines.append("def locate_payment_reconciliation(): pass")
    root = _repo(tmp_path / "repo", {"src/large.py": "\n".join(lines) + "\n"})
    entry = build_index(root)[0]
    candidates, text = narrow_index("where is payment reconciliation located", [entry])
    assert any(item.line == target_line and item.name == "locate_payment_reconciliation" for item in candidates[0].declarations)
    assert f"L{target_line} def locate_payment_reconciliation" in text
    assert "helper_1" not in text


def test_jev_scores_rank_candidates_and_requests_are_batched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {
        f"src/item_{number:02}.py": f"def needle_item_{number:02}(): pass\n"
        for number in range(31)
    }
    root = _repo(tmp_path / "repo", files)
    batch_sizes: list[int] = []

    def fake_ask(state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        assert len(state) <= 60_000
        batch_sizes.append(len(questions))
        return {"answers": {
            path: {"noul": 0.95 if path.endswith("item_29.py") else 0.7}
            for path in questions
        }}

    monkeypatch.setattr(jev, "ask", fake_ask)
    out = _capture_main(monkeypatch, ["needle", "--root", str(root), "--top", "3"])
    assert "item_29.py" in out.splitlines()[1]
    assert batch_sizes == [12, 12, 6]


def test_ties_use_keyword_score_after_jev(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _repo(tmp_path / "repo", {
        "src/alpha.py": "def rare_orchard(): pass\n",
        "src/beta.py": "def orchard(): pass\n",
    })

    def fake_ask(_state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        return {"answers": {path: {"noul": 0.8} for path in questions}}

    monkeypatch.setattr(jev, "ask", fake_ask)
    out = _capture_main(monkeypatch, ["rare orchard", "--root", str(root), "--top", "2"])
    assert out.splitlines()[1].startswith("src/alpha.py")


def test_jev_failure_falls_back_and_no_jev_never_calls_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _repo(tmp_path / "repo", {"src/invoice.py": "def calculate_invoice_tax(): pass\n"})

    def failing_ask(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("offline")

    monkeypatch.setattr(jev, "ask", failing_ask)
    failed = _capture_main(monkeypatch, ["invoice tax", "--root", str(root)])
    assert "ranking: keywords only" in failed
    assert "src/invoice.py" in failed

    def forbidden_ask(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("ask should not be called")

    monkeypatch.setattr(jev, "ask", forbidden_ask)
    no_jev = _capture_main(monkeypatch, ["invoice tax", "--root", str(root), "--no-jev"])
    assert "ranking: keywords only" in no_jev


def test_redacted_index_is_the_state_sent_to_jev(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token_name = "github_pat_12345678901234567890"
    root = _repo(tmp_path / "repo", {"src/auth.py": f"def {token_name}(): pass\n"})
    states: list[str] = []

    def fake_ask(state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        states.append(state)
        return {"answers": {path: {"noul": 0.5} for path in questions}}

    monkeypatch.setattr(jev, "ask", fake_ask)
    _capture_main(monkeypatch, ["github", "--root", str(root)])
    assert token_name not in states[0]
    assert "[redacted]" in states[0]


def test_text_limit_and_json_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _repo(tmp_path / "repo", {
        f"src/folder_{number:02}/invoice_handler_{number:02}.py": (
            "\n".join(f"def process_invoice_{i}(): pass" for i in range(20)) + "\n"
        )
        for number in range(8)
    })
    text = _capture_main(monkeypatch, ["invoice process", "--root", str(root), "--top", "20", "--no-jev"])
    assert len(text) + 1 <= 1_500
    payload_text = _capture_main(monkeypatch, ["invoice process", "--root", str(root), "--json", "--no-jev"])
    payload = json.loads(payload_text)
    assert set(payload) == {"ranking", "files", "strong_match"}
    assert payload["ranking"] == "keywords"
    assert set(payload["files"][0]) == {"path", "score", "declarations"}
    assert set(payload["files"][0]["declarations"][0]) == {"line", "kind", "name"}


def _capture_main(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> str:
    output: list[str] = []

    class Capture:
        def write(self, value: str) -> int:
            output.append(value)
            return len(value)

    monkeypatch.setattr("sys.stdout", Capture())
    assert main(args) == 0
    return "".join(output).rstrip("\n")


def test_source_files_rank_before_tests_unless_the_question_asks_for_tests():
    from jev_find.__main__ import _source_first
    from jev_find.index import FileEntry
    from jev_find.rank import Candidate

    def cand(path):
        return Candidate(FileEntry(path, ()), 1.0, ())

    ranked = [(cand("backend/tests/test_job_conversion.py"), 0.9), (cand("frontend/src/x.test.js"), 0.8),
              (cand("backend/app/jobs/conversion.py"), 0.7)]

    assert [c.file.path for c, _ in _source_first(ranked, "where is the conversion check?")] == [
        "backend/app/jobs/conversion.py", "backend/tests/test_job_conversion.py", "frontend/src/x.test.js"]
    assert _source_first(ranked, "which test covers conversion?") == ranked


def test_weak_jev_scores_say_no_strong_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A file outside --root produced three weak guesses that looked like answers.
    root = _repo(tmp_path / "repo", {"docs/ship.py": "def ship_notes(): pass\n", "docs/client.py": "def client(): pass\n"})
    level = {"noul": 0.20}
    monkeypatch.setattr(jev, "ask", lambda state, questions: {"answers": {path: dict(level) for path in questions}})

    weak = _capture_main(monkeypatch, ["what ships to the client", "--root", str(root)])
    assert "NO STRONG MATCH (top score 0.20 < 0.40, runner-up 0.20)" in weak.splitlines()[0]
    assert json.loads(_capture_main(monkeypatch, ["ship client", "--root", str(root), "--json"]))["strong_match"] is False

    level["noul"] = 0.40
    strong = _capture_main(monkeypatch, ["what ships to the client", "--root", str(root)])
    assert "NO STRONG MATCH" not in strong
    # Keyword-only ranking is normalised (top is always 1.0), so it never claims weakness.
    assert "NO STRONG MATCH" not in _capture_main(monkeypatch, ["ship client", "--root", str(root), "--no-jev"])


def test_low_top_score_with_a_clear_gap_is_still_a_strong_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A low top score can still be a strong match when the runner-up is at most half as high.
    root = _repo(tmp_path / "repo", {"src/tabs.py": "def workspace_tabs(): pass\n", "src/other.py": "def workspace_other(): pass\n"})
    scores = {"tabs": 0.32, "other": 0.06}

    def fake_ask(state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        return {"answers": {path: {"noul": scores["tabs" if "tabs" in path else "other"]} for path in questions}}

    monkeypatch.setattr(jev, "ask", fake_ask)
    args = ["workspace tabs other", "--root", str(root)]
    assert "NO STRONG MATCH" not in _capture_main(monkeypatch, args)
    scores["other"] = 0.20                      # runner-up above half of the top: no clear winner
    assert "NO STRONG MATCH (top score 0.32 < 0.40, runner-up 0.20)" in _capture_main(monkeypatch, args)
    scores.update(tabs=0.10, other=0.01)        # a big gap under the floor is still a guess
    assert "NO STRONG MATCH" in _capture_main(monkeypatch, args)


def test_dalil_is_the_same_tool_as_jev_find(tmp_path: Path) -> None:
    import sys
    root = _repo(tmp_path / "repo", {"src/needle.py": "def needle_here(): pass\n"})
    repo_root = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, "-m", "dalil", "needle", "--root", str(root), "--no-jev"],
                         cwd=repo_root, capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
    assert run.returncode == 0 and "src/needle.py" in run.stdout


def test_test_files_do_not_crowd_the_source_out_of_the_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Test files can fill candidate slots and hide the source router.
    files = {f"tests/test_customer_list_{n:02}.py": "def test_customer_list_route_permission(): pass\n" for n in range(35)}
    files["app/masters/router.py"] = "def read_customers(): pass\n"
    root = _repo(tmp_path / "repo", files)
    seen: list[str] = []

    def fake_ask(state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        seen.extend(questions)
        return {"answers": {path: {"noul": 0.9} for path in questions}}

    monkeypatch.setattr(jev, "ask", fake_ask)
    out = _capture_main(monkeypatch, ["which route returns the customer list", "--root", str(root)])
    assert seen == ["app/masters/router.py"] and "app/masters/router.py" in out.splitlines()[1]

    seen.clear()                                 # asking for tests brings the tests back
    _capture_main(monkeypatch, ["which test covers the customer list route", "--root", str(root)])
    assert any(path.startswith("tests/") for path in seen)
