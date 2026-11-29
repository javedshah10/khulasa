"""Run Jev's question-driven repository finder."""
from __future__ import annotations

import argparse
import re
import json
import math
import sys
from pathlib import Path
from typing import Sequence

from .index import Declaration, build_index
from .rank import Candidate, narrow_index

MAX_TEXT_CHARS = 1_500
MAX_QUESTIONS_PER_REQUEST = 12
RECOMMENDATION = "Open these first; fall back to Grep only if they do not answer it."


class _SafeParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValueError(message)


def _message(error: BaseException, limit: int = 180) -> str:
    text = " ".join(str(error).split())
    return f"{type(error).__name__}: {text}"[:limit]


def _jev_scores(question: str, candidates: list[Candidate], index_text: str) -> dict[str, float]:
    from jev_compaction import core, jev

    state = core.redact_secrets(index_text)
    if len(state) > 60_000:
        state = state[:60_000]
    scores: dict[str, float] = {}
    for start in range(0, len(candidates), MAX_QUESTIONS_PER_REQUEST):
        batch = candidates[start:start + MAX_QUESTIONS_PER_REQUEST]
        questions = {
            candidate.file.path: {
                "type": "noul",
                "instructions": (
                    f"Does the file {candidate.file.path} contain what this question asks for: "
                    f"{question}? Answer yes only if its listed declarations or path show it."
                ),
            }
            for candidate in batch
        }
        response = jev.ask(state, questions)
        answers = response["answers"]
        for candidate in batch:
            value = answers[candidate.file.path]["noul"]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"invalid Jev score for {candidate.file.path}")
            score = float(value)
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(f"invalid Jev score for {candidate.file.path}")
            scores[candidate.file.path] = score
    return scores


def _sort_candidates(
    candidates: list[Candidate], jev_scores: dict[str, float] | None
) -> list[tuple[Candidate, float]]:
    if jev_scores is None:
        return sorted(
            ((candidate, candidate.keyword_score) for candidate in candidates),
            key=lambda item: (-item[1], item[0].file.path.casefold()),
        )
    return sorted(
        ((candidate, jev_scores[candidate.file.path]) for candidate in candidates),
        key=lambda item: (-item[1], -item[0].keyword_score, item[0].file.path.casefold()),
    )


_TEST_PATH = re.compile(r"(^|/)(tests?|__tests__|spec)/|(^|/)test_[^/]*$|\.(test|spec)\.[a-z]+$", re.IGNORECASE)


def _source_first(ranked: list[tuple[Candidate, float]], question: str) -> list[tuple[Candidate, float]]:
    """A "where is X?" question wants the source: test files named after it can otherwise outrank it.
    Tests keep their order after the sources, unless the question asks for tests."""
    if re.search(r"\btests?\b", question, re.IGNORECASE):
        return ranked
    sources = [item for item in ranked if not _TEST_PATH.search(item[0].file.path.replace("\\", "/"))]
    tests = [item for item in ranked if _TEST_PATH.search(item[0].file.path.replace("\\", "/"))]
    return sources + tests


def _declaration_json(declaration: Declaration) -> dict[str, object]:
    return {"line": declaration.line, "kind": declaration.kind, "name": declaration.name}


CLEAR_WINNER_FLOOR = 0.15  # below this even a lone candidate is a guess


def _json_output(ranking: str, ranked: list[tuple[Candidate, float]], strong: bool = True) -> str:
    payload = {
        "ranking": ranking,
        "strong_match": strong,
        "files": [
            {
                "path": candidate.file.path,
                "score": score,
                "declarations": [_declaration_json(item) for item in candidate.declarations],
            }
            for candidate, score in ranked
        ],
    }
    return json.dumps(payload, ensure_ascii=False)


def _text_output(ranking_line: str, ranked: list[tuple[Candidate, float]]) -> str:
    footer = RECOMMENDATION
    lines = [ranking_line]
    for candidate, score in ranked:
        lines.append(f"{candidate.file.path}  (score {score:.2f})")
        lines.extend(
            f"  L{item.line} {item.kind} {item.name}"
            for item in candidate.declarations
        )

    output = "\n".join([*lines, footer])
    text_limit = MAX_TEXT_CHARS - 1  # leave room for the line terminator written by main()
    if len(output) <= text_limit:
        return output

    fixed = len(ranking_line) + 1 + len(footer)
    budget = max(0, text_limit - fixed - 1)
    body: list[str] = []
    for line in lines[1:]:
        needed = len(line) + (1 if body else 0)
        if needed <= budget:
            body.append(line)
            budget -= needed
            continue
        if not body and budget > 4:
            body.append(line[:budget - 3] + "...")
        break
    return "\n".join([ranking_line, *body, footer])


def _parser() -> argparse.ArgumentParser:
    parser = _SafeParser(prog="python -m jev_find", description="Find likely files for a question.")
    parser.add_argument("question", help="what you are looking for")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root (default: cwd)")
    parser.add_argument("--top", type=int, default=3, help="number of files to print (default: 3)")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.add_argument("--no-jev", action="store_true", help="use keyword ranking only")
    parser.add_argument("--min-score", type=float, default=0.40,
                        help="a Jev top score below this is reported as no strong match (default: 0.40)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        if not args.question.strip():
            raise ValueError("question must not be empty")
        if args.top < 1:
            raise ValueError("--top must be at least 1")
        entries = build_index(args.root)
        if not entries:
            if args.json:
                sys.stdout.write(_json_output("keywords", []) + "\n")
            else:
                sys.stdout.write("No indexable source files found.\n" + RECOMMENDATION + "\n")
            return 0
        # Test files took all 30 candidate slots, so the router never appeared. Sources are the pool
        # unless the question asks for tests.
        pool = entries
        if not re.search(r"\btests?\b", args.question, re.IGNORECASE):
            pool = [entry for entry in entries if not _TEST_PATH.search(entry.path.replace("\\", "/"))] or entries
        candidates, index_text = narrow_index(args.question.strip(), pool)
        jev_scores: dict[str, float] | None = None
        jev_error = ""
        if candidates and not args.no_jev:
            try:
                jev_scores = _jev_scores(args.question.strip(), candidates, index_text)
            except Exception as error:
                jev_error = _message(error)
        ranking = "jev" if jev_scores is not None else "keywords"
        ranked = _source_first(_sort_candidates(candidates, jev_scores), args.question)[:args.top]
        # A file outside --root can produce weak guesses that read like answers. A low top score still
        # wins clearly when the runner-up is at most half of it.
        all_scores = sorted((score for _, score in _sort_candidates(candidates, jev_scores)), reverse=True)
        top_score = all_scores[0] if all_scores else 0.0
        runner_up = all_scores[1] if len(all_scores) > 1 else 0.0
        clear_winner = top_score >= CLEAR_WINNER_FLOOR and runner_up <= top_score / 2
        strong = jev_scores is None or top_score >= args.min_score or clear_winner
        if args.json:
            sys.stdout.write(_json_output(ranking, ranked, strong) + "\n")
        else:
            ranking_line = "ranking: jev" if jev_scores is not None else "ranking: keywords only"
            if jev_error:
                ranking_line += f" (Jev unavailable: {jev_error})"
            if not strong:
                ranking_line += (f" | NO STRONG MATCH (top score {top_score:.2f} < {args.min_score:.2f}, "
                                 f"runner-up {runner_up:.2f}): "
                                 "the file may be outside --root; try another root or other words")
            sys.stdout.write(_text_output(ranking_line, ranked) + "\n")
        return 0
    except SystemExit as error:
        return int(error.code or 0)
    except Exception as error:
        sys.stdout.write(f"find unavailable ({_message(error)}); no ranking available.\n")
        return 0


if __name__ == "__main__":
    # Session output is consumed as UTF-8; Windows may otherwise use its console code page.
    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:
            pass
    raise SystemExit(main())


__all__ = ["main"]
