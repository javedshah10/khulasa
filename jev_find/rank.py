"""Question-word ranking and bounded index narrowing."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .index import Declaration, FileEntry

MAX_FILES = 30
MAX_INDEX_CHARS = 60_000
MAX_DECLARATIONS_PER_FILE = 12

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it of on or that "
    "the these this to was what when where which who why with within without would "
    "find locate show tell me about file files code function class does contain "
    "question asks answer".split()
)


@dataclass(frozen=True)
class Candidate:
    file: FileEntry
    keyword_score: float
    declarations: tuple[Declaration, ...]


def word_parts(value: str) -> set[str]:
    """Split paths and names on separators and camel-case boundaries."""
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", value)
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    return {_stem(part.casefold()) for part in re.findall(r"[A-Za-z0-9]+", value)}


def _stem(part: str) -> str:
    """Long words match on their first 5 letters, so "converting" finds conversion.py, "enquiries"
    finds enquiry and "route" finds router.py.
    Short words stay exact (lock != block)."""
    return part[:5] if len(part) > 5 else part


def question_words(question: str) -> set[str]:
    return {
        part for part in word_parts(question)
        if len(part) >= 2 and part not in _STOPWORDS
    }


def _path_parts(path: str) -> set[str]:
    return word_parts(path.replace("\\", "/"))


def _declaration_parts(declaration: Declaration) -> set[str]:
    return word_parts(declaration.name)


def _weights(entries: list[FileEntry]) -> dict[str, float]:
    frequencies: dict[str, int] = {}
    for entry in entries:
        terms = _path_parts(entry.path)
        for declaration in entry.declarations:
            terms.update(_declaration_parts(declaration))
        for term in terms:
            frequencies[term] = frequencies.get(term, 0) + 1
    count = max(1, len(entries))
    return {
        term: 1.0 + math.log((count + 1) / (frequency + 1))
        for term, frequency in frequencies.items()
    }


def keyword_scores(question: str, entries: list[FileEntry]) -> dict[str, float]:
    """Return normalized [0, 1] scores; declaration matches outweigh path matches."""
    words = question_words(question)
    weights = _weights(entries)
    raw_scores: dict[str, float] = {}
    for entry in entries:
        path_words = _path_parts(entry.path)
        declaration_words: set[str] = set()
        for declaration in entry.declarations:
            declaration_words.update(_declaration_parts(declaration))
        score = sum(weights.get(word, 1.0) for word in words & path_words)
        score += 2.0 * sum(weights.get(word, 1.0) for word in words & declaration_words)
        raw_scores[entry.path] = score
    maximum = max(raw_scores.values(), default=0.0)
    if maximum <= 0:
        return {path: 0.0 for path in raw_scores}
    return {path: score / maximum for path, score in raw_scores.items()}


def _matching_declarations(
    question: str, entry: FileEntry, weights: dict[str, float]
) -> tuple[Declaration, ...]:
    words = question_words(question)
    ranked: list[tuple[float, int, Declaration]] = []
    for declaration in entry.declarations:
        matches = words & _declaration_parts(declaration)
        if matches:
            ranked.append((sum(weights.get(word, 1.0) for word in matches), declaration.line, declaration))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2].name.casefold()))
    selected = [item[2] for item in ranked[:MAX_DECLARATIONS_PER_FILE]]
    return tuple(sorted(selected, key=lambda declaration: (declaration.line, declaration.kind, declaration.name)))


def _block(path: str, declarations: tuple[Declaration, ...]) -> str:
    lines = [f"{path}:"]
    lines.extend(f"  L{item.line} {item.kind} {item.name}" for item in declarations)
    return "\n".join(lines)


def narrow_index(
    question: str,
    entries: list[FileEntry],
    *,
    max_files: int = MAX_FILES,
    max_chars: int = MAX_INDEX_CHARS,
) -> tuple[list[Candidate], str]:
    """Keep the strongest files and only their query-matching declarations."""
    if max_files <= 0 or max_chars <= 0 or not entries:
        return [], ""
    scores = keyword_scores(question, entries)
    weights = _weights(entries)
    ordered = sorted(entries, key=lambda entry: (-scores[entry.path], entry.path.casefold()))
    kept: list[Candidate] = []
    blocks: list[str] = []
    used = 0

    for entry in ordered[:max_files]:
        declarations = _matching_declarations(question, entry, weights)
        available = max_chars - used - (1 if blocks else 0)
        if available < len(entry.path) + 1:
            break
        fitting: list[Declaration] = []
        block = _block(entry.path, ())
        if len(block) > available:
            continue
        for declaration in declarations:
            proposed = (*fitting, declaration)
            candidate_block = _block(entry.path, proposed)
            if len(candidate_block) > available:
                break
            fitting.append(declaration)
            block = candidate_block
        blocks.append(block)
        used += len(block) + (1 if len(blocks) > 1 else 0)
        kept.append(Candidate(entry, scores[entry.path], tuple(fitting)))
    return kept, "\n".join(blocks)


__all__ = [
    "Candidate", "MAX_DECLARATIONS_PER_FILE", "MAX_FILES", "MAX_INDEX_CHARS",
    "keyword_scores", "narrow_index", "question_words", "word_parts",
]
