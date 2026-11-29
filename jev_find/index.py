"""Build a bounded, secret-aware index of repository declarations."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = frozenset({
    ".py", ".ts", ".tsx", ".js", ".jsx", ".sql", ".md", ".json",
    ".yml", ".yaml", ".toml", ".ps1", ".sh", ".html", ".css",
})
MAX_FILE_BYTES = 1_000_000
SMALL_CONFIG_BYTES = 64 * 1024
_SKIP_DIRS = frozenset({".git", ".venv", "node_modules", "dist", "build"})
_LOCK_NAME = re.compile(r"(?:^|[._-])lock(?:[._-]|$)", re.IGNORECASE)


@dataclass(frozen=True)
class Declaration:
    line: int
    kind: str
    name: str


@dataclass(frozen=True)
class FileEntry:
    path: str
    declarations: tuple[Declaration, ...]


def _excluded(relative: Path) -> bool:
    """Whether a path component is prohibited, independent of its extension."""
    parts = relative.parts
    if not parts:
        return True
    lowered = [part.casefold() for part in parts]
    if any(part in _SKIP_DIRS for part in lowered):
        return True
    if any("secret" in part or "credential" in part for part in lowered):
        return True
    filename = lowered[-1]
    if filename.startswith(".env") or Path(filename).suffix in {".pem", ".key"}:
        return True
    if _LOCK_NAME.search(filename) or filename in {"npm-shrinkwrap.json", "bun.lockb"}:
        return True
    return False


def _python_declarations(text: str) -> list[Declaration]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    found = [
        Declaration(node.lineno, "class", node.name)
        if isinstance(node, ast.ClassDef)
        else Declaration(node.lineno, "def", node.name)
        for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    return sorted(found, key=lambda item: (item.line, item.kind, item.name))


_JS_PATTERNS = (
    ("function", re.compile(
        r"^(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)"
    )),
    ("class", re.compile(
        r"^(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)"
    )),
    ("const", re.compile(
        r"^export\s+const\s+([A-Za-z_$][\w$]*)\b"
    )),
)


def _javascript_declarations(text: str) -> list[Declaration]:
    found: list[Declaration] = []
    for line_number, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith(("//", "/*", "*")):
            continue
        for kind, pattern in _JS_PATTERNS:
            match = pattern.match(stripped)
            if match:
                found.append(Declaration(line_number, kind, match.group(1)))
                break
    return found


_SQL_NAME = r'(?:"[^"]+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$-]*)'
_SQL_CREATE = re.compile(
    rf"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+)?"
    rf"(?:UNIQUE\s+)?(?:MATERIALIZED\s+)?"
    rf"(?P<kind>TABLE|FUNCTION|VIEW|INDEX)\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    rf"(?P<name>{_SQL_NAME}(?:\.{_SQL_NAME})?)",
    re.IGNORECASE,
)


def _sql_declarations(text: str) -> list[Declaration]:
    found: list[Declaration] = []
    for line_number, raw in enumerate(text.splitlines(), 1):
        match = _SQL_CREATE.match(raw)
        if match:
            found.append(Declaration(
                line_number, match.group("kind").casefold(), match.group("name")
            ))
    return found


_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")


def _markdown_declarations(text: str) -> list[Declaration]:
    found: list[Declaration] = []
    for line_number, raw in enumerate(text.splitlines(), 1):
        match = _HEADING.match(raw)
        if match:
            found.append(Declaration(line_number, "heading", match.group(2).strip()))
    return found


def _json_keys(text: str) -> list[Declaration]:
    """Read only top-level object keys and retain their source line numbers."""
    decoder = json.JSONDecoder()
    length = len(text)

    def whitespace(position: int) -> int:
        while position < length and text[position].isspace():
            position += 1
        return position

    position = whitespace(0)
    if position >= length or text[position] != "{":
        return []
    position += 1
    found: list[Declaration] = []
    try:
        while True:
            position = whitespace(position)
            if position >= length or text[position] == "}":
                return found
            key_start = position
            key, after_key = decoder.raw_decode(text, position)
            if not isinstance(key, str):
                return []
            position = whitespace(after_key)
            if position >= length or text[position] != ":":
                return []
            value_start = whitespace(position + 1)
            _value, position = decoder.raw_decode(text, value_start)
            found.append(Declaration(text.count("\n", 0, key_start) + 1, "key", key))
            position = whitespace(position)
            if position < length and text[position] == ",":
                position += 1
                continue
            if position < length and text[position] == "}":
                return found
            return []
    except (json.JSONDecodeError, ValueError):
        return []


_YAML_KEY = re.compile(r"^(?:\"([^\"]+)\"|'([^']+)'|([A-Za-z0-9_.-]+))\s*:")


def _yaml_keys(text: str) -> list[Declaration]:
    found: list[Declaration] = []
    for line_number, raw in enumerate(text.splitlines(), 1):
        match = _YAML_KEY.match(raw)
        if match:
            name = next(group for group in match.groups() if group is not None)
            found.append(Declaration(line_number, "key", name))
    return found


def extract_declarations(path: str | Path, text: str) -> list[Declaration]:
    """Extract declaration names for supported source and documentation files."""
    suffix = Path(path).suffix.casefold()
    if suffix == ".py":
        return _python_declarations(text)
    if suffix in {".ts", ".tsx", ".js", ".jsx"}:
        return _javascript_declarations(text)
    if suffix == ".sql":
        return _sql_declarations(text)
    if suffix == ".md":
        return _markdown_declarations(text)
    if suffix == ".json":
        return _json_keys(text)
    if suffix in {".yml", ".yaml"}:
        return _yaml_keys(text)
    return []


def _tracked_paths(root: Path) -> list[str] | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return [os.fsdecode(item) for item in result.stdout.split(b"\0") if item]


def _walk_paths(root: Path):
    def onerror(_error: OSError) -> None:
        return None

    for directory, dirnames, filenames in os.walk(root, topdown=True, followlinks=False, onerror=onerror):
        base = Path(directory)
        dirnames[:] = sorted(
            name for name in dirnames
            if not _excluded(base.joinpath(name).relative_to(root))
        )
        for filename in sorted(filenames):
            yield base.joinpath(filename)


def build_index(root: str | Path) -> list[FileEntry]:
    """Index eligible tracked files, or walk ``root`` when it is not a Git repo.

    Secret-like names and skipped directories are rejected before any file open.
    """
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise NotADirectoryError(str(root_path))
    tracked = _tracked_paths(root_path)
    if tracked is None:
        paths = _walk_paths(root_path)
    else:
        paths = (root_path / relative for relative in tracked)

    entries: list[FileEntry] = []
    for path in paths:
        try:
            relative = path.relative_to(root_path)
        except ValueError:
            continue
        if _excluded(relative) or path.suffix.casefold() not in SUPPORTED_EXTENSIONS:
            continue
        if path.is_symlink():
            continue
        try:
            resolved = path.resolve()
            if root_path not in resolved.parents:
                continue
            size = path.stat().st_size
            if size > MAX_FILE_BYTES:
                continue
            with open(path, "rb") as source:
                raw = source.read(MAX_FILE_BYTES + 1)
        except (OSError, ValueError):
            continue
        if len(raw) > MAX_FILE_BYTES or b"\0" in raw or b"\x7f" in raw:
            continue
        if any(byte < 32 and byte not in {9, 10, 12, 13} for byte in raw):
            continue
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            continue
        if path.suffix.casefold() in {".json", ".yml", ".yaml"} and len(raw) > SMALL_CONFIG_BYTES:
            declarations: list[Declaration] = []
        else:
            declarations = extract_declarations(relative, text)
        entries.append(FileEntry(relative.as_posix(), tuple(declarations)))
    return sorted(entries, key=lambda entry: entry.path.casefold())


__all__ = [
    "Declaration", "FileEntry", "MAX_FILE_BYTES", "SMALL_CONFIG_BYTES",
    "SUPPORTED_EXTENSIONS", "build_index", "extract_declarations",
]
