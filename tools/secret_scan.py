"""Secret scanner: key patterns and the actual values configured in .env.

Standard library only, so the git pre-commit hook runs it without importing the app.
It reports *where* a secret is and *what kind* it is, never the value itself.

  python -m tools.secret_scan --staged     # pre-commit hook: staged changes + staged file names
  python -m tools.secret_scan              # repo files (tracked + untracked, not ignored)
                                           # + eval artifacts (runs, cassettes, reports, logs)
  python -m tools.secret_scan PATH ...     # specific files or folders

Exit codes: 0 clean, 1 something found (or .env is staged).

Secret values come from .env (every assignment, and also bare lines with no NAME=: a key
pasted on its own line is still a key) and from environment variables whose name looks
secret. Values shorter than 8 characters are ignored. A line that must contain a pattern
on purpose can carry the marker `secret-scan: allow`.
"""

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIN_SECRET_LENGTH = 8
ALLOW_MARKER = "secret-scan: allow"

KEY_PATTERNS = {
    "groq_key": re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),
    "tavily_key": re.compile(r"\btvly-[A-Za-z0-9-]{10,}"),
    "google_key": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),
    "key_in_url": re.compile(r"[?&](api[_-]?key|key|tavilyApiKey)=[A-Za-z0-9_-]{12,}", re.I),
    "db_password_url": re.compile(r"postgres(?:ql)?://[^:/@\s\"']+:[^@\s/\"']{4,}@"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
SECRET_ENV_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|DATABASE_URL)", re.I)

# Eval artifacts hold model output and tool results: scanned by default even though ignored.
ARTIFACT_DIRS = ("evals/runs", "evals/cassettes", "evals/reports", "evals/calibration")
SKIP_PARTS = {".git", ".venv", "node_modules", "dist", "__pycache__", ".ruff_cache"}
SKIP_NAMES = {".env"}  # the one place secrets belong
TEXT_LIMIT = 5_000_000


def _clean(value: str) -> str:
    value = value.strip()
    if " #" in value:
        value = value.split(" #", 1)[0].strip()
    return value.strip("'\"")


def env_file_values(path: Path) -> dict[str, str]:
    """Secret-looking values from a dotenv file, keyed by name (bare lines: 'line N')."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    text = path.read_text(encoding="utf-8", errors="ignore")
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            name, value = line.split("=", 1)
            name, value = name.strip().removeprefix("export ").strip(), _clean(value)
        else:
            name, value = f".env line {number} (no name)", _clean(line)
        if len(value) >= MIN_SECRET_LENGTH:
            values[name] = value
    return values


def secret_values(root: Path = ROOT) -> dict[str, str]:
    values = env_file_values(root / ".env")
    for name, value in os.environ.items():
        if SECRET_ENV_NAME.search(name) and len(value.strip()) >= MIN_SECRET_LENGTH:
            values.setdefault(name, value.strip())
    return values


def find_in_text(text: str, secrets: dict[str, str]) -> list[tuple[int, str]]:
    """[(line number, kind)]. The kind names the pattern or the variable, never the value."""
    hits = []
    for number, line in enumerate(text.splitlines(), 1):
        if ALLOW_MARKER in line:
            continue
        hits += [(number, f"key pattern: {k}") for k, rx in KEY_PATTERNS.items() if rx.search(line)]
        hits += [(number, f"configured secret: {n}") for n, v in secrets.items() if v in line]
    return hits


def _skip(path: Path) -> bool:
    return path.name in SKIP_NAMES or bool(SKIP_PARTS & set(path.parts))


def _read(path: Path) -> str | None:
    try:
        if path.stat().st_size > TEXT_LIMIT:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:4096]:
        return None  # binary
    return data.decode("utf-8", errors="ignore")


def iter_files(paths: Iterable[Path]) -> Iterable[Path]:
    for path in paths:
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                rel = child.relative_to(path)
                if child.is_file() and not _skip(rel):
                    yield child
        elif path.is_file() and not _skip(path):
            yield path


def scan_paths(paths: Iterable[Path], secrets: dict[str, str]) -> list[tuple[str, int, str]]:
    hits = []
    for path in iter_files(paths):
        text = _read(path)
        if text is None:
            continue
        try:
            shown = str(path.resolve().relative_to(ROOT))
        except ValueError:
            shown = str(path)
        hits += [(shown, line, kind) for line, kind in find_in_text(text, secrets)]
    return hits


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def repo_files() -> list[Path]:
    names = _git("ls-files", "--cached", "--others", "--exclude-standard").splitlines()
    files = [ROOT / n for n in names if n]
    files += [ROOT / d for d in ARTIFACT_DIRS if (ROOT / d).exists()]
    files += [p for p in ROOT.glob("*.log")]
    return files


def scan_staged(secrets: dict[str, str]) -> list[tuple[str, int, str]]:
    """Added lines in the staged diff, plus .env itself if it is staged."""
    hits = []
    staged = _git("diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines()
    hits += [(n, 0, "the .env file is staged") for n in staged if Path(n).name == ".env"]
    diff = _git("diff", "--cached", "--unified=0", "--no-color", "--diff-filter=ACMR")
    current, line_no = "", 0
    for raw in diff.splitlines():
        if raw.startswith("+++ "):
            current = raw[6:] if raw.startswith("+++ b/") else raw[4:]
        elif raw.startswith("@@"):
            match = re.search(r"\+(\d+)", raw)
            line_no = int(match.group(1)) - 1 if match else 0
        elif raw.startswith("+") and not raw.startswith("+++"):
            line_no += 1
            hits += [(current, line_no, kind) for _, kind in find_in_text(raw[1:], secrets)]
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.secret_scan")
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--staged", action="store_true", help="scan the staged git changes")
    args = parser.parse_args(argv)
    secrets = secret_values()
    hits = scan_staged(secrets) if args.staged else scan_paths(args.paths or repo_files(), secrets)
    for path, line, kind in hits:
        print(f"{path}:{line}: {kind}")
    if hits:
        print(f"\nsecret scan: {len(hits)} finding(s). Values are not shown.", file=sys.stderr)
        if args.staged:
            print(
                "Unstage or fix them (git restore --staged FILE), and rotate any real key.",
                file=sys.stderr,
            )
        return 1
    print(f"secret scan: clean ({len(secrets)} configured secret value(s) checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
