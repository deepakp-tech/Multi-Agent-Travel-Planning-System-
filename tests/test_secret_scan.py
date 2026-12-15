"""Secret scanner (tools/secret_scan.py) and the pre-commit hook. Fake keys are built by
concatenation so this file itself scans clean."""

import os
import stat
import subprocess
from pathlib import Path

import pytest

from tools import secret_scan
from tools.secret_scan import env_file_values, find_in_text, scan_paths

ROOT = Path(__file__).resolve().parent.parent
FAKE_GROQ = "gsk_" + "Ab3D" * 12
FAKE_VALUE = "weather-" + "1234567890abcdef"


def test_env_values_include_bare_lines_and_skip_short_or_empty(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        f"{FAKE_GROQ}\n"  # a key pasted with no NAME= (what leaked on 2026-12-15)
        f"WEATHER_API_KEY={FAKE_VALUE}  # comment\n"
        'TAVILY_API_KEY=""\n'
        "SHORT=abc\n"
        "# GROQ_API_KEY=commented-out-value\n"
    )
    values = env_file_values(env)
    assert values == {".env line 1 (no name)": FAKE_GROQ, "WEATHER_API_KEY": FAKE_VALUE}


def test_findings_name_the_kind_never_the_value():
    text = f"ok\nkey {FAKE_GROQ}\nurl https://x/?key={'k' * 16}\nmy {FAKE_VALUE}\n"
    hits = find_in_text(text, {"WEATHER_API_KEY": FAKE_VALUE})
    assert hits == [
        (2, "key pattern: groq_key"),
        (3, "key pattern: key_in_url"),
        (4, "configured secret: WEATHER_API_KEY"),
    ]
    assert not any(FAKE_GROQ in kind or FAKE_VALUE in kind for _, kind in hits)


def test_db_urls_with_passwords_and_private_keys_are_flagged():
    url = "postgresql://app:" + "s3cretpw" + "@db.example:5432/x"
    pem = "-----BEGIN " + "RSA PRIVATE KEY-----"
    kinds = [k for _, k in find_in_text(f"{url}\n{pem}", {})]
    assert kinds == ["key pattern: db_password_url", "key pattern: private_key"]
    assert find_in_text("postgresql://localhost/db", {}) == []


def test_allow_marker_skips_a_line():
    assert find_in_text(f"{FAKE_GROQ}  # secret-scan: allow", {}) == []


def test_scan_paths_walks_folders_and_skips_env_and_binaries(tmp_path):
    (tmp_path / "runs" / "r1").mkdir(parents=True)
    (tmp_path / "runs" / "r1" / "case.json").write_text(f'{{"text": "{FAKE_GROQ}"}}')
    (tmp_path / ".env").write_text(FAKE_GROQ)
    (tmp_path / "blob.bin").write_bytes(b"\0\0" + FAKE_GROQ.encode())
    hits = scan_paths([tmp_path], {})
    assert [(Path(p).name, line, kind) for p, line, kind in hits] == [
        ("case.json", 1, "key pattern: groq_key")
    ]


def test_repository_files_contain_no_key_patterns():
    """Tracked and untracked (not ignored) files + eval artifacts. Configured values are
    checked too when a .env exists (locally); in CI only the patterns apply."""
    hits = scan_paths(secret_scan.repo_files(), secret_scan.secret_values())
    assert hits == [], [f"{p}:{line}: {kind}" for p, line, kind in hits]


def _git(repo: Path, *args: str) -> str:
    env = os.environ | {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True, env=env
    ).stdout


@pytest.fixture
def repo(tmp_path, monkeypatch):
    _git(tmp_path, "init", "-q")
    monkeypatch.setattr(secret_scan, "ROOT", tmp_path)
    return tmp_path


def test_staged_scan_flags_added_lines_and_a_staged_env(repo):
    (repo / "ok.py").write_text("x = 1\n")
    (repo / "app.py").write_text(f"a = 1\nKEY = '{FAKE_GROQ}'\n")
    (repo / ".env").write_text(f"WEATHER_API_KEY={FAKE_VALUE}\n")
    _git(repo, "add", "-f", "ok.py", "app.py", ".env")
    hits = secret_scan.scan_staged({})
    assert (".env", 0, "the .env file is staged") in hits
    assert ("app.py", 2, "key pattern: groq_key") in hits
    assert not any(p == "ok.py" for p, _, _ in hits)


def test_staged_scan_is_clean_for_normal_changes(repo):
    (repo / "ok.py").write_text("print('hello')\n")
    _git(repo, "add", "ok.py")
    assert secret_scan.scan_staged({FAKE_VALUE[:4] + "x": FAKE_VALUE}) == []


def test_pre_commit_hook_runs_the_staged_scan():
    hook = ROOT / ".githooks" / "pre-commit"
    assert hook.stat().st_mode & stat.S_IXUSR
    text = hook.read_text()
    assert "tools.secret_scan --staged" in text
    assert "core.hooksPath .githooks" in (ROOT / "Makefile").read_text()
