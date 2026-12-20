"""Branding and the web app: the page title, /health, and no leftovers from the demo."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import router
from app.config import APP_NAME, APP_TAGLINE, PROJECT_ROOT, SERVICE_ID


def client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.storage = "memory"
    app.state.mcp_tools = {}
    return TestClient(app)


def test_web_app_title_is_name_and_tagline():
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert f"<title>{APP_NAME} — {APP_TAGLINE}</title>" in html


def test_home_page_serves_the_app_or_says_how_to_build_it():
    from app.main import app

    html = TestClient(app).get("/").text  # no lifespan: only the static route runs
    assert APP_NAME in html


def test_health_reports_the_service_name():
    body = client().get("/health").json()
    assert body["service"] == SERVICE_ID == "sahayatri"
    assert APP_NAME in body["message"]


def test_openapi_title_is_the_product_name():
    from app.main import app

    assert app.title == APP_NAME


# Strings from the original demo that must not come back (Step 10, Part 0 bug 4).
LEFTOVERS = (
    "Bangladesh",
    "Japan Trip",
    "TripMate",
    "Dubai Trip",
    "Thailand Trip",
    "Global Flights",
)
SKIP_DIRS = {".git", ".venv", "node_modules", "dist", "__pycache__", ".pytest_cache", ".ruff_cache"}
TEXT_SUFFIXES = {".py", ".ts", ".tsx", ".css", ".html", ".md", ".json", ".toml", ".txt", ".js"}


def test_no_demo_leftovers_in_the_code_or_docs():
    hits = []
    for path in Path(PROJECT_ROOT).rglob("*"):
        rel = path.relative_to(PROJECT_ROOT)
        if SKIP_DIRS & set(rel.parts) or path.suffix not in TEXT_SUFFIXES or not path.is_file():
            continue
        if rel == Path("tests/test_branding.py") or rel.name == "package-lock.json":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits += [f"{rel}: {word}" for word in LEFTOVERS if word.lower() in text.lower()]
    assert hits == []
