"""Branding: the home page and /health show the product name (no keys, no lifespan)."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import router
from app.config import APP_NAME, APP_TAGLINE, SERVICE_ID


def client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.storage = "memory"
    app.state.mcp_tools = {}
    return TestClient(app)


def test_home_page_shows_name_and_tagline():
    html = client().get("/").text
    assert f"<title>{APP_NAME} — {APP_TAGLINE}</title>" in html
    assert f"<h1>{APP_NAME}</h1>" in html
    assert APP_TAGLINE in html


def test_health_reports_the_service_name():
    body = client().get("/health").json()
    assert body["service"] == SERVICE_ID == "sahayatri"
    assert APP_NAME in body["message"]


def test_openapi_title_is_the_product_name():
    from app.main import app

    assert app.title == APP_NAME
