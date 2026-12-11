"""Weather MCP server backed by WeatherAPI.com (https://www.weatherapi.com/docs/).

Runs as a stdio subprocess launched by the MCP client. The API key is read from
WEATHER_API_KEY. WeatherAPI only accepts the key as a query parameter, so error
messages are built from the status code and API error text, never from the
request URL (httpx's default exception text includes the URL, and with it the key).
"""

import logging
import os
from typing import Any

import httpx
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

# The MCP client passes WEATHER_API_KEY in the subprocess environment. When the
# server is run standalone, fall back to the nearest .env (searched upwards).
load_dotenv()

BASE_URL = "https://api.weatherapi.com/v1"
SOURCE = "weatherapi.com"
REQUEST_TIMEOUT_SECONDS = 20
MAX_FORECAST_DAYS = 14  # WeatherAPI maximum; the free plan may return fewer.

mcp = FastMCP("Weather MCP Server")

# httpx logs every request URL at INFO, which would print the API key.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def _get_api_key() -> str:
    key = os.getenv("WEATHER_API_KEY")
    if not key:
        raise RuntimeError("WEATHER_API_KEY is not set.")
    return key


async def _get(endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        try:
            response = await client.get(
                f"{BASE_URL}/{endpoint}",
                params={"key": _get_api_key(), **params},
            )
        except httpx.HTTPError as exc:
            raise RuntimeError(f"WeatherAPI request failed: {type(exc).__name__}") from None

    if response.status_code != 200:
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = "unexpected response"
        raise RuntimeError(f"WeatherAPI error {response.status_code}: {message}")

    return response.json()


def _location(data: dict[str, Any]) -> dict[str, Any]:
    loc = data["location"]
    return {
        "name": loc["name"],
        "region": loc["region"],
        "country": loc["country"],
        "local_time": loc["localtime"],
    }


@mcp.tool()
async def get_current_weather(city: str) -> dict[str, Any]:
    """Current weather for a city (e.g. "Panaji" or "Panaji, Goa, India").

    Returns temperature (C), feels-like, humidity, condition, wind (kph) and the
    resolved location, so the caller can check the right place was found.
    """
    city = city.strip()
    if not city:
        raise ValueError("city cannot be empty")

    data = await _get("current.json", {"q": city})
    current = data["current"]
    return {
        "location": _location(data),
        "temperature_c": current["temp_c"],
        "feels_like_c": current["feelslike_c"],
        "humidity": current["humidity"],
        "condition": current["condition"]["text"],
        "wind_kph": current["wind_kph"],
        "source": SOURCE,
    }


@mcp.tool()
async def get_forecast(city: str, days: int = 3) -> dict[str, Any]:
    """Daily forecast for a city, starting today, for 1-14 days.

    Only covers dates from today up to `days` ahead (the free plan may return
    fewer days than requested). Each day has min/max/avg temperature (C),
    condition, chance of rain (%) and total precipitation (mm).
    """
    city = city.strip()
    if not city:
        raise ValueError("city cannot be empty")
    days = max(1, min(int(days), MAX_FORECAST_DAYS))

    data = await _get("forecast.json", {"q": city, "days": days})
    forecast = [
        {
            "date": item["date"],
            "min_temp_c": item["day"]["mintemp_c"],
            "max_temp_c": item["day"]["maxtemp_c"],
            "avg_temp_c": item["day"]["avgtemp_c"],
            "condition": item["day"]["condition"]["text"],
            "chance_of_rain_pct": item["day"]["daily_chance_of_rain"],
            "total_precip_mm": item["day"]["totalprecip_mm"],
        }
        for item in data.get("forecast", {}).get("forecastday", [])
    ]
    return {
        "location": _location(data),
        "days_returned": len(forecast),
        "forecast": forecast,
        "source": SOURCE,
    }


if __name__ == "__main__":
    # The MCP client launches this as a stdio subprocess.
    mcp.run(transport="stdio")
