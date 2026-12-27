"""One ASGI process serves the interface at / and the API at /api: uvicorn contracts_ai.app:app"""

from pathlib import Path

from starlette.responses import PlainTextResponse
from starlette.routing import Mount, Route
from streamlit.starlette import App

from .api import create_api


async def healthz(_: object) -> PlainTextResponse:
    return PlainTextResponse("ok")


app = App(
    Path(__file__).with_name("ui.py"),
    routes=[Route("/healthz", healthz), Mount("/api", create_api())],
)
