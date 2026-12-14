"""FastAPI application entry point. Run: uvicorn backend.main:app --reload"""
from __future__ import annotations

from fastapi import FastAPI

from backend.routes.api import router
from backend.services import Services


def create_app(services: Services | None = None) -> FastAPI:
    app = FastAPI(title="SAFEGUARD AI", version="1.0.0",
                  description="Demonstration mental-wellness crisis-response workflow. Not a medical or clinical system.")
    app.state.services = services or Services()
    app.include_router(router)
    return app


app = create_app()
