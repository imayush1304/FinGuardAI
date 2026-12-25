"""FinGuard AI — FastAPI Application Entrypoint."""

from __future__ import annotations

import logging
import time
import traceback
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

logger = logging.getLogger("finguard")

from backend.app.api.v1.endpoints import ai_routes, auth, dashboard_tx, ops
from backend.app.core.config import settings
from backend.app.core.security import rate_limit_dependency
from backend.app.db.database import seed_demo_data_if_empty
from backend.app.websockets.manager import ws_manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    seed_demo_data_if_empty()
    yield


app = FastAPI(
    title="FinGuard AI API",
    description="Intelligent Payment Fraud Detection & Agentic AI Investigation Platform (Decision-Support Only)",
    version="1.0.0",
    lifespan=lifespan,
    dependencies=[Depends(rate_limit_dependency)],
)

app.add_middleware(GZipMiddleware, minimum_size=500)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_origin_regex=settings.allowed_origin_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_and_timing_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    req_id = uuid.uuid4().hex[:12]
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    response.headers["X-Request-Id"] = req_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled error on %s %s: %s\n%s", request.method, request.url.path, exc, traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Temporary server error. Please retry in a moment.",
            "error_type": type(exc).__name__,
        },
    )


# Mount Versioned REST API
prefix = settings.api_v1_prefix
app.include_router(ops.router, prefix=prefix)
app.include_router(auth.router, prefix=prefix)
app.include_router(dashboard_tx.router, prefix=prefix)
app.include_router(ai_routes.router, prefix=prefix)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        await ws.send_json({"event": "connected", "data": {"message": "FinGuard AI live feed active"}})
        while True:
            _ = await ws.receive_text()
            await ws.send_json({"event": "pong", "data": {}})
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)


@app.get("/")
def root():
    return {"name": settings.app_name, "docs": "/docs", "health": f"{prefix}/health"}
