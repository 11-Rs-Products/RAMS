import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from server.config import settings
from server.db import create_tables, transaction
from server.reading.worker import worker
from server.routes import admin, auth, chat, sources

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # it logs full addresses, which can be private


@asynccontextmanager
async def _lifespan(_: FastAPI):
    create_tables()
    worker.start()
    yield


app = FastAPI(title="RAMS", version="2.0.0", lifespan=_lifespan,
              docs_url=None if settings.production else "/docs", redoc_url=None,
              openapi_url=None if settings.production else "/openapi.json")

# Sign-in uses bearer tokens rather than cookies, so other sites can't act as a visitor.
app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins or ["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"], max_age=3600)

for module in (auth, sources, chat, admin):
    app.include_router(module.router)


@app.exception_handler(RequestValidationError)
async def _invalid(_: Request, error: RequestValidationError) -> JSONResponse:
    first = error.errors()[0]
    field = str(first["loc"][-1]).replace("_", " ")
    return JSONResponse({"detail": f"Check the {field}: {first['msg'].lower()}"}, status_code=422)


@app.get("/")
def root():
    return {"name": "RAMS", "version": app.version}


@app.get("/health")
def health():
    with transaction() as db:
        db.execute(text("SELECT 1"))
    return {"ok": True}
