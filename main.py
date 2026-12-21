from contextlib import asynccontextmanager
import logging
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from agent.service import get_graph
from api.routes_agent import router as agent_router
from api.routes_auth import router as auth_router
from api.routes_chat import router as chat_router
from api.routes_documents import router as documents_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("documind")


@asynccontextmanager
async def lifespan(app):
    # Create the checkpoint tables before any request holds a database transaction.
    # Doing it inside a request deadlocks on CREATE INDEX CONCURRENTLY.
    get_graph()
    yield


app = FastAPI(title="DocuMind API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://balanced-creativity-production-b0754601.up.railway.app",
        "https://documind-backend-production-30158045.up.railway.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(documents_router)
app.include_router(chat_router)
app.include_router(agent_router)


@app.get("/")
def root():
    return {"message": "DocuMind API is running. Open /docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    logger.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, response.status_code, ms)
    return response