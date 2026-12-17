from fastapi import FastAPI
import logging
import time

from fastapi import Request
from api.routes_auth import router as auth_router
from api.routes_chat import router as chat_router
from api.routes_documents import router as documents_router

app = FastAPI(title="DocuMind API")

app.include_router(auth_router)
app.include_router(documents_router)
app.include_router(chat_router)


@app.get("/")
def root():
    return {"message": "DocuMind API is running. Open /docs"}


@app.get("/health")
def health():
    return {"status": "ok"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("documind")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    logger.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, response.status_code, ms)
    return response