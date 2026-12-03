from fastapi import FastAPI
from backend.api.routes import strategy

app = FastAPI(
    title="F1 Strategy Lab API",
    description="Pit stop strategy & performance engineering intelligence service",
    version="1.0.0"
)

app.include_router(
    strategy.router,
    prefix="/strategy",
    tags=["Strategy"]
)

@app.get("/")
def root():
    return {
        "service": "F1 Strategy Lab Backend",
        "status": "running"
    }
