from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(title="AI Resume Ranking System")

app.include_router(router)

@app.get("/")
def root():
    return {"message": "Resume Ranking Backend Running"}
