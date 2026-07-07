from __future__ import annotations

import logging
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.startup import get_resume_ranking_service


router = APIRouter(prefix="/api", tags=["ranking"])
logger = logging.getLogger(__name__)


@router.post("/rank-resumes")
async def rank_resumes(job_description: str = Form(...), resumes: List[UploadFile] = File(...)):
    if not job_description or not job_description.strip():
        raise HTTPException(status_code=400, detail="job_description is required")

    if not resumes:
        raise HTTPException(status_code=400, detail="At least one resume file is required")

    logger.info("Received rank-resumes request with %d file(s)", len(resumes))
    ranking_service = get_resume_ranking_service()
    return ranking_service.rank(job_description, resumes)
