from fastapi import APIRouter, UploadFile, File, Form
from typing import List
from sentence_transformers import SentenceTransformer
from app.services.parser import extract_text
from app.services.preprocess import clean_text
from app.services.scoring import calculate_score
from app.utils.cosine_similarity import cosine_similarity_batch
from app.utils.experience import extract_required_experience_years, extract_resume_experience_years
from app.utils.job_keywords import extract_job_keywords
from app.utils.resume_analysis import analyze_resume_text

router = APIRouter(prefix="/api")

# Load sentence transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")


@router.post("/rank-resumes")
async def rank_resumes(
    job_description: str = Form(...),
    resumes: List[UploadFile] = File(...)
):
    # Extract resume texts and validate that each upload actually looks like a resume.
    extracted_records = []
    for resume_file in resumes:
        raw_text = extract_text(resume_file)
        validation = analyze_resume_text(raw_text)
        screening_status = "valid_resume" if validation["is_resume"] else "not_resume"
        if not raw_text or not str(raw_text).strip():
            screening_status = "unreadable_or_unsupported"

        extracted_records.append({
            "filename": resume_file.filename,
            "raw_text": raw_text,
            "clean_text": clean_text(raw_text),
            "validation": validation,
            "screening_status": screening_status,
            "resume_experience_years": extract_resume_experience_years(raw_text),
        })

    # Build a generic requirement keyword list from the job description.
    required_skills = extract_job_keywords(job_description)
    required_experience_years = extract_required_experience_years(job_description)

    # Embed full JD text for semantic similarity; keywords are used separately in scoring.
    jd_text_for_embedding = clean_text(job_description)
    jd_embedding = model.encode([jd_text_for_embedding], convert_to_tensor=False, show_progress_bar=False)  # type: ignore
    valid_indices = [index for index, record in enumerate(extracted_records) if record["validation"]["is_resume"] and record["clean_text"].strip()]

    valid_resume_embeddings = []
    for index in valid_indices:
        valid_resume_embeddings.append(extracted_records[index]["clean_text"])

    encoded_resume_embeddings = None
    if valid_resume_embeddings:
        encoded_resume_embeddings = model.encode(valid_resume_embeddings, convert_to_tensor=False, show_progress_bar=False)  # type: ignore

    # Cosine similarity using the custom utility function.
    cos_scores = cosine_similarity_batch(jd_embedding, encoded_resume_embeddings) if encoded_resume_embeddings is not None else []

    results = []
    valid_score_index = 0
    for record in extracted_records:
        validation = record["validation"]

        if not validation["is_resume"] or not record["clean_text"].strip():
            reasons = list(validation["validation_reasons"])
            if record["screening_status"] == "unreadable_or_unsupported":
                reasons.append("File format is unsupported or the file is image-only")
            results.append({
                "resume": record["filename"],
                "is_resume": False,
                "screening_status": record["screening_status"],
                "validation_score": validation["validation_score"],
                "validation_reasons": reasons,
                "required_experience_years": required_experience_years,
                "resume_experience_years": record["resume_experience_years"],
                "experience_gap_years": None,
                "cosine_similarity": 0.0,
                "skill_match_score": 0.0,
                "experience_match_score": 0.0,
                "final_score": 0.0,
                "matched_skills": [],
                "missing_skills": required_skills,
                "recommendation": "Not a resume",
            })
            continue

        similarity = float(cos_scores[valid_score_index]) if len(cos_scores) > valid_score_index else 0.0
        valid_score_index += 1

        details = calculate_score(
            similarity,
            record["clean_text"],
            required_skills,
            required_experience_years=required_experience_years,
            resume_experience_years=record["resume_experience_years"],
        )

        meets_experience = (
            details["required_experience_years"] is None
            or details["resume_experience_years"] is None
            or details["experience_gap_years"] >= 0
        )

        if details["skill_match_score"] >= 0.7 and details["final_score"] >= 0.75 and meets_experience:
            recommendation = "Strong match"
        elif details["skill_match_score"] >= 0.4 and (
            details["required_experience_years"] is None
            or details["resume_experience_years"] is None
            or details["experience_gap_years"] >= -1
        ):
            recommendation = "Moderate match"
        else:
            recommendation = "Low match"

        results.append({
            "resume": record["filename"],
            "is_resume": True,
            "screening_status": record["screening_status"],
            "validation_score": validation["validation_score"],
            "validation_reasons": validation["validation_reasons"],
            **details,
            "recommendation": recommendation,
        })

    # Sort results by final score descending
    results.sort(key=lambda x: x["final_score"], reverse=True)
    return results