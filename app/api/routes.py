from fastapi import APIRouter, UploadFile, File, Form
from typing import List
from sentence_transformers import SentenceTransformer, util
from app.services.parser import extract_text
from app.services.preprocess import clean_text
from app.services.scoring import calculate_score
from app.services.requiredskills import extract_required_sentences
from app.services.extractskills import extract_skills_ner
from transformers import pipeline

router = APIRouter(prefix="/api")

# Load sentence transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

@router.post("/rank-resumes")
async def rank_resumes(
    job_description: str = Form(...),
    resumes: List[UploadFile] = File(...)
):
    # Extract and clean resume texts
    resume_texts = [clean_text(extract_text(r)) for r in resumes]

    # Step 1: Extract skills using NER
    required_skills = extract_skills_ner(job_description)

    # Step 2: Fallback to extract_required_sentences if NER fails
    if not required_skills:
        sentences = extract_required_sentences(job_description)
        if sentences:
            required_skills = [word.lower() for sent in sentences for word in sent.split()]

    # Step 3: Encode job description and resumes
    jd_text_for_embedding = " ".join(required_skills) if required_skills else job_description
    jd_embedding = model.encode([jd_text_for_embedding], convert_to_tensor=True, show_progress_bar=False)  # type: ignore
    resume_embeddings = model.encode(resume_texts, convert_to_tensor=True, show_progress_bar=False)  # type: ignore

    # Cosine similarity
    cos_scores = util.cos_sim(jd_embedding[0], resume_embeddings)  # jd_embedding[0] for single JD

    results = []
    for i, score in enumerate(cos_scores):
        similarity = float(score)
        details = calculate_score(
            similarity,
            resume_texts[i],
            required_skills  # Pass the final skill list
        )

        # Recommendation logic
        if details["skill_match_score"] >= 0.7 and details["final_score"] >= 0.75:
            recommendation = "Strong match"
        elif details["skill_match_score"] >= 0.4:
            recommendation = "Moderate match"
        else:
            recommendation = "Low match"

        results.append({
            "resume": resumes[i].filename,
            **details,
            "recommendation": recommendation
        })

    # Sort results by final score descending
    results.sort(key=lambda x: x["final_score"], reverse=True)
    return results