import re
from typing import Optional

from app.utils.experience import extract_resume_experience_years


def _normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.replace("react.js", "react js").replace("reactjs", "react js")
    text = text.replace("next.js", "next js").replace("nextjs", "next js")
    text = text.replace("node.js", "node js").replace("nodejs", "node js")
    text = text.replace("vue.js", "vue js").replace("vuejs", "vue js")
    text = text.replace("c++", "c plus plus")
    text = text.replace("c#", "c sharp")
    text = text.replace(".net", "dot net")
    text = re.sub(r"[^a-z0-9+#./\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def skill_in_text(skill, text_normalized):
    """
    Check if a skill exists in the resume text.
    Matches whole words, case-insensitive.
    """
    if not skill or not text_normalized:
        return False
        
    normalized_skill = _normalize_text(skill)
    
    if not normalized_skill:
        return False

    # Direct phrase match first.
    # Using \b word boundaries
    pattern = r'\b' + re.escape(normalized_skill) + r'\b'
    if re.search(pattern, text_normalized) is not None:
        return True

    # Fallback: if it's a multi-word skill, check if all words appear very close to each other
    tokens = normalized_skill.split()
    if len(tokens) > 1:
        resume_tokens = set(text_normalized.split())
        # Make sure all parts of the skill are somewhere in the resume
        if all(token in resume_tokens for token in tokens):
            return True

    return False


def calculate_score(
    cosine_similarity,
    resume_text,
    required_skills,
    required_experience_years: Optional[float] = None,
    resume_experience_years: Optional[float] = None,
):
    """
    Calculate resume score based on cosine similarity and required skills.

    Args:
        cosine_similarity: Float between 0-1
        resume_text: String content of resume
        required_skills: List of skill strings extracted from JD (NER)
    """
    if not isinstance(resume_text, str):
        resume_text = str(resume_text)

    resume_text_normalized = _normalize_text(resume_text)
    if resume_experience_years is None:
        resume_experience_years = extract_resume_experience_years(resume_text)

    matched = []
    missing = []

    if not required_skills:
        return {
            "cosine_similarity": round(cosine_similarity, 3),
            "skill_match_score": round(cosine_similarity, 3),
            "final_score": round(cosine_similarity, 3),
            "matched_skills": matched,
            "missing_skills": missing,
        }

    # Compare each required skill individually
    for skill in required_skills:
        if isinstance(skill, str) and skill_in_text(skill, resume_text_normalized):
            matched.append(skill)
        else:
            missing.append(skill)

    total_skills = len(required_skills) if required_skills else 1
    skill_match_score = len(matched) / total_skills

    experience_match_score = 0.5
    experience_gap_years = None
    if required_experience_years is not None:
        if resume_experience_years is None:
            experience_match_score = 0.0
            experience_gap_years = round(0.0 - required_experience_years, 1)
        else:
            experience_gap_years = round(resume_experience_years - required_experience_years, 1)
            if required_experience_years <= 0:
                experience_match_score = 1.0
            else:
                experience_ratio = resume_experience_years / required_experience_years
                experience_match_score = max(0.0, min(1.0, experience_ratio))

    # Weighted final score: semantic fit + explicit skill overlap + experience fit.
    final_score = (0.55 * cosine_similarity) + (0.25 * skill_match_score) + (0.20 * experience_match_score)

    # Mild penalty when most required skills are missing.
    if len(missing) > total_skills / 2:
        final_score *= 0.85

    if required_experience_years is not None and resume_experience_years is not None and resume_experience_years < required_experience_years:
        final_score *= 0.9

    return {
        "cosine_similarity": round(cosine_similarity, 3),
        "skill_match_score": round(skill_match_score, 3),
        "experience_match_score": round(experience_match_score, 3),
        "required_experience_years": None if required_experience_years is None else round(required_experience_years, 1),
        "resume_experience_years": None if resume_experience_years is None else round(resume_experience_years, 1),
        "experience_gap_years": experience_gap_years,
        "final_score": round(final_score, 3),
        "matched_skills": matched,
        "missing_skills": missing 
    }