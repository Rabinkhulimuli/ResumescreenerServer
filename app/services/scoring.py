import re

def skill_in_text(skill, text):
    """
    Check if a skill exists in the resume text.
    Matches whole words, case-insensitive.
    """
    pattern = r'\b' + re.escape(skill.lower()) + r'\b'
    return re.search(pattern, text.lower()) is not None


def calculate_score(cosine_similarity, resume_text, required_skills):
    """
    Calculate resume score based on cosine similarity and required skills.

    Args:
        cosine_similarity: Float between 0-1
        resume_text: String content of resume
        required_skills: List of skill strings extracted from JD (NER)
    """
    if not isinstance(resume_text, str):
        resume_text = str(resume_text)

    resume_text_lower = resume_text.lower()

    matched = []
    missing = []

    # Compare each required skill individually
    for skill in required_skills:
        if isinstance(skill, str) and skill_in_text(skill, resume_text_lower):
            matched.append(skill)
        else:
            missing.append(skill)

    total_skills = len(required_skills) if required_skills else 1
    skill_match_score = len(matched) / total_skills

    # Weighted final score (adjust weights as needed)
    final_score = (0.6 * cosine_similarity) + (0.4 * skill_match_score)

    # Penalize if more than half skills are missing
    if len(missing) > total_skills / 2:
        final_score *= 0.5

    return {
        "cosine_similarity": round(cosine_similarity, 3),
        "skill_match_score": round(skill_match_score, 3),
        "final_score": round(final_score, 3),
        "matched_skills": matched,
        "missing_skills": missing 
    }