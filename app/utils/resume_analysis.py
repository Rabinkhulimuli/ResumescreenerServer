import re
from typing import Dict, List


CONTACT_PATTERNS = [
    r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b",
    r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)?\d{3}[\s.-]?\d{4}\b",
    r"\b(?:linkedin|github|portfolio|website|www\.)\b",
]

RESUME_SECTION_PATTERNS = [
    r"\bexperience\b",
    r"\bwork experience\b",
    r"\bemployment\b",
    r"\beducation\b",
    r"\bskills\b",
    r"\bprojects\b",
    r"\bcertifications?\b",
    r"\bsummary\b",
    r"\bobjective\b",
    r"\bachievements?\b",
    r"\btraining\b",
    r"\bvolunteer\b",
]

RESUME_FORMAT_PATTERNS = [
    r"^\s*[•\-*]\s+",
    r"^\s*\d+[\).]\s+",
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4}\b",
    r"\b\d{4}\s*[-–]\s*(?:present|\d{4})\b",
]

NON_RESUME_PHRASES = [
    r"dear hiring manager",
    r"to whom it may concern",
    r"thank you for your consideration",
    r"sincerely",
    r"looking forward to hearing from you",
]


def analyze_resume_text(text: str) -> Dict[str, object]:
    normalized = text.lower().strip() if isinstance(text, str) else str(text).lower().strip()
    if not normalized:
        return {
            "is_resume": False,
            "validation_score": 0.0,
            "validation_reasons": ["No readable text could be extracted from the file"],
            "word_count": 0,
        }

    word_count = len(re.findall(r"\b\w+\b", normalized))

    score = 0.0
    reasons: List[str] = []

    if word_count < 80:
        reasons.append("Document is too short to look like a resume")
    elif word_count < 180:
        score += 0.5
    elif word_count <= 2500:
        score += 1.0
    else:
        score += 0.5
        reasons.append("Document is unusually long for a resume")

    contact_hits = sum(1 for pattern in CONTACT_PATTERNS if re.search(pattern, normalized, flags=re.IGNORECASE))
    if contact_hits > 0:
        score += 1.0
    else:
        reasons.append("No clear contact details were found")

    section_hits = sum(1 for pattern in RESUME_SECTION_PATTERNS if re.search(pattern, normalized, flags=re.IGNORECASE))
    if section_hits >= 2:
        score += 1.5
    elif section_hits == 1:
        score += 0.75
    else:
        reasons.append("Common resume sections were not detected")

    format_hits = sum(1 for pattern in RESUME_FORMAT_PATTERNS if re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE))
    if format_hits >= 2:
        score += 1.0
    elif format_hits == 1:
        score += 0.5
    else:
        reasons.append("Resume-style formatting was not detected")

    if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in NON_RESUME_PHRASES):
        score -= 0.75
        reasons.append("Document reads more like a letter than a resume")

    is_resume = score >= 2.5

    return {
        "is_resume": is_resume,
        "validation_score": round(max(score, 0.0), 2),
        "validation_reasons": reasons,
        "word_count": word_count,
    }
