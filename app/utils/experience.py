import re
from datetime import datetime
from typing import Optional


MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def _safe_float(value: str) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_required_experience_years(job_description: str) -> Optional[float]:
    if not isinstance(job_description, str):
        job_description = str(job_description)

    normalized = job_description.lower()
    patterns = [
        r"(?:at least|min(?:imum)?(?: of)?|minimum of|over|more than|around|approximately)?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience",
        r"(?:experience\s+)?of\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+experience",
    ]

    values = []
    for pattern in patterns:
        for match in re.findall(pattern, normalized, flags=re.IGNORECASE):
            value = _safe_float(match)
            if value is not None:
                values.append(value)

    if not values:
        return None

    return max(values)


def _parse_date_token(token: str, is_end: bool = False) -> Optional[datetime]:
    token = token.strip().lower().replace(".", "")
    if token in {"present", "current", "now"}:
        return datetime.now()

    month_year = re.match(r"^([a-z]+)\s+(\d{4})$", token)
    if month_year:
        month = MONTHS.get(month_year.group(1)[:3], MONTHS.get(month_year.group(1)))
        year = int(month_year.group(2))
        if month:
            return datetime(year, month, 1 if not is_end else 28)

    year_only = re.match(r"^(\d{4})$", token)
    if year_only:
        year = int(year_only.group(1))
        month = 12 if is_end else 1
        day = 31 if is_end else 1
        return datetime(year, month, day)

    return None


def _range_to_years(start_token: str, end_token: str) -> float:
    start_date = _parse_date_token(start_token, is_end=False)
    end_date = _parse_date_token(end_token, is_end=True)
    if start_date is None or end_date is None:
        return 0.0

    delta_months = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month)
    if delta_months < 0:
        return 0.0

    return delta_months / 12.0


def extract_resume_experience_years(resume_text: str) -> float:
    if not isinstance(resume_text, str):
        resume_text = str(resume_text)

    text = resume_text.lower()
    lines = [line.strip() for line in re.split(r"[\r\n]+", text) if line.strip()]
    seen_ranges = set()
    total_years = 0.0

    month_range_pattern = re.compile(
        r"\b([a-z]{3,9}\s+\d{4}|\d{4})\s*(?:-|–|to|through|until)\s*([a-z]{3,9}\s+\d{4}|\d{4}|present|current|now)\b",
        flags=re.IGNORECASE,
    )

    for line in lines:
        for match in month_range_pattern.finditer(line):
            raw_key = match.group(0).lower()
            if raw_key in seen_ranges:
                continue
            seen_ranges.add(raw_key)
            total_years += _range_to_years(match.group(1), match.group(2))

    if total_years > 0:
        return round(total_years, 1)

    year_range_pattern = re.compile(r"\b(\d{4})\s*(?:-|–|to|through|until)\s*(\d{4}|present|current|now)\b", flags=re.IGNORECASE)
    for line in lines:
        for match in year_range_pattern.finditer(line):
            raw_key = match.group(0).lower()
            if raw_key in seen_ranges:
                continue
            seen_ranges.add(raw_key)
            total_years += _range_to_years(match.group(1), match.group(2))

    return round(total_years, 1)
