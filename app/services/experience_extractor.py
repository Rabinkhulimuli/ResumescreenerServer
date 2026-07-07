from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable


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

CERTIFICATION_HINTS = [
    r"\bcertified\b",
    r"\bcertification\b",
    r"\blicense\b",
    r"\blicensed\b",
    r"\bcredential\b",
    r"\bcredentialing\b",
    r"\bbls\b",
    r"\bacls\b",
    r"\bpmp\b",
    r"\bcpa\b",
    r"\bcfa\b",
    r"\bcissp\b",
    r"\bcisa\b",
    r"\bshrm[- ]?(cp|scp)\b",
]


@dataclass(slots=True)
class ExperienceAnalysis:
    required_years: float | None
    resume_years: float | None
    gap_years: float | None
    score: float


class ExperienceExtractor:
    @staticmethod
    def extract_required_experience_years(job_description: str) -> float | None:
        if not isinstance(job_description, str):
            job_description = str(job_description)

        normalized = job_description.lower()
        patterns = [
            r"(?:at least|min(?:imum)?(?: of)?|minimum of|over|more than|around|approximately)?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience",
            r"(?:experience\s+)?of\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
            r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+experience",
        ]

        values: list[float] = []
        for pattern in patterns:
            for match in re.findall(pattern, normalized, flags=re.IGNORECASE):
                try:
                    values.append(float(match))
                except (TypeError, ValueError):
                    continue

        if not values:
            return None

        return max(values)

    @staticmethod
    def extract_resume_experience_years(resume_text: str) -> float:
        if not isinstance(resume_text, str):
            resume_text = str(resume_text)

        text = resume_text.lower()
        lines = [line.strip() for line in re.split(r"[\r\n]+", text) if line.strip()]
        seen_ranges: set[str] = set()
        total_years = 0.0

        month_range_pattern = re.compile(
            r"\b([a-z]{3,9}\s+\d{4}|\d{4})\s*(?:-|–|to|through|until)\s*([a-z]{3,9}\s+\d{4}|\d{4}|present|current|now)\b",
            flags=re.IGNORECASE,
        )

        year_range_pattern = re.compile(r"\b(\d{4})\s*(?:-|–|to|through|until)\s*(\d{4}|present|current|now)\b", flags=re.IGNORECASE)

        for line in lines:
            for match in month_range_pattern.finditer(line):
                raw_key = match.group(0).lower()
                if raw_key in seen_ranges:
                    continue
                seen_ranges.add(raw_key)
                total_years += ExperienceExtractor._range_to_years(match.group(1), match.group(2))

            for match in year_range_pattern.finditer(line):
                raw_key = match.group(0).lower()
                if raw_key in seen_ranges:
                    continue
                seen_ranges.add(raw_key)
                total_years += ExperienceExtractor._range_to_years(match.group(1), match.group(2))

        return round(total_years, 1)

    @staticmethod
    def extract_certification_mentions(text: str) -> list[str]:
        if not isinstance(text, str):
            text = str(text)

        lines = [line.strip() for line in re.split(r"[\r\n]+", text) if line.strip()]
        mentions: list[str] = []
        seen: set[str] = set()

        for line in lines:
            normalized_line = line.lower()
            if not any(re.search(pattern, normalized_line, flags=re.IGNORECASE) for pattern in CERTIFICATION_HINTS):
                continue

            cleaned = re.sub(r"\s+", " ", line).strip(" -:\t")
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                mentions.append(cleaned)

        return mentions

    @staticmethod
    def analyze_experience(job_description: str, resume_text: str) -> ExperienceAnalysis:
        required_years = ExperienceExtractor.extract_required_experience_years(job_description)
        resume_years = ExperienceExtractor.extract_resume_experience_years(resume_text)

        if required_years is None:
            return ExperienceAnalysis(required_years=None, resume_years=resume_years, gap_years=None, score=1.0)

        if resume_years is None:
            return ExperienceAnalysis(required_years=required_years, resume_years=None, gap_years=-required_years, score=0.0)

        gap_years = round(resume_years - required_years, 1)
        score = 1.0 if gap_years >= 0 else max(resume_years / required_years, 0.0)
        return ExperienceAnalysis(required_years=round(required_years, 1), resume_years=round(resume_years, 1), gap_years=gap_years, score=round(score, 3))

    @staticmethod
    def _parse_date_token(token: str, is_end: bool = False) -> datetime | None:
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

    @staticmethod
    def _range_to_years(start_token: str, end_token: str) -> float:
        start_date = ExperienceExtractor._parse_date_token(start_token, is_end=False)
        end_date = ExperienceExtractor._parse_date_token(end_token, is_end=True)
        if start_date is None or end_date is None:
            return 0.0

        delta_months = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month)
        if delta_months < 0:
            return 0.0

        return delta_months / 12.0
