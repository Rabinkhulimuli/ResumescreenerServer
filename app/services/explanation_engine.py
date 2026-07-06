from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from app.services.skill_normalizer import SkillNormalizer


@dataclass(slots=True)
class ExplanationPayload:
    explanation: str
    summary_points: list[str]


class ExplanationEngine:
    def __init__(self) -> None:
        self.normalizer = SkillNormalizer()

    def build_explanation(
        self,
        *,
        domain: str,
        matched_skills: Iterable[str],
        related_skills: Iterable[str],
        missing_skills: Iterable[str],
        normalized_skills: Iterable[str],
        semantic_similarity: float,
        experience_score: float,
        experience_gap_years: float | None,
        missing_certifications: Iterable[str] | None = None,
    ) -> ExplanationPayload:
        matched = self.normalizer.normalize_skills(matched_skills)
        related = self.normalizer.normalize_skills(related_skills)
        missing = self.normalizer.normalize_skills(missing_skills)
        normalized = self.normalizer.normalize_skills(normalized_skills)
        certifications = self.normalizer.normalize_skills(missing_certifications or [])

        summary_points: list[str] = []
        summary_points.append(f"Domain detected: {domain}.")
        summary_points.append(f"Matched {len(matched)} of {len(normalized)} normalized required skills.")
        if related:
            summary_points.append(f"Related skills detected: {', '.join(related[:5])}.")
        if missing:
            summary_points.append(f"Missing skills: {', '.join(missing[:5])}.")
        if certifications:
            summary_points.append(f"Missing certifications: {', '.join(certifications[:5])}.")
        summary_points.append(f"Semantic similarity is {semantic_similarity:.2f} and experience fit is {experience_score:.2f}.")

        experience_text = ""
        if experience_gap_years is None:
            experience_text = "Experience requirements were not explicitly stated."
        elif experience_gap_years >= 0:
            experience_text = f"Resume exceeds the requirement by {experience_gap_years:.1f} years."
        else:
            experience_text = f"Resume is short by {abs(experience_gap_years):.1f} years."

        matched_text = " ".join([f"{skill} was matched." for skill in matched[:3]])
        related_text = " ".join([f"{skill} was detected as a related signal." for skill in related[:3]])

        explanation = (
            f"Candidate matches {len(matched)} of {len(normalized)} required skills for the {domain} domain. "
            f"{matched_text} "
            f"{related_text} "
            f"{experience_text}"
        ).strip()

        return ExplanationPayload(explanation=explanation, summary_points=summary_points)
