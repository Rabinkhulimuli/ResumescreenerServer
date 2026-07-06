from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from app.services.experience_extractor import ExperienceExtractor
from app.services.skill_normalizer import SkillNormalizer


@dataclass(slots=True)
class PenaltyConfig:
    missing_mandatory_skill: float = 0.03
    missing_related_skill: float = 0.01
    missing_certification: float = 0.05
    missing_experience_per_year: float = 0.04
    floor: float = 0.0


@dataclass(slots=True)
class ScoreBreakdown:
    semantic_score: float
    skill_score: float
    related_skill_score: float
    experience_score: float
    base_score: float
    penalty_score: float
    final_score: float


class ScoreCalculator:
    def __init__(self, penalties: PenaltyConfig | None = None) -> None:
        self.penalties = penalties or PenaltyConfig()
        self.normalizer = SkillNormalizer()

    def score(
        self,
        semantic_score: float,
        skill_score: float,
        related_skill_score: float,
        experience_score: float,
        missing_mandatory_skills: Iterable[str] | None = None,
        missing_related_skills: Iterable[str] | None = None,
        missing_certifications: Iterable[str] | None = None,
        experience_gap_years: float | None = None,
    ) -> ScoreBreakdown:
        base_score = (
            (0.40 * semantic_score)
            + (0.30 * skill_score)
            + (0.20 * related_skill_score)
            + (0.10 * experience_score)
        )

        penalty = 0.0
        penalty += len(list(missing_mandatory_skills or [])) * self.penalties.missing_mandatory_skill
        penalty += len(list(missing_related_skills or [])) * self.penalties.missing_related_skill
        penalty += len(list(missing_certifications or [])) * self.penalties.missing_certification

        if experience_gap_years is not None and experience_gap_years < 0:
            penalty += abs(experience_gap_years) * self.penalties.missing_experience_per_year

        final_score = max(base_score - penalty, self.penalties.floor)

        return ScoreBreakdown(
            semantic_score=round(semantic_score, 3),
            skill_score=round(skill_score, 3),
            related_skill_score=round(related_skill_score, 3),
            experience_score=round(experience_score, 3),
            base_score=round(base_score, 3),
            penalty_score=round(penalty, 3),
            final_score=round(final_score, 3),
        )


def calculate_score(
    cosine_similarity: float,
    resume_text: str,
    required_skills: list,
    required_experience_years: float | None = None,
    resume_experience_years: float | None = None,
):
    """Backward-compatible helper kept for older call sites."""

    normalizer = SkillNormalizer()
    extractor = ExperienceExtractor()
    resume_mentions = normalizer.extract_skill_mentions(resume_text, required_skills)
    normalized_required = normalizer.normalize_skills(required_skills)
    matched = [skill for skill in normalized_required if skill in resume_mentions]
    missing = [skill for skill in normalized_required if skill not in matched]

    if resume_experience_years is None:
        resume_experience_years = extractor.extract_resume_experience_years(resume_text)

    if required_experience_years is None:
        experience_score = 1.0
        experience_gap_years = None
    elif resume_experience_years is None:
        experience_score = 0.0
        experience_gap_years = round(0.0 - required_experience_years, 1)
    else:
        experience_gap_years = round(resume_experience_years - required_experience_years, 1)
        experience_score = 1.0 if experience_gap_years >= 0 else max(resume_experience_years / required_experience_years, 0.0)

    skill_score = len(matched) / len(normalized_required) if normalized_required else 0.0
    calculator = ScoreCalculator()
    breakdown = calculator.score(
        semantic_score=cosine_similarity,
        skill_score=skill_score,
        related_skill_score=0.0,
        experience_score=experience_score,
        missing_mandatory_skills=missing,
        experience_gap_years=experience_gap_years,
    )

    return {
        "cosine_similarity": round(cosine_similarity, 3),
        "skill_match_score": round(skill_score, 3),
        "experience_match_score": round(experience_score, 3),
        "required_experience_years": None if required_experience_years is None else round(required_experience_years, 1),
        "resume_experience_years": None if resume_experience_years is None else round(resume_experience_years, 1),
        "experience_gap_years": experience_gap_years,
        "final_score": breakdown.final_score,
        "matched_skills": matched,
        "missing_skills": missing,
    }