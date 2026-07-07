from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from sentence_transformers import util

from app.services.domain_classifier import DomainClassifier
from app.services.experience_extractor import ExperienceExtractor
from app.services.explanation_engine import ExplanationEngine
from app.services.preprocess import clean_text
from app.services.scoring import PenaltyConfig, ScoreCalculator
from app.services.semantic_matcher import SemanticMatcher
from app.services.skill_extractor import SkillExtractor
from app.services.skill_knowledge_base import get_skill_knowledge_base
from app.services.skill_normalizer import SkillNormalizer
from app.utils.cosine_similarity import cosine_similarity_batch
from app.utils.resume_analysis import analyze_resume_text
from app.services.parser import extract_text


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RankingConfig:
    similarity_threshold: float = 0.74
    related_threshold: float = 0.62
    penalties: PenaltyConfig = field(default_factory=PenaltyConfig)


class ResumeRankingService:
    def __init__(self) -> None:
        self.knowledge_base = get_skill_knowledge_base()
        self.normalizer = SkillNormalizer()
        self.semantic_matcher = SemanticMatcher()
        self.domain_classifier = DomainClassifier(self.semantic_matcher)
        self.experience_extractor = ExperienceExtractor()
        self.explanation_engine = ExplanationEngine()
        self.scorer = ScoreCalculator()
        self.model = self.semantic_matcher.model

    def _dedupe_preserve_order(self, values: list[str]) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for value in values:
            key = self.normalizer.normalize_text(value)
            if not key or key in seen:
                continue
            seen.add(key)
            ordered.append(value)
        return ordered

    def _normalize_explicit_skills(self, text: str) -> list[str]:
        extracted = self.normalizer.extract_skill_mentions(text, self.knowledge_base.all_skills)
        return self._dedupe_preserve_order([self.normalizer.normalize_skill(skill) for skill in extracted])

    def _intersect_preserve_order(self, left: list[str], right: list[str]) -> list[str]:
        right_keys = {self.normalizer.normalize_text(value) for value in right}
        matched: list[str] = []
        seen: set[str] = set()
        for value in left:
            key = self.normalizer.normalize_text(value)
            if key in right_keys and key not in seen:
                matched.append(value)
                seen.add(key)
        return matched

    def _difference_preserve_order(self, left: list[str], right: list[str]) -> list[str]:
        right_keys = {self.normalizer.normalize_text(value) for value in right}
        missing: list[str] = []
        seen: set[str] = set()
        for value in left:
            key = self.normalizer.normalize_text(value)
            if key not in right_keys and key not in seen:
                missing.append(value)
                seen.add(key)
        return missing

    def rank(self, job_description: str, resumes: list[Any]) -> list[dict[str, Any]]:
        job_description = job_description or ""
        job_text = clean_text(job_description)
        job_phrases = self.normalizer.extract_candidate_phrases(job_description)
        domain_result = self.domain_classifier.classify(job_description, candidate_phrases=job_phrases)

        logger.info("Ranking %d resume(s)", len(resumes))

        jd_skills = self._normalize_explicit_skills(job_description)
        if not jd_skills:
            jd_skills = []
        required_experience_years = self.experience_extractor.extract_required_experience_years(job_description)
        required_certifications = self.experience_extractor.extract_certification_mentions(job_description)

        job_embedding = self.model.encode([job_text], convert_to_tensor=True, show_progress_bar=False)[0]

        extracted_records: list[dict[str, Any]] = []
        for resume_file in resumes:
            parse_error = ""
            try:
                raw_text = extract_text(resume_file)
            except ValueError as exc:
                logger.warning("Resume parsing failed for %s: %s", resume_file.filename, exc)
                raw_text = ""
                parse_error = str(exc)

            validation = analyze_resume_text(raw_text)
            screening_status = "valid_resume" if validation["is_resume"] else "not_resume"
            if not raw_text or not str(raw_text).strip():
                screening_status = "unreadable_or_unsupported"

            if parse_error:
                validation["validation_reasons"] = [parse_error, *validation["validation_reasons"]]

            extracted_records.append(
                {
                    "file": resume_file,
                    "filename": resume_file.filename,
                    "raw_text": raw_text,
                    "clean_text": clean_text(raw_text),
                    "validation": validation,
                    "screening_status": screening_status,
                    "resume_experience_years": self.experience_extractor.extract_resume_experience_years(raw_text),
                    "resume_certifications": self.experience_extractor.extract_certification_mentions(raw_text),
                }
            )

        valid_records = [record for record in extracted_records if record["validation"]["is_resume"] and record["clean_text"].strip()]
        resume_embeddings = []
        if valid_records:
            resume_embeddings = self.model.encode([record["clean_text"] for record in valid_records], convert_to_tensor=True, show_progress_bar=False)
            try:
                similarity_scores = cosine_similarity_batch(job_embedding.detach().cpu().numpy(), resume_embeddings.detach().cpu().numpy()).tolist()
            except Exception:
                similarity_scores = util.cos_sim(job_embedding, resume_embeddings)[0].tolist()
        else:
            similarity_scores = []

        results: list[dict[str, Any]] = []
        valid_index = 0
        for record in extracted_records:
            validation = record["validation"]
            if not validation["is_resume"] or not record["clean_text"].strip():
                reasons = list(validation["validation_reasons"])
                if record["screening_status"] == "unreadable_or_unsupported":
                    reasons.append("File format is unsupported or the file is image-only")

                results.append(
                    {
                        "resume": record["filename"],
                        "is_resume": False,
                        "screening_status": record["screening_status"],
                        "validation_score": validation["validation_score"],
                        "validation_reasons": reasons,
                        "domain_detected": domain_result.domain,
                        "domain_confidence": domain_result.confidence,
                        "semantic_similarity": 0.0,
                        "cosine_similarity": 0.0,
                        "skill_match_score": 0.0,
                        "related_skill_score": 0.0,
                        "experience_match_score": 0.0,
                        "final_score": 0.0,
                        "matched_skills": [],
                        "related_skills_detected": [],
                        "normalized_skills": jd_skills,
                        "missing_skills": jd_skills,
                        "required_experience_years": required_experience_years,
                        "resume_experience_years": record["resume_experience_years"],
                        "experience_gap_years": None,
                        "required_certifications": required_certifications,
                        "resume_certifications": record["resume_certifications"],
                        "missing_certifications": required_certifications,
                        "penalty_score": 0.0,
                        "recommendation": "Not a resume",
                        "explanation": "File could not be analyzed as a resume.",
                        "score_breakdown": {
                            "semantic_score": 0.0,
                            "skill_score": 0.0,
                            "related_skill_score": 0.0,
                            "experience_score": 0.0,
                            "base_score": 0.0,
                            "penalty_score": 0.0,
                            "final_score": 0.0,
                        },
                    }
                )
                continue

            semantic_similarity = float(similarity_scores[valid_index]) if valid_index < len(similarity_scores) else 0.0
            valid_index += 1

            resume_skills = self._normalize_explicit_skills(record["raw_text"])

            matched_skills = self._intersect_preserve_order(jd_skills, resume_skills)
            missing_skills = self._difference_preserve_order(jd_skills, resume_skills)

            skill_score = len(matched_skills) / len(jd_skills) if jd_skills else 0.0
            related_skill_score = 0.0

            experience = self.experience_extractor.analyze_experience(job_description, record["raw_text"])
            missing_certifications = [cert for cert in required_certifications if cert.lower() not in " ".join(record["resume_certifications"]).lower()]

            score_breakdown = self.scorer.score(
                semantic_score=semantic_similarity,
                skill_score=skill_score,
                related_skill_score=related_skill_score,
                experience_score=experience.score,
                missing_mandatory_skills=missing_skills,
                missing_related_skills=[],
                missing_certifications=missing_certifications,
                experience_gap_years=experience.gap_years,
            )

            explanation = self.explanation_engine.build_explanation(
                domain=domain_result.domain,
                matched_skills=matched_skills,
                related_skills=[],
                missing_skills=missing_skills,
                normalized_skills=jd_skills,
                semantic_similarity=semantic_similarity,
                experience_score=experience.score,
                experience_gap_years=experience.gap_years,
                missing_certifications=missing_certifications,
            )

            if score_breakdown.final_score >= 0.75 and skill_score >= 0.7:
                recommendation = "Strong match"
            elif score_breakdown.final_score >= 0.5:
                recommendation = "Moderate match"
            else:
                recommendation = "Low match"

            results.append(
                {
                    "resume": record["filename"],
                    "is_resume": True,
                    "screening_status": record["screening_status"],
                    "validation_score": validation["validation_score"],
                    "validation_reasons": validation["validation_reasons"],
                    "domain_detected": domain_result.domain,
                    "domain_confidence": domain_result.confidence,
                    "domain_rationale": domain_result.rationale,
                    "semantic_similarity": round(semantic_similarity, 3),
                    "cosine_similarity": round(semantic_similarity, 3),
                    "skill_match_score": round(skill_score, 3),
                    "related_skill_score": round(related_skill_score, 3),
                    "experience_match_score": experience.score,
                    "final_score": score_breakdown.final_score,
                    "matched_skills": matched_skills,
                    "related_skills_detected": [],
                    "normalized_skills": jd_skills,
                    "missing_skills": missing_skills,
                    "required_experience_years": experience.required_years,
                    "resume_experience_years": experience.resume_years,
                    "experience_gap_years": experience.gap_years,
                    "required_certifications": required_certifications,
                    "resume_certifications": record["resume_certifications"],
                    "missing_certifications": missing_certifications,
                    "penalty_score": score_breakdown.penalty_score,
                    "recommendation": recommendation,
                    "explanation": explanation.explanation,
                    "summary_points": explanation.summary_points,
                    "score_breakdown": {
                        "semantic_score": score_breakdown.semantic_score,
                        "skill_score": score_breakdown.skill_score,
                        "related_skill_score": score_breakdown.related_skill_score,
                        "experience_score": score_breakdown.experience_score,
                        "base_score": score_breakdown.base_score,
                        "penalty_score": score_breakdown.penalty_score,
                        "final_score": score_breakdown.final_score,
                    },
                }
            )

        results.sort(key=lambda item: item["final_score"], reverse=True)
        logger.info("Completed ranking run for %d resume(s)", len(results))
        return results
