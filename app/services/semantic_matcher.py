from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

from sentence_transformers import SentenceTransformer, util

from app.startup import get_sentence_transformer_model
from app.services.skill_knowledge_base import get_skill_knowledge_base, normalize_key
from app.services.skill_normalizer import SkillNormalizer


@dataclass(slots=True)
class SkillMatchDetail:
    required_skill: str
    canonical_skill: str
    matched_phrase: str
    match_type: str
    score: float


@dataclass(slots=True)
class SkillCoverageResult:
    normalized_required_skills: list[str]
    matched_skills: list[str]
    related_skills_detected: list[str]
    missing_skills: list[str]
    match_details: list[SkillMatchDetail]
    skill_score: float
    related_skill_score: float


class SemanticMatcher:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.74,
        related_threshold: float = 0.62,
        model: SentenceTransformer | None = None,
    ) -> None:
        self.knowledge_base = get_skill_knowledge_base()
        self.normalizer = SkillNormalizer()
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.related_threshold = related_threshold
        self.model = model or self._load_model(model_name)

    @staticmethod
    @lru_cache(maxsize=1)
    def _load_model(model_name: str) -> SentenceTransformer:
        return get_sentence_transformer_model(model_name)

    def semantic_similarity(self, left_text: str, right_text: str) -> float:
        if not left_text or not right_text:
            return 0.0

        embeddings = self.model.encode([left_text, right_text], convert_to_tensor=True, show_progress_bar=False)
        score = util.cos_sim(embeddings[0], embeddings[1]).item()
        return float(score)

    def map_phrases_to_skills(self, phrases: Iterable[str], skill_pool: Iterable[str] | None = None) -> list[dict[str, object]]:
        normalized_pool = self.normalizer.normalize_skills(skill_pool or self.knowledge_base.all_skills)
        canonical_pool = self._dedupe(normalized_pool)
        phrase_list = [phrase for phrase in phrases if isinstance(phrase, str) and phrase.strip()]
        if not phrase_list or not canonical_pool:
            return []

        phrase_embeddings = self.model.encode(phrase_list, convert_to_tensor=True, show_progress_bar=False)
        skill_embeddings = self.model.encode(canonical_pool, convert_to_tensor=True, show_progress_bar=False)
        similarity_matrix = util.cos_sim(phrase_embeddings, skill_embeddings)

        mapped: list[dict[str, object]] = []
        seen: set[str] = set()

        for phrase_index, phrase in enumerate(phrase_list):
            best_index = int(similarity_matrix[phrase_index].argmax().item())
            best_score = float(similarity_matrix[phrase_index][best_index].item())
            if best_score < self.related_threshold:
                continue

            canonical_skill = canonical_pool[best_index]
            canonical_key = normalize_key(canonical_skill)
            if canonical_key in seen:
                continue
            seen.add(canonical_key)
            mapped.append(
                {
                    "phrase": phrase,
                    "canonical_skill": canonical_skill,
                    "match_type": "semantic" if best_score >= self.similarity_threshold else "related",
                    "score": round(best_score, 3),
                }
            )

        return mapped

    def match_required_skills(
        self,
        required_skills: Iterable[str],
        candidate_phrases: Iterable[str],
        related_pool: Iterable[str] | None = None,
    ) -> SkillCoverageResult:
        normalized_required = self.normalizer.normalize_skills(required_skills)
        candidates = self._dedupe(self.normalizer.canonicalize_phrases(candidate_phrases))
        related_values = self._dedupe(self.normalizer.normalize_skills(related_pool or []))

        if not normalized_required:
            return SkillCoverageResult(
                normalized_required_skills=[],
                matched_skills=[],
                related_skills_detected=[],
                missing_skills=[],
                match_details=[],
                skill_score=0.0,
                related_skill_score=0.0,
            )

        candidate_keys = {normalize_key(candidate): candidate for candidate in candidates}
        related_keys = {normalize_key(value) for value in related_values}
        skill_embeddings = self.model.encode(normalized_required + candidates, convert_to_tensor=True, show_progress_bar=False)
        required_embeddings = skill_embeddings[: len(normalized_required)]
        candidate_embeddings = skill_embeddings[len(normalized_required) :]

        matched_skills: list[str] = []
        related_skills_detected: list[str] = []
        missing_skills: list[str] = []
        details: list[SkillMatchDetail] = []

        if len(candidates) == 0:
            return SkillCoverageResult(
                normalized_required_skills=normalized_required,
                matched_skills=[],
                related_skills_detected=[],
                missing_skills=normalized_required,
                match_details=[],
                skill_score=0.0,
                related_skill_score=0.0,
            )

        similarity_matrix = util.cos_sim(required_embeddings, candidate_embeddings)

        for required_index, required_skill in enumerate(normalized_required):
            required_key = normalize_key(required_skill)
            direct_candidate = candidate_keys.get(required_key)
            if direct_candidate:
                matched_skills.append(required_skill)
                details.append(
                    SkillMatchDetail(
                        required_skill=required_skill,
                        canonical_skill=required_skill,
                        matched_phrase=direct_candidate,
                        match_type="exact",
                        score=1.0,
                    )
                )
                continue

            best_index = int(similarity_matrix[required_index].argmax().item())
            best_score = float(similarity_matrix[required_index][best_index].item())
            best_candidate = candidates[best_index]
            best_candidate_key = normalize_key(best_candidate)

            related_match = required_key in related_keys or best_candidate_key in related_keys
            if best_score >= self.similarity_threshold:
                matched_skills.append(required_skill)
                details.append(
                    SkillMatchDetail(
                        required_skill=required_skill,
                        canonical_skill=required_skill,
                        matched_phrase=best_candidate,
                        match_type="semantic",
                        score=round(best_score, 3),
                    )
                )
            elif best_score >= self.related_threshold or related_match:
                related_skills_detected.append(best_candidate)
                details.append(
                    SkillMatchDetail(
                        required_skill=required_skill,
                        canonical_skill=required_skill,
                        matched_phrase=best_candidate,
                        match_type="related",
                        score=round(best_score, 3),
                    )
                )
            else:
                missing_skills.append(required_skill)
                details.append(
                    SkillMatchDetail(
                        required_skill=required_skill,
                        canonical_skill=required_skill,
                        matched_phrase="",
                        match_type="missing",
                        score=round(best_score, 3),
                    )
                )

        skill_score = len(matched_skills) / len(normalized_required) if normalized_required else 0.0
        related_skill_score = len(self._dedupe(related_skills_detected)) / len(normalized_required) if normalized_required else 0.0

        return SkillCoverageResult(
            normalized_required_skills=normalized_required,
            matched_skills=self._dedupe(matched_skills),
            related_skills_detected=self._dedupe(related_skills_detected),
            missing_skills=self._dedupe(missing_skills),
            match_details=details,
            skill_score=round(skill_score, 3),
            related_skill_score=round(related_skill_score, 3),
        )

    @staticmethod
    def _dedupe(values: Iterable[str]) -> list[str]:
        seen: set[str] = set()
        deduped: list[str] = []
        for value in values:
            key = normalize_key(value)
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(value)
        return deduped
