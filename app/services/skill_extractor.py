from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from app.services.skill_expander import SkillExpander
from app.services.skill_knowledge_base import get_skill_knowledge_base
from app.services.skill_normalizer import SkillNormalizer
from app.services.semantic_matcher import SemanticMatcher


@dataclass(slots=True)
class SkillExtractionResult:
    canonical_skills: list[str]
    related_skills: list[str]
    normalized_phrases: list[str]
    matched_phrases: list[str]
    semantic_matches: list[dict[str, object]]


class SkillExtractor:
    def __init__(self, matcher: SemanticMatcher | None = None) -> None:
        self.knowledge_base = get_skill_knowledge_base()
        self.normalizer = SkillNormalizer()
        self.expander = SkillExpander()
        self.matcher = matcher or SemanticMatcher()

    def extract(self, text: str, domain: str | None = None, skill_pool: Iterable[str] | None = None) -> SkillExtractionResult:
        pool = list(skill_pool) if skill_pool else (self.knowledge_base.get_domain_candidates(domain) if domain else self.knowledge_base.all_skills)
        phrases = self.normalizer.extract_candidate_phrases(text)
        direct_mentions = self.normalizer.extract_skill_mentions(text, pool)
        semantic_matches = self.matcher.map_phrases_to_skills(phrases, pool)

        canonical_skills = self.normalizer.normalize_skills(direct_mentions + [item["canonical_skill"] for item in semantic_matches])
        expanded = self.expander.expand(canonical_skills)
        matched_phrases = self.normalizer.canonicalize_phrases(phrases)

        return SkillExtractionResult(
            canonical_skills=expanded.expanded_skills,
            related_skills=expanded.related_skills,
            normalized_phrases=phrases,
            matched_phrases=matched_phrases,
            semantic_matches=semantic_matches,
        )
