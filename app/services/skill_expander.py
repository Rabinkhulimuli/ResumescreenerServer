from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from app.services.skill_knowledge_base import get_skill_knowledge_base, normalize_key
from app.services.skill_normalizer import SkillNormalizer


@dataclass(slots=True)
class ExpansionResult:
    original_skills: list[str]
    expanded_skills: list[str]
    related_skills: list[str]


class SkillExpander:
    def __init__(self) -> None:
        self.knowledge_base = get_skill_knowledge_base()
        self.normalizer = SkillNormalizer()

    def expand(self, skills: Iterable[str]) -> ExpansionResult:
        original = self.normalizer.normalize_skills(skills)
        expanded: list[str] = list(original)
        related: list[str] = []
        seen = {normalize_key(skill) for skill in expanded}

        for skill in original:
            for related_skill in self.knowledge_base.get_related_skills(skill):
                related_key = normalize_key(related_skill)
                if related_key and related_key not in seen:
                    seen.add(related_key)
                    related.append(related_skill)
                    expanded.append(related_skill)

        return ExpansionResult(original_skills=original, expanded_skills=self._dedupe(expanded), related_skills=self._dedupe(related))

    def expand_for_domain(self, skills: Iterable[str], domain: str | None) -> ExpansionResult:
        base = self.expand(skills)
        if not domain:
            return base

        domain_related = self.knowledge_base.get_domain_candidates(domain)
        for skill in domain_related:
            skill_key = normalize_key(skill)
            if skill_key and skill_key not in {normalize_key(item) for item in base.expanded_skills}:
                base.expanded_skills.append(skill)
        base.expanded_skills = self._dedupe(base.expanded_skills)
        return base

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
