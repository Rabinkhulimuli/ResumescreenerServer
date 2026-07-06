from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SKILLS_PATH = DATA_DIR / "skills.json"
ALIASES_PATH = DATA_DIR / "aliases.json"
RELATED_PATH = DATA_DIR / "related_skills.json"


def normalize_key(value: str) -> str:
    if not isinstance(value, str):
        value = str(value)

    cleaned = value.lower().strip()
    cleaned = cleaned.replace("/", " ").replace("_", " ").replace("-", " ")
    cleaned = cleaned.replace(".", "")
    cleaned = "".join(character for character in cleaned if character.isalnum() or character in {"+", "#", " "})
    return " ".join(cleaned.split())


class SkillKnowledgeBase:
    def __init__(self) -> None:
        self._raw = self._load_json(SKILLS_PATH)
        self._aliases = {
            normalize_key(key): value.strip()
            for key, value in self._load_json(ALIASES_PATH).items()
            if isinstance(key, str) and isinstance(value, str)
        }
        self._related = {
            normalize_key(key): [item.strip() for item in values if isinstance(item, str) and item.strip()]
            for key, values in self._load_json(RELATED_PATH).items()
            if isinstance(key, str) and isinstance(values, list)
        }

        self._domains = self._build_domains()
        self._canonical_lookup = self._build_canonical_lookup()
        self._all_skills = list(self._canonical_lookup.values())

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _build_domains(self) -> dict[str, list[str]]:
        domains: dict[str, list[str]] = {}
        for domain in self._raw.get("domains", []):
            name = domain.get("name")
            skills = domain.get("skills", [])
            if isinstance(name, str) and isinstance(skills, list):
                domains[name] = [skill.strip() for skill in skills if isinstance(skill, str) and skill.strip()]
        return domains

    def _build_canonical_lookup(self) -> dict[str, str]:
        lookup: dict[str, str] = {}
        for skills in self._domains.values():
            for skill in skills:
                lookup[normalize_key(skill)] = skill
        for alias, canonical in self._aliases.items():
            lookup[alias] = canonical
            lookup[normalize_key(canonical)] = canonical
        return lookup

    @property
    def domains(self) -> list[str]:
        return list(self._domains.keys())

    @property
    def all_skills(self) -> list[str]:
        return self._all_skills

    def get_domain_skills(self, domain: str) -> list[str]:
        return list(self._domains.get(domain, []))

    def get_related_skills(self, skill: str) -> list[str]:
        canonical = self.resolve_skill(skill)
        related = self._related.get(normalize_key(canonical), [])
        return [self.resolve_skill(item) for item in related if self.resolve_skill(item)]

    def get_domain_candidates(self, domain: str) -> list[str]:
        domain_skills = self.get_domain_skills(domain)
        expanded = list(domain_skills)
        for skill in domain_skills:
            expanded.extend(self.get_related_skills(skill))
        return self._dedupe(expanded)

    def resolve_skill(self, value: str) -> str:
        if not isinstance(value, str):
            value = str(value)

        key = normalize_key(value)
        if not key:
            return ""

        if key in self._canonical_lookup:
            return self._canonical_lookup[key]

        spaced_key = key.replace(" ", "")
        if spaced_key in self._canonical_lookup:
            return self._canonical_lookup[spaced_key]

        return value.strip().title()

    def is_known_skill(self, value: str) -> bool:
        return normalize_key(value) in self._canonical_lookup

    def match_alias(self, value: str) -> str:
        key = normalize_key(value)
        return self._aliases.get(key, "")

    def domain_for_skill(self, value: str) -> str | None:
        canonical = self.resolve_skill(value)
        canonical_key = normalize_key(canonical)
        for domain, skills in self._domains.items():
            if canonical in skills or canonical_key in {normalize_key(skill) for skill in skills}:
                return domain
        return None

    def build_domain_profile(self, domain: str) -> str:
        skills = self.get_domain_candidates(domain)
        return f"{domain}. Skills: {', '.join(skills)}."

    @staticmethod
    def _dedupe(values: list[str]) -> list[str]:
        seen: set[str] = set()
        deduped: list[str] = []
        for value in values:
            key = normalize_key(value)
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(value)
        return deduped


@lru_cache(maxsize=1)
def get_skill_knowledge_base() -> SkillKnowledgeBase:
    return SkillKnowledgeBase()
