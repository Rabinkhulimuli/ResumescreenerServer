from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from app.services.skill_knowledge_base import get_skill_knowledge_base, normalize_key


_SPLIT_PATTERN = re.compile(r"[\n\r\t,;|/•]+|(?<=[.!?])\s+")
_WORD_PATTERN = re.compile(r"[A-Za-z0-9+#.\-]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "into",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
    "using",
    "use",
    "preferred",
    "preferred.",
    "experience",
    "knowledge",
    "skills",
    "skill",
    "ability",
    "able",
}


@dataclass(slots=True)
class PhraseExtractionResult:
    raw_phrases: list[str]
    canonical_skills: list[str]


class SkillNormalizer:
    def __init__(self) -> None:
        self.knowledge_base = get_skill_knowledge_base()

    def normalize_text(self, text: str) -> str:
        if not isinstance(text, str):
            text = str(text)

        text = text.lower()
        text = text.replace("\u2013", "-").replace("\u2014", "-")
        text = re.sub(r"[^a-z0-9+#.\s/\-]", " ", text)
        text = re.sub(r"[\-/_.]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def normalize_skill(self, raw_skill: str) -> str:
        if not isinstance(raw_skill, str):
            raw_skill = str(raw_skill)

        stripped = raw_skill.strip()
        if not stripped:
            return ""

        alias = self.knowledge_base.match_alias(stripped)
        if alias:
            return alias

        canonical = self.knowledge_base.resolve_skill(stripped)
        if canonical:
            return canonical

        return stripped.title()

    def normalize_skills(self, skills: Iterable[str]) -> list[str]:
        normalized: list[str] = []
        for skill in skills:
            resolved = self.normalize_skill(skill)
            if resolved:
                normalized.append(resolved)
        return self._dedupe(normalized)

    def extract_candidate_phrases(self, text: str, max_phrases: int = 120) -> list[str]:
        if not isinstance(text, str):
            text = str(text)

        phrases: list[str] = []
        seen: set[str] = set()

        for chunk in _SPLIT_PATTERN.split(text):
            chunk = chunk.strip(" -:\t\n\r")
            if not chunk:
                continue

            words = _WORD_PATTERN.findall(chunk)
            if not words:
                continue

            if len(words) <= 6:
                phrase = " ".join(words)
                key = normalize_key(phrase)
                if key and key not in seen and len(phrase) <= 80:
                    seen.add(key)
                    phrases.append(phrase)

            for size in range(2, min(5, len(words) + 1)):
                for index in range(len(words) - size + 1):
                    window = words[index : index + size]
                    if window[0].lower() in _STOPWORDS and window[-1].lower() in _STOPWORDS:
                        continue
                    phrase = " ".join(window)
                    key = normalize_key(phrase)
                    if key and key not in seen and len(phrase) <= 80:
                        seen.add(key)
                        phrases.append(phrase)
                        if len(phrases) >= max_phrases:
                            return phrases

        return phrases[:max_phrases]

    def extract_skill_mentions(self, text: str, skill_pool: Iterable[str] | None = None) -> list[str]:
        if not isinstance(text, str):
            text = str(text)

        search_text = self.normalize_text(text)
        pool = list(skill_pool) if skill_pool else self.knowledge_base.all_skills
        matched: list[str] = []
        seen: set[str] = set()

        for skill in sorted(pool, key=len, reverse=True):
            normalized_skill = self.normalize_text(skill)
            if not normalized_skill:
                continue

            if self._contains_phrase(search_text, normalized_skill):
                canonical = self.normalize_skill(skill)
                key = normalize_key(canonical)
                if key and key not in seen:
                    seen.add(key)
                    matched.append(canonical)
                    continue

            alias = self.knowledge_base.match_alias(skill)
            if alias and self._contains_phrase(search_text, self.normalize_text(skill)):
                key = normalize_key(alias)
                if key and key not in seen:
                    seen.add(key)
                    matched.append(alias)

        return self._dedupe(matched)

    def canonicalize_phrases(self, phrases: Iterable[str]) -> list[str]:
        canonical: list[str] = []
        for phrase in phrases:
            resolved = self.normalize_skill(phrase)
            if resolved:
                canonical.append(resolved)
        return self._dedupe(canonical)

    @staticmethod
    def _contains_phrase(text: str, phrase: str) -> bool:
        if not phrase:
            return False
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
        return bool(pattern.search(text))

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
