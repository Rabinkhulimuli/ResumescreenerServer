from __future__ import annotations

from app.services.skill_normalizer import SkillNormalizer


_NORMALIZER = SkillNormalizer()


def clean_text(text):
    if not isinstance(text, str):
        text = str(text)

    return _NORMALIZER.normalize_text(text)
