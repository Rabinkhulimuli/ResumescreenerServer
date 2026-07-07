import re
import nltk
from functools import lru_cache
from typing import List

from app.startup import ensure_nltk_resources

@lru_cache(maxsize=1)
def get_stop_words() -> set[str]:
    ensure_nltk_resources()
    from nltk.corpus import stopwords

    return set(stopwords.words("english"))


def get_ignore_terms() -> set[str]:
    stop_words = get_stop_words()
    # We keep a tiny fallback list of generic technical-adjacent nouns
    # that NLTK sometimes accidentally tags as Proper Nouns if capitalized.
    # This is 90% smaller than the previous hardcoded lists!
    return stop_words | {
    "experience", "knowledge", "ability", "candidate", "role", "position", 
    "team", "work", "responsibilities", "requirements", "skills", "salary",
    "project", "services", "system", "design", "development", "engineer", "manager"
    }

KEYWORD_PATTERNS = [
    r"(?:experience\s+(?:with|in|working\s+with)|proficient\s+in|skilled\s+in|background\s+in|knowledge\s+of|familiar(?:ity)?\s+with|expertise\s+in|hands[- ]on\s+experience\s+with)\s+([^\.\n;:]+)",
    r"(?:skills|technologies|tech stack|stack|tools)(?:\s+required)?\s*:\s*([^\.\n;]+)"
]

def _normalize_phrase(text: str) -> str:
    text = text.lower().strip()
    text = text.replace("c#", "c sharp")
    text = text.replace("c++", "c plus plus")
    text = text.replace(".net", "dot net")
    text = re.sub(r"[^a-z0-9+#./\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def _split_candidates(fragment: str) -> List[str]:
    parts = re.split(r",|/|\band\b|\bor\b|\&|\|", fragment)
    return [part.strip() for part in parts if part.strip()]

def _is_valid_keyword(phrase: str) -> bool:
    phrase_lower = phrase.lower()
    if not phrase_lower or len(phrase_lower) <= 1:
        return False
    ignore_terms = get_ignore_terms()
    if phrase_lower in ignore_terms:
        return False
    tokens = phrase_lower.split()
    if len(tokens) > 3 or all(t in ignore_terms for t in tokens):
        return False
    return True

def extract_job_keywords(job_description: str, limit: int = 15) -> List[str]:
    if not isinstance(job_description, str):
        job_description = str(job_description)

    ignore_terms = get_ignore_terms()
    extracted = set()

    # 1. Regex Pattern Matching (Highly Accurate)
    for pattern in KEYWORD_PATTERNS:
        # Using case-insensitive search
        for match in re.findall(pattern, job_description, flags=re.IGNORECASE):
            for part in _split_candidates(match):
                normalized = _normalize_phrase(part)
                # Trim stopwords from bounds
                words = normalized.split()
                while words and words[0] in ignore_terms:
                    words.pop(0)
                while words and words[-1] in ignore_terms:
                    words.pop()
                final_phrase = " ".join(words)
                
                if _is_valid_keyword(final_phrase):
                    extracted.add(final_phrase)

    # 2. Advanced NLTK Part-of-Speech (POS) Tagging 
    # This naturally reads grammar to find Proper Nouns instead of using basic trigger words
    requirement_sentences = nltk.sent_tokenize(job_description)
    for sentence in requirement_sentences:
        # Tokenize the sentence and tag grammar parts (e.g. NNP = Proper Noun)
        tokens = nltk.word_tokenize(sentence)
        pos_tags = nltk.pos_tag(tokens)
        
        for word, tag in pos_tags:
            # Check if word is a Proper Noun (NNP) or a Foreign Word (FW - which tech skills often are)
            # or if it has weird technical characters like CamelCase, symbols, or numbers inside it
            is_proper_noun = tag in ("NNP", "NNPS", "FW")
            is_tech_format = bool(re.match(r"^[A-Z][a-z]+[A-Z][a-z]+$|^[A-Z]{2,}$|.*[.#+].*", word))
            
            if is_proper_noun or is_tech_format:
                normalized = _normalize_phrase(word)
                if _is_valid_keyword(normalized) and not any(char.isdigit() for char in normalized if len(normalized) == 1):
                    extracted.add(normalized)

    ranked = sorted(list(extracted), key=lambda value: (len(value.split()), len(value), value))
    return ranked[:limit]
