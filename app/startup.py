from __future__ import annotations

import logging
import os
from functools import lru_cache

import nltk
from sentence_transformers import SentenceTransformer
from transformers import pipeline


logger = logging.getLogger(__name__)

_SENTENCE_TRANSFORMER_MODEL = os.getenv("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")
_NER_MODEL = os.getenv("NER_MODEL_NAME", "dslim/bert-base-NER")

_NLTK_RESOURCES: tuple[tuple[str, str], ...] = (
    ("stopwords", "corpora/stopwords"),
    ("punkt", "tokenizers/punkt"),
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger"),
    ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
)


def _resource_missing(resource_path: str) -> bool:
    try:
        nltk.data.find(resource_path)
        return False
    except LookupError:
        return True


def ensure_nltk_resources() -> None:
    for package_name, resource_path in _NLTK_RESOURCES:
        if _resource_missing(resource_path):
            logger.info("Downloading missing NLTK resource: %s", package_name)
            nltk.download(package_name, quiet=True)


@lru_cache(maxsize=4)
def _load_sentence_transformer_model(resolved_model_name: str) -> SentenceTransformer:
    logger.info("Loading SentenceTransformer model: %s", resolved_model_name)
    return SentenceTransformer(resolved_model_name)


def get_sentence_transformer_model(model_name: str | None = None) -> SentenceTransformer:
    resolved_model_name = model_name or _SENTENCE_TRANSFORMER_MODEL
    return _load_sentence_transformer_model(resolved_model_name)


@lru_cache(maxsize=1)
def get_ner_pipeline():
    logger.info("Loading Hugging Face NER pipeline: %s", _NER_MODEL)
    return pipeline(task="token-classification", model=_NER_MODEL, aggregation_strategy="simple")


@lru_cache(maxsize=1)
def get_stop_words() -> set[str]:
    ensure_nltk_resources()
    from nltk.corpus import stopwords

    return set(stopwords.words("english"))


@lru_cache(maxsize=1)
def get_resume_ranking_service():
    from app.services.ranking_service import ResumeRankingService

    logger.info("Creating ResumeRankingService singleton")
    return ResumeRankingService()


def initialize_app_resources() -> None:
    ensure_nltk_resources()
    get_sentence_transformer_model()
    get_ner_pipeline()
    get_stop_words()
    get_resume_ranking_service()
