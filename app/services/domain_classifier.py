from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

from app.services.semantic_matcher import SemanticMatcher
from app.services.skill_knowledge_base import get_skill_knowledge_base, normalize_key
from app.services.skill_normalizer import SkillNormalizer


DOMAIN_PROFILES = {
    "Software Engineering": "backend frontend web application engineering APIs cloud deployment DevOps testing microservices software architecture",
    "Data Science": "statistics machine learning analysis modeling experimentation data pipelines dashboards forecasting Python SQL",
    "AI/ML": "machine learning deep learning transformers embeddings model training prompt engineering NLP computer vision",
    "Marketing": "digital marketing SEO SEM customer acquisition content strategy campaign management analytics brand growth",
    "Sales": "lead generation prospecting account management pipeline forecasting negotiation CRM revenue growth",
    "HR": "human resources recruiting talent acquisition interviewing onboarding employee relations workforce planning",
    "Finance": "financial analysis budgeting forecasting valuation modeling accounting risk management reporting",
    "Accounting": "bookkeeping general ledger reconciliation audit tax financial reporting accounts payable receivable",
    "Healthcare": "patient care clinical documentation HIPAA EHR EMR triage nursing compliance diagnostics",
    "Education": "curriculum instruction classroom management assessment learning outcomes educational technology teaching",
    "Customer Support": "customer support help desk troubleshooting ticketing escalation resolution service management",
    "Operations": "operations management process improvement logistics supply chain inventory quality assurance vendor management",
    "Project Management": "project management agile scrum stakeholder management planning delivery risk management budgeting",
}


@dataclass(slots=True)
class DomainClassificationResult:
    domain: str
    confidence: float
    semantic_score: float
    frequency_score: float
    matching_skills: list[str]
    rationale: str


class DomainClassifier:
    def __init__(self, matcher: SemanticMatcher | None = None) -> None:
        self.knowledge_base = get_skill_knowledge_base()
        self.normalizer = SkillNormalizer()
        self.matcher = matcher or SemanticMatcher()

    @lru_cache(maxsize=1)
    def _domain_profile_embedding(self, domain: str):
        profile_text = f"{domain}. {DOMAIN_PROFILES.get(domain, '')} {self.knowledge_base.build_domain_profile(domain)}"
        return self.matcher.model.encode([profile_text], convert_to_tensor=True, show_progress_bar=False)[0]

    def classify(
        self,
        job_description: str,
        extracted_skills: Iterable[str] | None = None,
        candidate_phrases: Iterable[str] | None = None,
    ) -> DomainClassificationResult:
        normalized_skills = self.normalizer.normalize_skills(extracted_skills or [])
        candidate_phrases_list = self.normalizer.canonicalize_phrases(candidate_phrases or [])
        skill_set = {normalize_key(skill): skill for skill in normalized_skills}
        skill_hits_by_domain: dict[str, list[str]] = {}
        best_domain = "Software Engineering"
        best_score = 0.0
        best_semantic = 0.0
        best_frequency = 0.0

        for domain in self.knowledge_base.domains:
            domain_skills = self.knowledge_base.get_domain_candidates(domain)
            domain_keys = {normalize_key(skill) for skill in domain_skills}
            matching_skills = [skill for key, skill in skill_set.items() if key in domain_keys]
            frequency_score = 0.0
            if normalized_skills:
                frequency_score = len(matching_skills) / len(normalized_skills)
            coverage_score = len(matching_skills) / len(domain_skills) if domain_skills else 0.0
            frequency_score = (0.7 * frequency_score) + (0.3 * coverage_score)

            semantic_embedding = self.matcher.model.encode([job_description], convert_to_tensor=True, show_progress_bar=False)[0]
            domain_embedding = self._domain_profile_embedding(domain)
            semantic_score = float(self.matcher.semantic_similarity(job_description, f"{domain}. {DOMAIN_PROFILES.get(domain, '')}"))
            semantic_score = max(semantic_score, float(self.matcher.semantic_similarity(job_description, self.knowledge_base.build_domain_profile(domain))))
            combined_score = (0.55 * semantic_score) + (0.45 * frequency_score)

            if combined_score > best_score:
                best_score = combined_score
                best_domain = domain
                best_semantic = semantic_score
                best_frequency = frequency_score
                skill_hits_by_domain[domain] = matching_skills

        matching_skills = skill_hits_by_domain.get(best_domain, [])
        rationale_parts = []
        if matching_skills:
            rationale_parts.append(f"skill signals: {', '.join(matching_skills[:5])}")
        if candidate_phrases_list:
            rationale_parts.append(f"phrase signals: {', '.join(candidate_phrases_list[:3])}")
        rationale = "; ".join(rationale_parts) if rationale_parts else "domain selected from semantic profile match"

        return DomainClassificationResult(
            domain=best_domain,
            confidence=round(min(max(best_score, 0.0), 1.0), 3),
            semantic_score=round(best_semantic, 3),
            frequency_score=round(best_frequency, 3),
            matching_skills=matching_skills,
            rationale=rationale,
        )
