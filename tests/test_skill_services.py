from __future__ import annotations

import unittest

from app.services.experience_extractor import ExperienceExtractor
from app.services.explanation_engine import ExplanationEngine
from app.services.scoring import ScoreCalculator
from app.services.skill_expander import SkillExpander
from app.services.skill_knowledge_base import get_skill_knowledge_base
from app.services.skill_normalizer import SkillNormalizer


class SkillServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.knowledge_base = get_skill_knowledge_base()
        self.normalizer = SkillNormalizer()
        self.expander = SkillExpander()
        self.experience_extractor = ExperienceExtractor()
        self.scorer = ScoreCalculator()
        self.explanation_engine = ExplanationEngine()

    def test_alias_normalization(self) -> None:
        self.assertEqual(self.normalizer.normalize_skill("ReactJS"), "React")
        self.assertEqual(self.normalizer.normalize_skill("ML"), "Machine Learning")
        self.assertEqual(self.normalizer.normalize_skill("Postgres"), "PostgreSQL")

    def test_skill_expansion_for_mern(self) -> None:
        expansion = self.expander.expand(["MERN"])
        self.assertIn("MERN Stack", expansion.original_skills)
        self.assertIn("MongoDB", expansion.expanded_skills)
        self.assertIn("Express", expansion.expanded_skills)
        self.assertIn("React", expansion.expanded_skills)
        self.assertIn("Node.js", expansion.expanded_skills)

    def test_experience_extraction(self) -> None:
        years = self.experience_extractor.extract_required_experience_years("Requires at least 3 years of experience.")
        self.assertEqual(years, 3.0)

        resume_years = self.experience_extractor.extract_resume_experience_years(
            "Software Engineer\nJan 2020 - Present\nFrontend Engineer\nJan 2018 - Dec 2019"
        )
        self.assertGreaterEqual(resume_years, 6.0)

    def test_scoring_and_explanation(self) -> None:
        breakdown = self.scorer.score(
            semantic_score=0.8,
            skill_score=0.75,
            related_skill_score=0.5,
            experience_score=1.0,
            missing_mandatory_skills=["Node.js"],
            missing_certifications=[],
            experience_gap_years=1.0,
        )
        self.assertGreater(breakdown.base_score, 0.0)
        self.assertLessEqual(breakdown.final_score, breakdown.base_score)

        explanation = self.explanation_engine.build_explanation(
            domain="Software Engineering",
            matched_skills=["React", "Node.js"],
            related_skills=["MERN Stack"],
            missing_skills=["Kubernetes"],
            normalized_skills=["React", "Node.js", "Kubernetes"],
            semantic_similarity=0.82,
            experience_score=0.9,
            experience_gap_years=1.0,
            missing_certifications=["AWS Certified Solutions Architect"],
        )
        self.assertIn("Software Engineering", explanation.explanation)
        self.assertTrue(any("Matched" in point for point in explanation.summary_points))


if __name__ == "__main__":
    unittest.main()
