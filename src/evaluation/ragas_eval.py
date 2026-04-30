"""
RAGAS Evaluation Module
Evaluates RAG pipeline quality using faithfulness, answer relevancy,
context precision, and context recall metrics.
"""

import logging
from typing import List, Dict, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class EvaluationSample:
    """A single evaluation sample."""
    question: str
    answer: str
    contexts: List[str]
    ground_truth: Optional[str] = None


@dataclass
class EvaluationReport:
    """Aggregated evaluation results."""
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    answer_correctness: float = 0.0
    num_samples: int = 0
    raw_scores: List[Dict] = field(default_factory=list)

    def summary(self) -> Dict:
        return {
            "faithfulness": round(self.faithfulness, 4),
            "answer_relevancy": round(self.answer_relevancy, 4),
            "context_precision": round(self.context_precision, 4),
            "context_recall": round(self.context_recall, 4),
            "answer_correctness": round(self.answer_correctness, 4),
            "num_samples": self.num_samples,
            "average_score": round(
                (self.faithfulness + self.answer_relevancy + self.context_precision + self.context_recall) / 4, 4
            ),
        }

    def __repr__(self):
        s = self.summary()
        lines = ["=" * 50, "RAG Evaluation Report", "=" * 50]
        for k, v in s.items():
            lines.append(f"  {k:<25}: {v}")
        lines.append("=" * 50)
        return "\n".join(lines)


class RAGEvaluator:
    """
    Evaluates a RAG pipeline using RAGAS metrics.

    Metrics:
        - faithfulness:       Is the answer grounded in the provided context?
        - answer_relevancy:   How relevant is the answer to the question?
        - context_precision:  Are the retrieved chunks relevant?
        - context_recall:     Does the context cover the ground truth? (requires ground_truth)
        - answer_correctness: Factual correctness vs ground truth. (requires ground_truth)

    Example:
        evaluator = RAGEvaluator()
        samples = [EvaluationSample(question=q, answer=a, contexts=ctx, ground_truth=gt)]
        report = evaluator.evaluate(samples)
        print(report)
    """

    def __init__(self, llm_provider: str = "openai", llm_model: str = "gpt-4o"):
        self.llm_provider = llm_provider
        self.llm_model = llm_model

    def evaluate(self, samples: List[EvaluationSample]) -> EvaluationReport:
        """
        Run RAGAS evaluation on a list of samples.

        Args:
            samples: List of EvaluationSample objects.

        Returns:
            EvaluationReport with aggregated scores.
        """
        try:
            return self._evaluate_with_ragas(samples)
        except ImportError:
            logger.warning("RAGAS not installed. Falling back to heuristic evaluation.")
            return self._evaluate_heuristic(samples)

    def _evaluate_with_ragas(self, samples: List[EvaluationSample]) -> EvaluationReport:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
            answer_correctness,
        )
        from datasets import Dataset

        data = {
            "question": [s.question for s in samples],
            "answer": [s.answer for s in samples],
            "contexts": [s.contexts for s in samples],
        }
        has_ground_truth = all(s.ground_truth for s in samples)
        if has_ground_truth:
            data["ground_truth"] = [s.ground_truth for s in samples]

        dataset = Dataset.from_dict(data)
        metrics = [faithfulness, answer_relevancy, context_precision]
        if has_ground_truth:
            metrics += [context_recall, answer_correctness]

        result = evaluate(dataset, metrics=metrics)
        df = result.to_pandas()

        report = EvaluationReport(
            faithfulness=df["faithfulness"].mean() if "faithfulness" in df else 0.0,
            answer_relevancy=df["answer_relevancy"].mean() if "answer_relevancy" in df else 0.0,
            context_precision=df["context_precision"].mean() if "context_precision" in df else 0.0,
            context_recall=df["context_recall"].mean() if "context_recall" in df else 0.0,
            answer_correctness=df["answer_correctness"].mean() if "answer_correctness" in df else 0.0,
            num_samples=len(samples),
            raw_scores=df.to_dict(orient="records"),
        )
        logger.info(f"RAGAS evaluation complete. Avg score: {report.summary()['average_score']}")
        return report

    def _evaluate_heuristic(self, samples: List[EvaluationSample]) -> EvaluationReport:
        """Simple heuristic fallback without RAGAS."""
        faithfulness_scores = []
        relevancy_scores = []

        for sample in samples:
            # Heuristic faithfulness: fraction of answer words found in context
            context_text = " ".join(sample.contexts).lower()
            answer_words = set(sample.answer.lower().split())
            context_words = set(context_text.split())
            overlap = answer_words & context_words
            faithfulness_scores.append(len(overlap) / max(len(answer_words), 1))

            # Heuristic relevancy: query-answer word overlap
            question_words = set(sample.question.lower().split())
            relevancy_scores.append(len(answer_words & question_words) / max(len(question_words), 1))

        avg_faith = sum(faithfulness_scores) / max(len(faithfulness_scores), 1)
        avg_rel = sum(relevancy_scores) / max(len(relevancy_scores), 1)

        return EvaluationReport(
            faithfulness=avg_faith,
            answer_relevancy=avg_rel,
            num_samples=len(samples),
        )

    def save_report(self, report: EvaluationReport, path: str = "./data/eval_report.json"):
        import json
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(report.summary(), f, indent=2)
        logger.info(f"Evaluation report saved to: {path}")
