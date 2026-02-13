"""Inference pipeline - orchestrates the recommendation flow."""
import logging
from typing import Any, Dict, List

from src.core import (
    QueryParser,
    get_candidate_engine,
    get_scorer,
    get_cache,
    generate_cache_key,
)
from src.nlp.explainer import generate_rationale
from config import settings

logger = logging.getLogger(__name__)


class RecommendationPipeline:
    """
    Orchestrates the multi-stage recommendation pipeline.

    Flow: Query Parse → Candidate Retrieval → Hybrid Scoring → Explanation
    """

    def __init__(self):
        self._parser = QueryParser()
        self._candidate_engine = get_candidate_engine()
        self._scorer = get_scorer()
        self._cache = get_cache()

    def process(
        self,
        user_input: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Execute full recommendation pipeline.

        Args:
            user_input: Raw user query
            top_k: Number of results to return

        Returns:
            List of recommended items with metadata
        """
        parsed = self._parser.parse(user_input)

        cache_key = generate_cache_key(parsed.keywords, top_k)
        cached_result = self._cache.get(cache_key)
        if cached_result:
            logger.info("Returning cached results")
            return cached_result

        query_text = " ".join(parsed.keywords)

        candidates = self._candidate_engine.retrieve(
            query_text=query_text,
            query_tags=parsed.keywords,
            candidate_count=top_k * 2
        )

        scored = self._scorer.score(candidates, parsed.keywords)

        ranked = scored.sort_values("final_score", ascending=False).head(top_k)

        results = []
        for _, row in ranked.iterrows():
            rationale = generate_rationale(
                user_tags=parsed.keywords,
                video_tags=row["tags"],
                score=row["final_score"],
                title=row["title"]
            )

            results.append({
                "video_id": row["video_id"],
                "title": row["title"],
                "score": round(float(row["final_score"]), 4),
                "tags": row["tags"],
                "reason": rationale
            })

        self._cache.put(cache_key, results)
        return results


_pipeline_instance = None


def get_pipeline() -> RecommendationPipeline:
    """Get singleton pipeline instance."""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = RecommendationPipeline()
    return _pipeline_instance


def recommend_items(keywords: List[str], top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Public API for video recommendation.

    Args:
        keywords: List of interest keywords
        top_k: Number of recommendations

    Returns:
        Ranked video list with explanations
    """
    pipeline = get_pipeline()
    query = " ".join(keywords)
    return pipeline.process(query, top_k=top_k)
