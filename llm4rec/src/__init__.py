"""LLM4Rec - Video Recommendation System with LLM Agents."""
from src.inference import recommend_items
from src.core import QueryParser, CandidateEngine, HybridScorer

__version__ = "1.0.0"

__all__ = [
    "recommend_items",
    "QueryParser",
    "CandidateEngine",
    "HybridScorer",
]
