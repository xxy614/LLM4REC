"""Inference module for running the recommendation system."""
from src.inference.pipeline import (
    RecommendationPipeline,
    get_pipeline,
    recommend_items,
)

__all__ = [
    "RecommendationPipeline",
    "get_pipeline",
    "recommend_items",
]
