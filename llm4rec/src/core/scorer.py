"""Hybrid scoring module - combines multiple signals for final ranking."""
import logging
from typing import Any, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import settings

logger = logging.getLogger(__name__)


class ClickPredictor(nn.Module):
    """
    Neural network for click-through rate prediction.
    Takes user-video feature pairs and outputs probability.
    """

    def __init__(self, input_dimension: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dimension, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class HybridScorer:
    """
    Reranks candidates using learned click prediction model.
    Combines semantic similarity, tag relevance, and ML predictions.
    """

    def __init__(self):
        self._model = None
        self._tag_dim = None

    def load_model(self):
        """Load trained CTR prediction model."""
        if self._model is not None:
            return

        logger.info("Loading scoring model...")
        import faiss

        self._index = faiss.read_index(str(settings.VIDEO_FAISS_INDEX_FILE))

        from src.core.candidate_engine import get_candidate_engine
        engine = get_candidate_engine()
        encoder = engine.get_tag_encoder()
        self._tag_dim = len(encoder.classes_)

        input_dim = self._tag_dim * 2
        self._model = ClickPredictor(input_dim)
        self._model.load_state_dict(
            torch.load(settings.CTR_MODEL_FILE, map_location="cpu", weights_only=True)
        )
        self._model.eval()
        self._encoder = encoder

        logger.info("Scoring model loaded")

    def score(
        self,
        candidates: pd.DataFrame,
        query_tags: List[str]
    ) -> pd.DataFrame:
        """
        Compute hybrid scores for candidate videos.

        Args:
            candidates: Retrieved candidate DataFrame
            query_tags: User query keywords

        Returns:
            DataFrame with computed scores
        """
        if self._model is None:
            self.load_model()

        if candidates.empty:
            return candidates

        user_vector = self._encode_tags(query_tags)

        feature_matrix = []
        for _, row in candidates.iterrows():
            video_vector = self._encode_tags(row["tags"])
            combined = np.concatenate([user_vector, video_vector])
            feature_matrix.append(combined)

        features = torch.tensor(np.array(feature_matrix), dtype=torch.float32)

        with torch.no_grad():
            mlp_scores = self._model(features).squeeze().numpy()

        candidates["mlp_score"] = mlp_scores
        candidates["final_score"] = self._combine_signals(candidates)

        return candidates

    def _encode_tags(self, tags: List[str]) -> np.ndarray:
        """Convert tag list to binary feature vector."""
        vector = np.zeros(self._tag_dim)
        for tag in tags:
            if tag in self._encoder.classes_:
                idx = self._encoder.classes_.tolist().index(tag)
                vector[idx] = 1.0
        return vector

    def _combine_signals(self, candidates: pd.DataFrame) -> np.ndarray:
        """
        Fuse multiple scoring signals into unified score.
        Uses weighted combination strategy.
        """
        weights = {"semantic": 0.3, "tag": 0.2, "mlp": 0.5}

        semantic = candidates.get("semantic_score", pd.Series(0)).fillna(0).values
        tag = candidates.get("tag_score", pd.Series(0)).fillna(0).values
        mlp = candidates.get("mlp_score", pd.Series(0)).fillna(0).values

        semantic_norm = (semantic - semantic.min()) / (semantic.max() - semantic.min() + 1e-8)

        final = (
            weights["semantic"] * semantic_norm +
            weights["tag"] * tag +
            weights["mlp"] * mlp
        )

        return final


_scorer_instance = None


def get_scorer() -> HybridScorer:
    """Singleton accessor for hybrid scorer."""
    global _scorer_instance
    if _scorer_instance is None:
        _scorer_instance = HybridScorer()
    return _scorer_instance
