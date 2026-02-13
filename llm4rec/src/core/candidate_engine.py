"""Candidate retrieval engine using semantic search."""
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MultiLabelBinarizer

from config import settings

logger = logging.getLogger(__name__)


class CandidateEngine:
    """
    Retrieves candidate videos using semantic similarity.
    Combines embedding-based search with tag matching.
    """

    def __init__(self):
        self._video_corpus = None
        self._tag_encoder = None
        self._semantic_index = None
        self._embedding_model = None
        self._id_registry = None

    def initialize(self):
        """Load and index video corpus."""
        logger.info("Initializing candidate engine...")

        self._video_corpus = pd.read_csv(settings.VIDEO_DATA_FILE)
        self._video_corpus["tags"] = self._video_corpus["tags"].apply(eval)
        self._id_registry = self._video_corpus["video_id"].tolist()

        all_unique_tags = sorted({
            tag for tags in self._video_corpus["tags"] for tag in tags
        })
        self._tag_encoder = MultiLabelBinarizer(classes=all_unique_tags)
        self._tag_encoder.fit(self._video_corpus["tags"])

        self._embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
        embedding_matrix = np.load(settings.VIDEO_EMBEDDINGS_FILE)

        dimension = embedding_matrix.shape[1]
        self._semantic_index = faiss.IndexFlatIP(dimension)
        faiss.normalize_L2(embedding_matrix)
        self._semantic_index.add(embedding_matrix)

        logger.info(f"Indexed {len(self._id_registry)} videos")

    def retrieve(
        self,
        query_text: str,
        query_tags: List[str],
        candidate_count: int
    ) -> pd.DataFrame:
        """
        Fetch top candidates using hybrid retrieval.

        Args:
            query_text: Query string for semantic search
            query_tags: Extracted keywords for tag matching
            candidate_count: Number of candidates to retrieve

        Returns:
            DataFrame with candidate videos
        """
        if self._video_corpus is None:
            self.initialize()

        query_vector = self._embedding_model.encode([query_text])
        faiss.normalize_L2(query_vector)

        search_count = min(candidate_count * 3, len(self._id_registry))
        distances, indices = self._semantic_index.search(query_vector, search_count)

        candidate_ids = [self._id_registry[idx] for idx in indices[0]]
        candidates = self._video_corpus[
            self._video_corpus["video_id"].isin(candidate_ids)
        ].copy()

        if query_tags:
            tag_scores = self._compute_tag_affinity(candidates, query_tags)
            candidates["tag_score"] = tag_scores
        else:
            candidates["tag_score"] = 0.0

        candidates["semantic_score"] = distances[0][:len(candidates)]
        candidates = candidates.reset_index(drop=True)

        return candidates

    def _compute_tag_affinity(
        self,
        candidates: pd.DataFrame,
        query_tags: List[str]
    ) -> np.ndarray:
        """Calculate tag-based relevance scores."""
        scores = np.zeros(len(candidates))
        query_set = set(query_tags)

        for idx, row in enumerate(candidates["tags"]):
            video_set = set(row)
            intersection = query_set & video_set
            if intersection:
                scores[idx] = len(intersection) / len(query_set)

        return scores

    def get_tag_encoder(self) -> MultiLabelBinarizer:
        """Expose tag encoder for external use."""
        if self._tag_encoder is None:
            self.initialize()
        return self._tag_encoder


_engine_instance = None


def get_candidate_engine() -> CandidateEngine:
    """Singleton accessor for candidate engine."""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = CandidateEngine()
    return _engine_instance
