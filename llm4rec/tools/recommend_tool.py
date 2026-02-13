"""Video recommendation tool with recall and ranking capabilities."""
import logging
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MultiLabelBinarizer

from config import settings
from tools.rec_explainer import generate_explanation

logger = logging.getLogger(__name__)


class CTRMLP(nn.Module):
    """Click-Through Rate prediction MLP model."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class RecommenderSystem:
    """Multi-stage video recommendation system with recall and ranking."""

    def __init__(self):
        self._video_df = None
        self._mlb = None
        self._embedding_model = None
        self._faiss_index = None
        self._video_id_map = None
        self._ctr_model = None

    def _lazy_load(self):
        """Lazy load all required resources."""
        if self._video_df is None:
            logger.info("Loading video data...")
            self._video_df = pd.read_csv(settings.VIDEO_DATA_FILE)
            self._video_df["tags"] = self._video_df["tags"].apply(eval)
            self._video_id_map = self._video_df["video_id"].tolist()

            all_tags = sorted(set(tag for tags in self._video_df["tags"] for tag in tags))
            self._mlb = MultiLabelBinarizer(classes=all_tags)
            self._mlb.fit(self._video_df["tags"])

        if self._embedding_model is None:
            logger.info("Loading embedding model...")
            self._embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
            embeddings = np.load(settings.VIDEO_EMBEDDINGS_FILE)
            self._faiss_index = settings.VIDEO_FAISS_INDEX_FILE

        if self._ctr_model is None:
            logger.info("Loading CTR model...")
            import faiss
            index = faiss.read_index(str(self._faiss_index))
            self._faiss_index = index

            input_dim = len(self._mlb.classes_) * 2
            self._ctr_model = CTRMLP(input_dim)
            self._ctr_model.load_state_dict(
                torch.load(settings.CTR_MODEL_FILE, map_location=torch.device("cpu"), weights_only=True)
            )
            self._ctr_model.eval()

    def _binarize_tags(self, tag_list: list[str]) -> list[int]:
        """Convert tags to binary vector."""
        vec = [0] * len(self._mlb.classes_)
        for tag in tag_list:
            if tag in self._mlb.classes_:
                vec[self._mlb.classes_.tolist().index(tag)] = 1
        return vec

    def recommend(self, user_tags: list[str], top_k: int = 5) -> list[dict[str, Any]]:
        """
        Recommend videos based on user interest tags.

        Args:
            user_tags: List of user interest keywords
            top_k: Number of videos to recommend

        Returns:
            List of recommended videos with scores and explanations
        """
        if not user_tags:
            return []

        self._lazy_load()

        user_vec = self._binarize_tags(user_tags)
        query_text = " ".join(user_tags)
        query_vec = self._embedding_model.encode([query_text])

        D, I = self._faiss_index.search(query_vec, top_k * 2)

        candidate_ids = [self._video_id_map[idx] for idx in I[0]]
        candidate_df = self._video_df[self._video_df["video_id"].isin(candidate_ids)].reset_index(drop=True)

        video_vecs = [self._binarize_tags(tags) for tags in candidate_df["tags"]]
        X_pred = np.array([user_vec + v for v in video_vecs])
        X_pred_tensor = torch.tensor(X_pred, dtype=torch.float32)

        with torch.no_grad():
            scores = self._ctr_model(X_pred_tensor).squeeze().numpy()

        candidate_df["score"] = scores
        sorted_df = candidate_df.sort_values(by="score", ascending=False).head(top_k)

        results = []
        for _, row in sorted_df.iterrows():
            explanation = generate_explanation(
                user_tags=user_tags,
                video_tags=row["tags"],
                score=row["score"],
                title=row["title"]
            )

            results.append({
                "video_id": row["video_id"],
                "title": row["title"],
                "score": round(float(row["score"]), 4),
                "tags": row["tags"],
                "reason": explanation
            })

        return results


_recommender_instance = None


def get_recommender() -> RecommenderSystem:
    """Get singleton recommender instance."""
    global _recommender_instance
    if _recommender_instance is None:
        _recommender_instance = RecommenderSystem()
    return _recommender_instance


def recommend_videos(user_tags: list[str], top_k: int = 5) -> list[dict[str, Any]]:
    """
    Main recommendation function for LLM agent.

    Args:
        user_tags: List of user interest keywords
        top_k: Number of videos to recommend

    Returns:
        List of recommended videos with explanations
    """
    recommender = get_recommender()
    return recommender.recommend(user_tags, top_k=top_k)
