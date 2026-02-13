"""Configuration settings for LLM4Rec."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

VIDEO_DATA_FILE = DATA_DIR / "mini_youtube8m.csv"
VIDEO_EMBEDDINGS_FILE = DATA_DIR / "video_embeddings.npy"
VIDEO_FAISS_INDEX_FILE = DATA_DIR / "video_embeddings.faiss"
CTR_SAMPLES_FILE = DATA_DIR / "train_ctr_samples.csv"
CTR_MODEL_FILE = MODELS_DIR / "ctr_mlp_model.pt"

DEFAULT_TOP_K = 5
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "gpt-3.5-turbo"
LLM_TEMPERATURE = 0

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
