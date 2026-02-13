"""Natural language generation for recommendation explanations."""
import logging
import os
from typing import List

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from config import settings

logger = logging.getLogger(__name__)

_llm_handle = None


def _get_language_model() -> ChatOpenAI:
    """Initialize and cache LLM instance."""
    global _llm_handle
    if _llm_handle is None:
        api_key = os.getenv("OPENAI_API_KEY")
        api_base = os.getenv("OPENAI_API_BASE", settings.OPENAI_API_BASE)

        _llm_handle = ChatOpenAI(
            temperature=0.7,
            model=settings.LLM_MODEL_NAME,
            openai_api_key=api_key,
            openai_api_base=api_base
        )
    return _llm_handle


def generate_rationale(
    user_tags: List[str],
    video_tags: List[str],
    score: float,
    title: str
) -> str:
    """
    Generate human-readable rationale for recommendation.

    Args:
        user_tags: User's interest keywords
        video_tags: Video's content tags
        score: Predicted relevance score
        title: Video title

    Returns:
        Natural language explanation
    """
    shared_terms = list(set(user_tags) & set(video_tags))

    if shared_terms:
        confidence = "high" if len(shared_terms) >= 2 else "moderate"
        return (
            f"Based on your interest in {shared_terms}, this video about "
            f"\"{title}\" is a {confidence} match for you."
        )

    try:
        llm = _get_language_model()
        prompt = (
            f"User interests: {', '.join(user_tags)}\n"
            f"Video title: {title}\n"
            f"Video tags: {', '.join(video_tags)}\n\n"
            f"Generate a brief, natural recommendation reason (1-2 sentences):"
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content.strip()
    except Exception as e:
        logger.warning(f"LLM generation failed: {e}")
        return f"This video \"{title}\" aligns with your viewing preferences."
