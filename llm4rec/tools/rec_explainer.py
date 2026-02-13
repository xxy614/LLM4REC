"""Recommendation explanation generator."""
import logging
import os
from typing import List

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from config import settings

logger = logging.getLogger(__name__)

_llm_instance = None


def get_llm() -> ChatOpenAI:
    """Get or create LLM instance for explanations."""
    global _llm_instance
    if _llm_instance is None:
        api_key = os.getenv("OPENAI_API_KEY")
        api_base = os.getenv("OPENAI_API_BASE", settings.OPENAI_API_BASE)
        
        _llm_instance = ChatOpenAI(
            temperature=0.7,
            model=settings.LLM_MODEL_NAME,
            openai_api_key=api_key,
            openai_api_base=api_base
        )
    return _llm_instance


def generate_explanation(
    user_tags: List[str],
    video_tags: List[str],
    score: float,
    title: str
) -> str:
    """
    Generate explanation for a video recommendation.

    Args:
        user_tags: User's interest tags
        video_tags: Video's content tags
        score: Predicted CTR score
        title: Video title

    Returns:
        Human-readable explanation for the recommendation
    """
    matched = list(set(user_tags) & set(video_tags))
    if matched:
        return f"您喜欢的关键词 {matched} 与该视频「{title}」的主题高度相关，因此推荐给您。"

    prompt = (
        f"用户兴趣标签：{', '.join(user_tags)}\n"
        f"推荐视频标题：{title}\n"
        f"视频标签：{', '.join(video_tags)}\n"
        f"请为推荐结果生成一句自然语言理由："
    )
    
    try:
        llm = get_llm()
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content
    except Exception as e:
        logger.warning(f"GPT explanation generation failed: {e}")
        return f"该视频「{title}」与您的兴趣相似，因此推荐给您。"
