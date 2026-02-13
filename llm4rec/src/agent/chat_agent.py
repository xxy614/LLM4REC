"""Chat agent for conversational recommendations."""
import logging
import os
import re
from typing import Any, List

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, initialize_agent
from langchain.agents.agent_types import AgentType
from langchain.tools import StructuredTool
from langchain_openai import ChatOpenAI

from config import settings
from src.inference import get_pipeline

load_dotenv()

logger = logging.getLogger(__name__)

_tokenizer = re.compile(r"[,，、\s]+")
_agent_singleton = None
_llm_singleton = None


def _extract_keywords(user_text: str) -> List[str]:
    """Tokenize user input into search keywords."""
    tokens = _tokenizer.split(user_text)
    return [t.strip() for t in tokens if t.strip()]


def _handle_recommendation(user_message: str) -> str:
    """
    Process recommendation request through the pipeline.

    Args:
        user_message: Natural language user input

    Returns:
        Formatted recommendation response
    """
    keywords = _extract_keywords(user_message)
    logger.info(f"Extracted keywords: {keywords}")

    pipeline = get_pipeline()
    results = pipeline.process(user_message, top_k=5)

    if not results:
        return "I couldn't find any videos matching your interests. Try different keywords?"

    response = "Here are my recommendations for you:\n\n"
    for i, item in enumerate(results, 1):
        match_pct = item["score"] * 100
        response += f"{i}. {item['title']}\n"
        response += f"   Relevance: {match_pct:.0f}%\n"
        response += f"   Why: {item['reason']}\n\n"

    return response


def get_language_model() -> ChatOpenAI:
    """Get or create LLM instance."""
    global _llm_singleton
    if _llm_singleton is None:
        api_key = os.getenv("OPENAI_API_KEY")
        api_base = os.getenv("OPENAI_API_BASE", settings.OPENAI_API_BASE)

        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not configured. Set it in .env or environment."
            )

        _llm_singleton = ChatOpenAI(
            model=settings.LLM_MODEL_NAME,
            temperature=settings.LLM_TEMPERATURE,
            openai_api_key=api_key,
            openai_api_base=api_base
        )
    return _llm_singleton


def create_agent() -> AgentExecutor:
    """
    Build conversational agent with video recommendation capability.

    Returns:
        Configured LangChain agent executor
    """
    llm = get_language_model()

    tools = [
        StructuredTool.from_function(
            func=_handle_recommendation,
            name="VideoRecommender",
            description=(
                "Recommends videos based on user interests. "
                "Use when users want to discover or find videos to watch. "
                "Input: natural language describing video preferences. "
                "Output: list of recommended videos with relevance scores and reasons."
            )
        )
    ]

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.OPENAI_FUNCTIONS,
        verbose=False,
        handle_parsing_errors=True
    )

    return agent


def get_agent() -> AgentExecutor:
    """Get singleton agent instance."""
    global _agent_singleton
    if _agent_singleton is None:
        _agent_singleton = create_agent()
    return _agent_singleton


if __name__ == "__main__":
    from langchain_core.messages import HumanMessage

    print("Testing LLM connection...")
    try:
        llm = get_language_model()
        result = llm.invoke([HumanMessage(content="Hello!")])
        print(f"LLM Response: {result.content}")
    except Exception as e:
        print(f"Error: {e}")
