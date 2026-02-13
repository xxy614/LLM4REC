"""LLM-powered recommendation agent using LangChain."""
import logging
import os
from typing import Any, List

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, initialize_agent
from langchain.agents.agent_types import AgentType
from langchain.tools import StructuredTool
from langchain_openai import ChatOpenAI

from config import settings

load_dotenv()

logger = logging.getLogger(__name__)

_llm_instance = None
_agent_instance = None


def _parse_user_input(user_input: str) -> List[str]:
    """Parse user input into keyword tags."""
    tags = user_input.replace("，", ",").replace("、", ",").replace(" ", ",").split(",")
    return [t.strip() for t in tags if t.strip()]


def _recommend_wrapper(user_input: str) -> str:
    """Wrapper function for the recommendation tool."""
    tags = _parse_user_input(user_input)
    logger.info(f"Extracted tags: {tags}")
    
    from tools.recommend_tool import recommend_videos
    results = recommend_videos(tags)
    
    if not results:
        return "抱歉，没有找到符合您兴趣的视频。"
    
    output = "为您推荐以下视频：\n\n"
    for i, video in enumerate(results, 1):
        output += f"{i}. {video['title']}\n"
        output += f"   匹配度: {video['score']:.2%}\n"
        output += f"   推荐理由: {video['reason']}\n\n"
    
    return output


def get_llm() -> ChatOpenAI:
    """Get or create LLM instance."""
    global _llm_instance
    if _llm_instance is None:
        api_key = os.getenv("OPENAI_API_KEY")
        api_base = os.getenv("OPENAI_API_BASE", settings.OPENAI_API_BASE)
        
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found. Please set it in .env file or environment variable."
            )
        
        _llm_instance = ChatOpenAI(
            model=settings.LLM_MODEL_NAME,
            temperature=settings.LLM_TEMPERATURE,
            openai_api_key=api_key,
            openai_api_base=api_base
        )
    return _llm_instance


def get_recommender_agent() -> AgentExecutor:
    """Get the recommendation agent with tools."""
    global _agent_instance
    if _agent_instance is None:
        llm = get_llm()
        
        tools = [
            StructuredTool.from_function(
                func=_recommend_wrapper,
                name="VideoRecommender",
                description=(
                    "推荐视频工具。当用户表达想看某种类型的视频时，使用此工具。"
                    "输入是用户的自然语言描述，例如：'我想看猫猫搞笑视频'。"
                    "输出是推荐的视频列表，包含标题、匹配度和推荐理由。"
                )
            )
        ]
        
        _agent_instance = initialize_agent(
            tools=tools,
            llm=llm,
            agent=AgentType.OPENAI_FUNCTIONS,
            verbose=False,
            handle_parsing_errors=True
        )
    
    return _agent_instance


if __name__ == "__main__":
    from langchain_core.messages import HumanMessage
    
    print("Testing LLM connection...")
    try:
        llm = get_llm()
        response = llm.invoke([HumanMessage(content="你好，请介绍一下自己")])
        print(f"LLM Response: {response.content}")
    except Exception as e:
        print(f"Error: {e}")
