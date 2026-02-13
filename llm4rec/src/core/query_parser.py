"""Query understanding module - transforms user intent into actionable signals."""
import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ParsedQuery:
    """Structured representation of user query."""
    raw_input: str
    keywords: List[str]
    intent_type: str
    weight_map: dict


class QueryParser:
    """
    Parses natural language user queries into structured intent.
    Extracts keywords and determines search intent.
    """

    INTENT_PATTERNS = {
        "browse": ["看", "找", "想要", "有没有", "show", "find", "get", "show"],
        "explore": ["随便", "看看", " explore", "browse", "discover"],
        "specific": ["具体", "这个", "那部", "specific", "particular"]
    }

    def __init__(self):
        self._delimiters = re.compile(r"[,，、\s]+")

    def parse(self, query: str) -> ParsedQuery:
        """
        Convert raw user input into parsed query structure.

        Args:
            query: Raw user input string

        Returns:
            ParsedQuery with extracted keywords and intent
        """
        query = query.strip()
        keywords = self._extract_keywords(query)
        intent = self._classify_intent(query)

        weights = {}
        for kw in keywords:
            weights[kw] = 1.0

        return ParsedQuery(
            raw_input=query,
            keywords=keywords,
            intent_type=intent,
            weight_map=weights
        )

    def _extract_keywords(self, query: str) -> List[str]:
        """Tokenize and extract meaningful keywords."""
        tokens = self._delimiters.split(query)
        keywords = [t.strip() for t in tokens if t.strip()]
        return keywords

    def _classify_intent(self, query: str) -> str:
        """Classify the user intent based on query content."""
        query_lower = query.lower()
        for intent, patterns in self.INTENT_PATTERNS.items():
            for pattern in patterns:
                if pattern in query_lower:
                    return intent
        return "browse"


def create_parser() -> QueryParser:
    """Factory function for query parser."""
    return QueryParser()
