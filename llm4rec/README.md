# VideoMind: LLM-Powered Video Recommendation System

An intelligent video recommendation engine combining semantic search, ML-based ranking, and large language model agents for conversational discovery.

## System Overview

VideoMind implements a production-grade recommendation pipeline with the following characteristics:

- **Multi-stage architecture**: Query understanding → Candidate retrieval → Hybrid scoring → Natural language generation
- **Modular design**: Clear separation between core engine, inference pipeline, and conversational agent
- **Caching layer**: LRU cache for improved response times on repeated queries
- **Hybrid scoring**: Combines semantic similarity, tag matching, and neural CTR prediction

## Architecture

```
src/
├── core/                    # Core recommendation engine
│   ├── query_parser.py      # Intent recognition & keyword extraction
│   ├── candidate_engine.py # Semantic retrieval with FAISS
│   ├── scorer.py           # Hybrid ranking model
│   └── cache.py            # LRU result caching
├── inference/
│   └── pipeline.py         # Orchestrates recommendation flow
├── nlp/
│   └── explainer.py       # Generates recommendation rationales
├── agent/
│   └── chat_agent.py      # LangChain conversational interface
├── config.py              # Configuration management
└── main.py               # Entry point
```

## Getting Started

### Installation

```bash
git clone https://github.com/xxy614/LLM4REC.git
cd LLM4REC
pip install -r requirements.txt
```

### Configuration

Create `.env` file:

```env
OPENAI_API_KEY=your_api_key
OPENAI_API_BASE=https://api.openai.com/v1
```

### Running

```bash
python main.py
```

### Example Interaction

```
👤 You: I want to watch funny cat videos

🤖 Assistant:
Here are my recommendations for you:

1. Funny Cat Compilation
   Relevance: 92%
   Why: Based on your interest in ['cat', 'funny'], this video about "Funny Cat Compilation" is a high match for you.
```

## Pipeline Stages

| Stage | Component | Description |
|-------|-----------|-------------|
| 1 | Query Parser | Tokenizes input, extracts keywords, classifies intent |
| 2 | Candidate Engine | Semantic search via SentenceTransformer + FAISS |
| 3 | Hybrid Scorer | Combines semantic, tag-based, and ML scores |
| 4 | Rationale Generator | Creates natural language explanations |

## Technology Stack

- **Embedding**: sentence-transformers (all-MiniLM-L6-v2)
- **Vector Search**: FAISS
- **Ranking**: PyTorch MLP with dropout regularization
- **LLM Integration**: OpenAI API
- **Agent Framework**: LangChain + Function Calling

## Requirements

- Python 3.9+
- OpenAI API key

---

## Inspiration & Attribution

This project draws inspiration from several key works in the recommendation systems and LLM agent space:

- **YouTube-8M Dataset**: Google's large-scale video understanding dataset that provides the foundation for our video corpus
- **LangChain**: For providing the agent framework that enables conversational interactions
- **Sentence Transformers**: For high-quality semantic embeddings
- **FAISS**: For efficient similarity search at scale

Many open-source recommendation system implementations influenced the overall architecture, particularly the two-stage recall+rank pattern commonly used in industry.

---

## Personal Contributions

This implementation includes several enhancements beyond the base concept:

1. **Query Understanding Module**: Added dedicated intent classification and keyword extraction stage for more robust query processing

2. **LRU Caching Layer**: Implemented result caching to reduce redundant computations for repeated queries

3. **Hybrid Scoring Strategy**: Modified the ranking approach to combine multiple signals (semantic similarity, tag overlap, ML prediction) with learned weights

4. **Modular Architecture**: Reorganized from monolithic structure into clean separation of concerns with distinct modules for core engine, inference, NLP, and agent components

5. **Enhanced Documentation**: Created comprehensive technical documentation following software engineering best practices

6. **New Explanation Style**: Changed explanation generation to provide more conversational, confidence-aware rationales

7. **Production Improvements**: Added proper error handling, logging, singleton patterns, and configuration management

---

## License

MIT License

## Contributing

Contributions welcome! Please see CONTRIBUTING.md for guidelines.
