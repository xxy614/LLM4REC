# LLM4Rec: LLM-Powered Video Recommendation System

A multi-stage, interpretable, and scalable video recommendation system demo that combines vector recall, deep ranking, LLM agent integration, and recommendation explanation generation.

## Overview

This project demonstrates a production-like recommendation system with:
- **Two-Stage Retrieval**: Vector-based recall (FAISS) + ML ranking (PyTorch MLP)
- **LLM Agent**: Conversational recommendation via LangChain + OpenAI Function Calling
- **Explanation Generation**: Personalized recommendation reasons using template matching + GPT fallback

## Architecture

```
LLM4Rec/
├── agents/              # LLM agent (LangChain)
│   └── recommender_agent.py
├── tools/               # Recommendation tools & explainers
│   ├── recommend_tool.py
│   └── rec_explainer.py
├── config/              # Configuration settings
│   └── settings.py
├── data/                # Dataset and embeddings
├── scripts/             # Training & data generation scripts
├── models/             # Trained model files
├── run_chat.py          # Main entry point
└── requirements.txt
```

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/xxy614/LLM4REC.git
cd LLM4REC
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Set Up Environment

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_api_key_here
OPENAI_API_BASE=https://api.openai.com/v1
```

Or export via environment variable:

```bash
export OPENAI_API_KEY=your_api_key_here
```

### 4. Run the Demo

```bash
python run_chat.py
```

### 5. Example Conversation

```
🧑 You: I want to watch funny cat videos

🤖 Assistant:
1. Funny Cat Compilation
   Match: 92%
   Reason: Your favorite keywords ['cat', 'funny'] are highly related to this video.
```

## Project Stages

| Stage | Module | Description |
|-------|--------|-------------|
| 1 | Data Preparation | Build mini YouTube8M dataset with user profiles |
| 2 | Recall System | SentenceTransformer + FAISS for candidate retrieval |
| 3 | Ranking System | MLP-based CTR prediction model |
| 4 | System Integration | Unified recommend_videos function |
| 5 | LLM Agent | LangChain + OpenAI Function Calling for conversation |
| 6 | Explanation | Template + GPT-based recommendation reasons |

## Tech Stack

- **Embedding**: sentence-transformers
- **Vector Search**: FAISS
- **Ranking Model**: PyTorch MLP
- **LLM Integration**: OpenAI API
- **Agent Framework**: LangChain
- **Explanation**: Template matching + GPT fallback

## Data Preparation (Optional)

If you need to regenerate the data:

```bash
# Generate video dataset
python scripts/mini_youtube8m_generator.py

# Generate user behavior data
python scripts/user_behavior_generator.py

# Build CTR training samples
python scripts/build_ctr_samples.py

# Train CTR model
python scripts/train_ctr.py
```

## Requirements

- Python 3.9+
- OpenAI API Key
- See requirements.txt for full dependencies

## License

MIT License

## Contributing

Contributions are welcome! Please open an issue or submit a PR.
