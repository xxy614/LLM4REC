from setuptools import setup, find_packages

setup(
    name="llm4rec",
    version="1.0.0",
    description="LLM-Powered Video Recommendation System",
    author="LLM4Rec Team",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch",
        "faiss-cpu",
        "sentence-transformers",
        "pandas",
        "numpy",
        "scikit-learn",
        "langchain>=0.1.0",
        "langchain-community>=0.0.11",
        "openai>=1.0.0",
        "python-dotenv",
        "tqdm",
    ],
    extras_require={
        "dev": [
            "pytest",
            "black",
            "flake8",
            "mypy",
        ]
    },
    entry_points={
        "console_scripts": [
            "llm4rec=run_chat:main",
        ],
    },
)
