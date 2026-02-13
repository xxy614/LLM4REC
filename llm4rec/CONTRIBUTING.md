# Contributing to LLM4Rec

Thank you for your interest in contributing!

## How to Contribute

### Reporting Bugs
1. Check if the issue already exists
2. Create a new issue with detailed description
3. Include steps to reproduce and expected behavior

### Suggesting Features
1. Open a discussion issue
2. Describe the feature and its use case
3. Explain why this would be valuable

### Pull Requests
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes and add tests if applicable
4. Ensure code follows existing style conventions
5. Submit a pull request

### Development Setup

```bash
# Clone your fork
git clone https://github.com/your-username/LLM4REC.git
cd LLM4REC

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Install dev dependencies
pip install -r requirements-dev.txt  # if available
```

## Code Style

- Follow PEP 8
- Use type hints where applicable
- Add docstrings for public functions
- Keep functions focused and modular

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
