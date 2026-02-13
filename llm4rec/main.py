"""Main entry point for conversational video recommendation."""
import argparse
import logging
import sys

from src.agent import get_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
log = logging.getLogger(__name__)


def main():
    """Launch interactive recommendation session."""
    parser = argparse.ArgumentParser(
        description="Video Recommender - Conversational AI System"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging"
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    banner = """
╔═══════════════════════════════════════════════════════╗
║         Video Recommendation System v1.0             ║
║                                                       ║
║   Conversational AI meets Intelligent Discovery      ║
╚═══════════════════════════════════════════════════════╝
"""
    print(banner)
    print("Share what you'd like to watch. Enter 'quit' to exit.\n")

    try:
        agent = get_agent()
    except ValueError as e:
        print(f"⚠ Configuration Error: {e}")
        print("\nPlease set OPENAI_API_KEY in .env file or environment.")
        sys.exit(1)
    except Exception as e:
        log.error(f"Initialization failed: {e}")
        print(f"⚠ Failed to start: {e}")
        sys.exit(1)

    while True:
        try:
            user_input = input("👤 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Session ended.")
            break

        if not user_input:
            continue

        if user_input.lower() in ["quit", "exit", "q", "退出"]:
            print("Thanks for trying the system. Goodbye!")
            break

        try:
            response = agent.invoke({"input": user_input})
            print(f"\n🤖 Assistant:\n{response['output']}\n")
        except Exception as e:
            log.error(f"Processing error: {e}")
            print(f"⚠ Something went wrong: {e}\n")


if __name__ == "__main__":
    main()
