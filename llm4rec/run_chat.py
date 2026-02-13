"""Main entry point for LLM4Rec conversational recommendation system."""
import argparse
import logging
import sys

from agents.recommender_agent import get_recommender_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Run the conversational recommendation system."""
    parser = argparse.ArgumentParser(description="LLM4Rec - Conversational Video Recommender")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose mode")
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    print("=" * 50)
    print("🎬 Welcome to LLM4Rec")
    print("   AI-Powered Video Recommendation System")
    print("=" * 50)
    print("\nEnter your interests in natural language.")
    print("Type 'exit', 'quit', or 'q' to end the session.\n")

    try:
        agent = get_recommender_agent()
    except ValueError as e:
        print(f"❌ Configuration Error: {e}")
        print("\nPlease set OPENAI_API_KEY in your environment or .env file.")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Failed to initialize agent: {e}")
        sys.exit(1)

    while True:
        try:
            user_input = input("🧑 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Session ended.")
            break

        if not user_input:
            continue

        if user_input.lower() in ["exit", "quit", "q", "退出"]:
            print("👋 Thank you for using LLM4Rec. Goodbye!")
            break

        try:
            response = agent.invoke({"input": user_input})
            print(f"\n🤖 Assistant:\n{response['output']}\n")
        except Exception as e:
            logger.error(f"Error during inference: {e}")
            print(f"❌ Sorry, something went wrong: {e}\n")


if __name__ == "__main__":
    main()
