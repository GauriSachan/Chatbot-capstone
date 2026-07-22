"""
Local RAG Chatbot - Command Line Interface
Run: python cli.py
Type 'exit' or 'quit' to stop.
"""

from chatbot.engine import RAGEngine


def main():
    print("=" * 60)
    print(" Local RAG Chatbot (offline, no internet required)")
    print(" Type 'exit' to quit.")
    print("=" * 60)

    engine = RAGEngine(data_dir="data", responses_path="pre_responses.json")

    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if query.lower() in ("exit", "quit"):
            print("Bot: Goodbye!")
            break

        result = engine.answer(query)
        print(f"Bot: {result['text']}")


if __name__ == "__main__":
    main()
