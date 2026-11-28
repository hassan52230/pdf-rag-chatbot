"""Chat with your PDF documents in the terminal.

Commands inside the chat:  reset  (forget the conversation)   exit  (quit)

Examples:
    python chat.py
    python chat.py --show-context
    python chat.py --question "How many vacation days do new employees get?"
"""

import argparse
import sys

from rag import Answer, build_chatbot


def print_answer(answer: Answer, show_context: bool) -> None:
    print(f"\nBot: {answer.text}\n")
    if not answer.sources:
        return
    print("Sources:")
    for i, src in enumerate(answer.sources, start=1):
        print(f"  [{i}] {src.source}, page {src.page} (similarity {src.score:.2f})")
        if show_context:
            snippet = src.text[:300].replace("\n", " ")
            print(f"      {snippet}{'...' if len(src.text) > 300 else ''}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask questions about your indexed PDF documents.")
    parser.add_argument("--question", "-q", help="Ask one question and exit.")
    parser.add_argument("--show-context", action="store_true", help="Print the retrieved text snippets.")
    args = parser.parse_args()

    try:
        bot = build_chatbot()
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if bot.store.count() == 0:
        print("The index is empty. Put PDFs in data/docs and run: python ingest.py", file=sys.stderr)
        return 1

    if args.question:
        print_answer(bot.ask(args.question), args.show_context)
        return 0

    print(f"PDF chatbot ready — {len(bot.store.list_sources())} document(s) indexed. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if question.lower() == "reset":
            bot.reset()
            print("Conversation cleared.\n")
            continue
        try:
            print_answer(bot.ask(question), args.show_context)
        except Exception as exc:  # keep the chat alive on API errors
            print(f"\nError: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
