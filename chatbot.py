"""Command-line RAG chatbot entry point."""

from pathlib import Path

import config
from document_store import DocumentStore
from embeddings import EmbeddingService
from history import ConversationHistory
from openrouter_client import OpenRouterClient


def print_help() -> None:
    print("""
Commands:
  /upload <path>  Upload a PDF or TXT document
  /clear          Clear conversation history
  /help           Show this help
  /quit           Exit the chatbot

Anything else is sent to the AI. Uploaded documents are used automatically.
""")


def build_prompt(question: str, matches: list[dict]) -> list[dict]:
    messages = [{
        "role": "system",
        "content": (
            "You are a helpful, accurate assistant. "
            "Use conversation history for facts the user has stated, and use uploaded "
            "document excerpts only for questions that ask about an uploaded document or cite it. "
            "For ordinary general-knowledge questions, give a clear, accurate answer from your knowledge. "
            "For document-specific questions, answer only from relevant excerpts and cite the source filename. "
            "Do not claim that a document contains a fact unless the supplied excerpt supports it. "
            "If a document does not contain an answer, say exactly that rather than inventing details."
        ),
    }]

    if history.messages:
        messages.append({
            "role": "system",
            "content": "Conversation history:\n" + "\n".join(
                f"{item['role']}: {item['content']}" for item in history.messages
            ),
        })

    relevant_matches = [
        item for item in matches
        if item["distance"] <= getattr(config, "RETRIEVAL_DISTANCE_THRESHOLD", 0.55)
    ]

    if relevant_matches:
        context = "\n\n".join(
            f"Source: {item['source']}\n{item['text']}" for item in relevant_matches
        )
        messages.append({
            "role": "system",
            "content": f"Relevant uploaded document context:\n{context}",
        })

    messages.append({"role": "user", "content": question})
    return messages


def upload_file(raw_path: str) -> None:
    path = Path(raw_path.strip()).expanduser()
    if not path.is_absolute():
        path = config.BASE_DIR / path

    if path.suffix.lower() not in {".pdf", ".txt"}:
        print("Error: Only PDF and TXT files are supported.")
        return

    try:
        copied = config.UPLOAD_DIR / path.name
        if path.resolve() != copied.resolve():
            copied.write_bytes(path.read_bytes())
        count = store.add_document(copied, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        print(f"Uploaded '{path.name}' — indexed {count} text chunks.")
    except Exception as error:
        print(f"Upload error: {error}")


def main() -> None:
    print("Python RAG Chatbot")
    print("Loading embedding model; this may take a moment...")

    try:
        client = OpenRouterClient(config.OPENROUTER_API_KEY, config.OPENROUTER_MODEL)
        embeddings = EmbeddingService(config.EMBEDDING_MODEL)
        global store
        store = DocumentStore(config.CHROMA_DIR, embeddings)
        global history
        history = ConversationHistory(config.HISTORY_DIR)
    except Exception as error:
        print(f"Startup error: {error}")
        print("Check .env and requirements.txt, then start the chatbot again.")
        return

    print_help()

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"/quit", "exit", "quit"}:
            print("Goodbye!")
            break

        if user_input.lower() == "/help":
            print_help()
            continue

        if user_input.lower() == "/clear":
            history.clear()
            print("Conversation history cleared.")
            continue

        if user_input.lower().startswith("/upload"):
            raw_path = user_input[len("/upload") :].strip()
            if not raw_path:
                print("Usage: /upload <path-to-file.pdf-or-txt>")
            else:
                upload_file(raw_path)
            continue

        try:
            matches = store.search(user_input, config.TOP_K)
            messages = build_prompt(user_input, matches)
            answer = client.chat(messages)
            print(f"\nBot: {answer}")

            history.add_exchange(user_input, answer)
        except Exception as error:
            print(f"Chat error: {error}")


if __name__ == "__main__":
    main()
