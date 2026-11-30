"""Answer questions using only the retrieved PDF chunks (Retrieval-Augmented Generation)."""

from dataclasses import dataclass
from typing import Dict, List

from .vector_store import SearchResult, VectorStore

NOT_FOUND = "I couldn't find this in the documents."

SYSTEM_PROMPT = f"""You are a helpful assistant that answers questions about internal company documents.

Rules:
- Answer ONLY with information from the numbered context excerpts in the user's message.
- Cite the excerpts you used inline, like [1] or [2][3].
- If the excerpts don't contain the answer, reply exactly: "{NOT_FOUND}" and do not guess.
- Write in plain, simple language. Explain jargon. Prefer short paragraphs or bullet points.
- If excerpts disagree, say so and cite both."""

REWRITE_PROMPT = """Rewrite the user's latest question as a single standalone question that can be
understood without the conversation. Keep names, numbers and terms exactly. Return only the question."""


@dataclass
class Answer:
    text: str
    sources: List[SearchResult]
    search_query: str  # the (possibly rewritten) query used for retrieval


def format_context(results: List[SearchResult]) -> str:
    return "\n\n".join(
        f"[{i}] (source: {r.source}, page {r.page})\n{r.text}" for i, r in enumerate(results, start=1)
    )


class RAGChatbot:
    def __init__(
        self,
        store: VectorStore,
        client,
        model: str = "gpt-4o-mini",
        top_k: int = 5,
        temperature: float = 0.0,
        history_turns: int = 3,
        rewrite_followups: bool = True,
        min_score: float = 0.0,
    ):
        self.store = store
        self.client = client
        self.model = model
        self.top_k = top_k
        self.temperature = temperature
        self.history_turns = history_turns
        self.rewrite_followups = rewrite_followups
        self.min_score = min_score
        self.history: List[Dict[str, str]] = []  # plain Q&A turns, without context

    def _chat(self, messages: List[Dict[str, str]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature
        )
        return (response.choices[0].message.content or "").strip()

    def _recent_history(self) -> List[Dict[str, str]]:
        return self.history[-2 * self.history_turns :] if self.history_turns > 0 else []

    def _search_query(self, question: str) -> str:
        """Turn a follow-up like "and for part-time staff?" into a self-contained question."""
        history = self._recent_history()
        if not (self.rewrite_followups and history):
            return question
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in history)
        rewritten = self._chat(
            [
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": f"Conversation:\n{transcript}\n\nLatest question: {question}"},
            ]
        )
        return rewritten or question

    def ask(self, question: str) -> Answer:
        question = question.strip()
        query = self._search_query(question)
        results = self.store.search(query, self.top_k)
        if not results:
            return Answer("No documents are indexed yet. Add PDFs and run ingestion first.", [], query)

        # Weak matches make the LLM guess; with nothing relevant, answer directly and skip the API call.
        results = [r for r in results if r.score >= self.min_score]
        if not results:
            self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": NOT_FOUND}]
            return Answer(text=NOT_FOUND, sources=[], search_query=query)

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += self._recent_history()
        messages.append(
            {"role": "user", "content": f"Context excerpts:\n\n{format_context(results)}\n\nQuestion: {question}"}
        )
        text = self._chat(messages)

        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
        return Answer(text=text, sources=results, search_query=query)

    def reset(self) -> None:
        self.history = []
