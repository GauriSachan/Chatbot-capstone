"""
Local RAG engine.

Retrieval: TF-IDF + cosine similarity over chunks of local .txt files
(scikit-learn's TF-IDF has built-in stopword lists, so nothing is downloaded
at runtime - everything works fully offline after `pip install` once).

Generation: no LLM call. The "answer" is the most relevant retrieved chunk(s),
optionally combined with a pre-typed confidence prefix. This keeps the whole
pipeline 100% local with zero internet/API dependency.
"""

import os
import glob
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .responses import ResponseBank

# Below this similarity score, we treat retrieval as "no good match"
FALLBACK_THRESHOLD = 0.12
# Below this, but above FALLBACK_THRESHOLD, we hedge with a low-confidence prefix
HIGH_CONFIDENCE_THRESHOLD = 0.30


def chunk_text(text: str, source: str):
    """Split a document into paragraph-level chunks."""
    raw_chunks = re.split(r"\n\s*\n", text)
    chunks = []
    for c in raw_chunks:
        c = c.strip()
        if len(c) > 20:  # skip tiny/empty fragments
            chunks.append({"text": c, "source": source})
    return chunks


class RAGEngine:
    def __init__(self, data_dir="data", responses_path="pre_responses.json", top_k=3):
        self.data_dir = data_dir
        self.top_k = top_k
        self.responses = ResponseBank(responses_path)
        self.chunks = []
        self.vectorizer = None
        self.matrix = None
        self.reload_index()

    def reload_index(self):
        """Load all .txt files from data_dir and rebuild the TF-IDF index."""
        self.chunks = []
        for filepath in sorted(glob.glob(os.path.join(self.data_dir, "*.txt"))):
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            source = os.path.basename(filepath)
            self.chunks.extend(chunk_text(text, source))

        if not self.chunks:
            self.vectorizer = None
            self.matrix = None
            return

        texts = [c["text"] for c in self.chunks]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str):
        """Return top_k (chunk, score) pairs for a query."""
        if not self.chunks or self.vectorizer is None:
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        ranked = sims.argsort()[::-1][: self.top_k]
        return [(self.chunks[i], float(sims[i])) for i in ranked if sims[i] > 0]

    def answer(self, query: str) -> dict:
        """
        Main entry point. Returns a dict:
        {
          "text": <response string>,
          "type": "greeting" | "fallback" | "retrieved",
          "sources": [filenames used, if any]
        }
        """
        query = query.strip()
        if not query:
            return {"text": "Please type a question.", "type": "empty", "sources": []}

        # 1. Check pre-typed intents first (greetings, thanks, bye, etc.)
        intent = self.responses.match_intent(query)
        if intent:
            return {"text": self.responses.get_response(intent), "type": intent, "sources": []}

        # 2. Retrieve from local documents
        results = self.retrieve(query)
        if not results or results[0][1] < FALLBACK_THRESHOLD:
            return {"text": self.responses.get_fallback(), "type": "fallback", "sources": []}

        top_chunk, top_score = results[0]
        high = top_score >= HIGH_CONFIDENCE_THRESHOLD
        prefix = self.responses.get_confidence_prefix(high)

        # Combine top result(s) into an answer, avoiding duplicate sources spam
        seen_sources = []
        body_parts = []
        for chunk, score in results:
            if score < FALLBACK_THRESHOLD:
                continue
            body_parts.append(chunk["text"])
            if chunk["source"] not in seen_sources:
                seen_sources.append(chunk["source"])
            if len(body_parts) >= 2:  # keep answer focused, max 2 passages
                break

        body = "\n\n".join(body_parts)
        text = f"{prefix}\n\n{body}\n\n(Source: {', '.join(seen_sources)})"
        return {"text": text, "type": "retrieved", "sources": seen_sources}
