"""
Handles pre-typed (canned) responses: greetings, thanks, goodbye, identity,
capabilities, and fallback messages. Fully offline - just JSON + string matching.
"""

import json
import random
import re


class ResponseBank:
    def __init__(self, path="pre_responses.json"):
        with open(path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

    def match_intent(self, query: str):
        """Return an intent name if the query matches a pre-typed intent, else None."""
        q = query.lower().strip()
        for intent, content in self.data.items():
            if intent in ("fallback", "low_confidence_prefix", "high_confidence_prefix"):
                continue
            patterns = content.get("patterns", [])
            for p in patterns:
                # word-boundary match so "hi" doesn't match "history"
                if re.search(rf"\b{re.escape(p)}\b", q):
                    return intent
        return None

    def get_response(self, intent: str) -> str:
        return random.choice(self.data[intent]["responses"])

    def get_fallback(self) -> str:
        return random.choice(self.data["fallback"]["responses"])

    def get_confidence_prefix(self, high: bool) -> str:
        key = "high_confidence_prefix" if high else "low_confidence_prefix"
        return random.choice(self.data[key])
