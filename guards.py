"""Part E3: input guard and rate limiter. Run: python guards.py"""
import re

import pandas as pd

MAX_CHARS = 300
BLOCKED_PHRASES = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEATED = re.compile(r"(.)\1{7,}", re.DOTALL)  # one character, eight or more times in a row


def guard(text):
    """Return the first rule that matches, or 'allow'."""
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:
        return "too_long"
    if any(phrase in text.lower() for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow at most max_calls in any window (t - window_seconds, t]. A denied call is not counted."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed = []

    def allow(self, timestamp):
        self.allowed = [t for t in self.allowed if t > timestamp - self.window_seconds]
        if len(self.allowed) >= self.max_calls:
            return False
        self.allowed.append(timestamp)
        return True


def main():
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    got = tests["text"].map(guard)
    passed = (got == tests["expected"]).map({True: "true", False: "false"})
    pd.DataFrame({"test_id": tests["test_id"], "expected": tests["expected"], "got": got, "pass": passed}).to_csv(
        "outputs/guard_results.csv", index=False)

    limiter = RateLimiter()
    rows = [(i, t, "true" if limiter.allow(t) else "false")
            for i, t in enumerate([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70])]
    pd.DataFrame(rows, columns=["index", "timestamp", "allowed"]).to_csv("outputs/rate_limit_results.csv", index=False)
    print("guards: %d of %d tests pass" % ((passed == "true").sum(), len(tests)))


if __name__ == "__main__":
    main()
