"""Fixed question banks for the prototype.

Kept small and curated on purpose (the proposal scopes this down): a handful of
classic questions per modality. Later steps add the LeetCode MCP (coding) and
web search (system design) to ground evaluation; here they're just prompts.
"""

CODING = [
    {
        "id": "two-sum",
        "title": "Two Sum",
        "difficulty": "Easy",
        "prompt": (
            "Given an array of integers `nums` and an integer `target`, return the "
            "indices of the two numbers that add up to `target`. Assume exactly one "
            "solution, and you may not use the same element twice."
        ),
    },
    {
        "id": "valid-parentheses",
        "title": "Valid Parentheses",
        "difficulty": "Easy",
        "prompt": (
            "Given a string `s` containing just the characters '()[]{}', determine if "
            "the input string is valid — brackets must be closed by the same type and "
            "in the correct order."
        ),
    },
    {
        "id": "merge-intervals",
        "title": "Merge Intervals",
        "difficulty": "Medium",
        "prompt": (
            "Given an array of intervals where intervals[i] = [start, end], merge all "
            "overlapping intervals and return an array of the non-overlapping intervals "
            "that cover all the input intervals."
        ),
    },
]

SYSTEM_DESIGN = [
    {
        "id": "url-shortener",
        "title": "Design a URL Shortener",
        "difficulty": "Medium",
        "prompt": (
            "Design a URL shortening service like TinyURL: shorten long URLs and "
            "redirect short links to the original. Discuss the API, key generation, "
            "storage, read/write scale, and collision handling."
        ),
    },
    {
        "id": "rate-limiter",
        "title": "Design a Rate Limiter",
        "difficulty": "Medium",
        "prompt": (
            "Design a rate limiter for a public API gateway. Discuss algorithm choice "
            "(token bucket, sliding window), where it runs, how limits are stored, and "
            "how it stays consistent across a distributed fleet."
        ),
    },
    {
        "id": "news-feed",
        "title": "Design a News Feed",
        "difficulty": "Hard",
        "prompt": (
            "Design a social news feed (e.g. a Twitter-style home timeline). Discuss "
            "fan-out on write vs. read, storage, ranking, and the trade-offs for "
            "celebrity accounts with millions of followers."
        ),
    },
]

# Keyed by the modality label used in the setup screen.
BANKS = {
    "coding": CODING,
    "system design": SYSTEM_DESIGN,
}
