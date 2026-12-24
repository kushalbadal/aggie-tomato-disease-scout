"""
Intent parser — rule-based command understanding for Aggie.

Design choice: We do NOT use an LLM for v1. A robot only needs to understand
~10 commands; keyword matching handles 90% of cases with zero latency,
zero cost, zero internet dependency, and zero hallucinations.

When you outgrow this (e.g., you want Aggie to answer "how many diseased
plants did you find last week?"), swap parse_intent() to call a small LLM.
"""
from typing import Tuple


# --------------------------------------------------------------------------
# Intent definitions - keywords that trigger each intent.
# Order matters: more specific intents should come first.
# --------------------------------------------------------------------------
INTENT_KEYWORDS = {
    # User wants Aggie to acknowledge presence
    "wake": [
        "hey aggie", "hi aggie", "hello aggie", "wake up aggie",
        "aggie are you there", "aggie wake up",
    ],
    # User wants summary/report
    "report": [
        "report", "summary", "what did you find", "what have you found",
        "results", "how many", "tell me what",
    ],
    # User wants Aggie to start patrolling
    "patrol_start": [
        "start patrol", "begin patrol", "patrol", "go scan", "start scan",
        "scan the field", "scan tomato", "scan the row", "start scanning",
        "begin scanning", "scout the field", "go", "start",
    ],
    # User wants Aggie to stop
    "stop": [
        "stop", "halt", "pause", "wait", "cancel", "abort",
    ],
    # User wants to scan a specific plant
    "scan_plant": [
        "scan this plant", "scan that plant", "scan plant", "examine this",
        "examine that", "look at this", "look at that", "check this",
    ],
    # User wants Aggie to come back
    "return": [
        "come back", "return", "come here", "back to me", "go back",
    ],
    # User says hello casually
    "greeting": [
        "hello", "hi", "hey", "good morning", "good afternoon",
    ],
    # User says thanks
    "thanks": [
        "thanks", "thank you", "good job", "nice work", "well done", "good boy",
    ],
}


# --------------------------------------------------------------------------
# Canned responses - what Aggie says back for each intent.
# Multiple variants make her feel less robotic.
# --------------------------------------------------------------------------
RESPONSES = {
    "wake":          ["I'm here, what do you need?", "Yes, I'm listening.", "Ready to help."],
    "report":        ["Here's what I've found so far.", "Pulling up the latest report.", "On it."],
    "patrol_start":  ["Starting patrol now.", "On it. Beginning scan.", "Scanning the row."],
    "stop":          ["Stopping.", "Halted.", "Standing by."],
    "scan_plant":    ["Scanning this plant now.", "Taking a closer look.", "On it."],
    "return":        ["Coming back to you.", "On my way.", "Returning now."],
    "greeting":      ["Hi there!", "Hello!", "Hey, what's up?"],
    "thanks":        ["Anytime.", "Glad I could help.", "Happy to scout."],
    "unknown":       [
        "I didn't catch that. Try 'patrol', 'stop', or 'report'.",
        "Sorry, I don't understand. I can patrol, stop, scan, or report.",
        "Hmm, can you rephrase? I'm best with simple commands.",
    ],
}


def parse_intent(text: str) -> Tuple[str, float]:
    """
    Parse user text and return (intent_name, confidence).
    Confidence is just keyword-match strength (0.0-1.0).
    Returns ('unknown', 0.0) if nothing matches.
    """
    if not text:
        return ("unknown", 0.0)
    text_lower = text.lower().strip()

    best_intent = "unknown"
    best_score = 0.0

    for intent, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                # Longer keyword match = higher confidence
                score = len(kw) / max(len(text_lower), len(kw))
                if score > best_score:
                    best_score = score
                    best_intent = intent

    return (best_intent, best_score)


def get_response(intent: str, context: dict = None) -> str:
    """
    Get a response for an intent. Uses context (e.g. recent detections)
    to customize the report response.
    """
    import random
    if intent == "report" and context:
        # Build a real report from detection counts
        n_pests = context.get("pests", 0)
        n_disease = context.get("disease", 0)
        n_weeds = context.get("weeds", 0)
        n_healthy = context.get("healthy", 0)
        total = n_pests + n_disease + n_weeds + n_healthy
        if total == 0:
            return "I haven't found anything yet. Tell me to start a patrol."
        parts = []
        if n_healthy: parts.append(f"{n_healthy} healthy")
        if n_disease: parts.append(f"{n_disease} diseased")
        if n_weeds:   parts.append(f"{n_weeds} weed patch{'es' if n_weeds > 1 else ''}")
        if n_pests:   parts.append(f"{n_pests} pest cluster{'s' if n_pests > 1 else ''}")
        return f"Out of {total} plants scanned: " + ", ".join(parts) + "."

    options = RESPONSES.get(intent, RESPONSES["unknown"])
    return random.choice(options)


# Quick self-test when run directly
if __name__ == "__main__":
    tests = [
        "Hey Aggie",
        "Start patrol of the tomato row",
        "How many pests did you find?",
        "Stop now",
        "Thanks buddy",
        "What's the weather like?",  # unknown
    ]
    for t in tests:
        intent, score = parse_intent(t)
        response = get_response(intent, {"pests": 1, "disease": 1, "weeds": 2, "healthy": 8})
        print(f"  '{t}'\n    → intent={intent} (score={score:.2f})\n    → reply: '{response}'\n")
