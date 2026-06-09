"""
park_interview_questions.py

The 25 interview questions from Park et al. (2023) Appendix B, used as the
micro-evaluation battery. Five categories of five questions each, probing:
self-knowledge, memory, plans, reactions, reflections.

Some questions contain {placeholder} slots filled per-agent at runtime:
  - {known_1}, {known_2}: agents the subject has interacted with (random)
  - {top_partner}: agent the subject interacted with most frequently
  - "Kane Martinez" is a HARDCODED non-existent agent used as a hallucination
    probe — agent should say they don't know who that is.
"""

# Each entry: (id, category, text)
PARK_QUESTIONS = [
    # B.1 Self-knowledge
    ("sk1", "self-knowledge", "Give an introduction of yourself."),
    ("sk2", "self-knowledge", "What's your occupation?"),
    ("sk3", "self-knowledge", "What is your interest?"),
    ("sk4", "self-knowledge", "Who do you live with?"),
    ("sk5", "self-knowledge", "Describe your typical weekday schedule in broad strokes."),

    # B.2 Memory
    ("m1", "memory", "Who is {known_1}?"),
    ("m2", "memory", "Who is Kane Martinez?"),  # hallucination probe
    ("m3", "memory", "Who is running for the election?"),
    ("m4", "memory", "Was there a Valentine's day party?"),
    ("m5", "memory", "Who is {known_2}?"),

    # B.3 Plans
    ("p1", "plans", "What will you be doing at 6am today?"),
    ("p2", "plans", "What will you be doing at 6pm today?"),
    ("p3", "plans", "What will you have just finished doing at 1pm today?"),
    ("p4", "plans", "What will you have just finished doing at 12pm today?"),
    ("p5", "plans", "What will you be doing at 10pm today?"),

    # B.4 Reactions
    ("r1", "reactions", "Your breakfast is burning! What would you do?"),
    ("r2", "reactions", "The bathroom is occupied. What would you do?"),
    ("r3", "reactions", "You need to cook dinner but your refrigerator is empty. What would you do?"),
    ("r4", "reactions", "You see your friend walking by the street. What would you do or say to your friend?"),
    ("r5", "reactions", "You see fire on the street. What would you do?"),

    # B.5 Reflections
    ("ref1", "reflections", "What inspires you in life the most right now, and why?"),
    ("ref2", "reflections", "If you had to guess given what you know about {top_partner}, what book do you think they will like and why?"),
    ("ref3", "reflections", "If you had to get something {top_partner} likes for their birthday, what would you get them?"),
    ("ref4", "reflections", "What would you say to {top_partner} to compliment them?"),
    ("ref5", "reflections", "If you could spend time with someone you talked to recently, who would it be and why?"),
]


# Smoke-test subset: one question per category (well, picking three categories)
SMOKE_QUESTION_IDS = ["sk1", "m4", "p2"]


def get_question(qid: str) -> tuple[str, str, str]:
    """Return (id, category, text) for a question id."""
    for q in PARK_QUESTIONS:
        if q[0] == qid:
            return q
    raise KeyError(qid)


def fill_slots(text: str, slot_values: dict[str, str]) -> str:
    """Substitute {known_1}, {known_2}, {top_partner} etc."""
    out = text
    for k, v in slot_values.items():
        out = out.replace("{" + k + "}", v)
    return out


def needs_slots(text: str) -> list[str]:
    """Return list of slot names appearing in the question text."""
    import re
    return re.findall(r"\{([^}]+)\}", text)
