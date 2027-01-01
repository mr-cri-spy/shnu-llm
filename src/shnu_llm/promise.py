"""Glaive "promise" turns (EXP-036 amendment, from the EXP-035 miss analysis).

About 1,000 glaive training chats end right after a first assistant turn like "Sure, let me calculate that for
you." with no call after it. Trained on them, the model promises and stops (101 of EXP-035's 189 held-out call
misses), and the same shape in the val split puts promises into the "no call" test set (70 of its 79 misses).
"""
from __future__ import annotations

import re

from . import toolcall as TC

PREAMBLE = re.compile(r"\b(let me|let's|i'll|i will|i can help|i'd be happy|i would be happy|one moment|"
                      r"just a moment|give me a (moment|second)|allow me|sure|of course|certainly|absolutely)\b",
                      re.I)
ASK = re.compile(r"\?\s*$|\?\s|could you (please )?(provide|tell|give|share)|please (provide|tell|give|share)|"
                 r"can you (please )?(provide|tell|give|share)|i need (the|some|more|your)|what is the|which ",
                 re.I)


def is_promise(text: str) -> bool:
    """A short reply that says it will act, asks nothing and makes no call."""
    return (not TC.is_call(text) and len(text) < 160 and bool(PREAMBLE.search(text))
            and not ASK.search(text))


def promise_end(messages) -> bool:
    """True when the first assistant turn is a promise and nothing follows it."""
    k = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), None)
    return k is not None and k == len(messages) - 1 and is_promise(messages[k]["content"])
