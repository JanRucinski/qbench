"""Prompt construction (chat messages) and robust parsing of the model's answer.

The same messages are sent to every backend; each backend applies the model's own
chat template (transformers ``apply_chat_template`` / GGUF-embedded template in
llama.cpp), so prompt formatting differences between backends are minimised.
"""

from __future__ import annotations

import re
import unicodedata

from qbench.data import Example

SYSTEM_PROMPT = (
    "Jesteś precyzyjnym systemem klasyfikacji tekstów w języku polskim. "
    "Odpowiadasz wyłącznie jedną etykietą z podanej listy, bez żadnych wyjaśnień."
)


def user_message(instruction: str, labels: list[str], text: str) -> str:
    return (
        f"{instruction.strip()}\n"
        f"Dozwolone etykiety: {', '.join(labels)}.\n\n"
        f"Tekst:\n\"\"\"\n{text}\n\"\"\"\n\n"
        f"Odpowiedz jednym słowem - etykietą."
    )


def build_messages(instruction: str, labels: list[str], text: str,
                   shots: list[Example] = (), shot_max_chars: int | None = None) -> list[dict]:
    from qbench.data import truncate

    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s in shots:
        msgs.append({"role": "user", "content": user_message(instruction, labels, truncate(s.text, shot_max_chars))})
        msgs.append({"role": "assistant", "content": labels[s.label]})
    msgs.append({"role": "user", "content": user_message(instruction, labels, text)})
    return msgs


def merge_system(messages: list[dict]) -> list[dict]:
    """Fallback for chat templates that reject the system role."""
    if not messages or messages[0]["role"] != "system":
        return messages
    sys_text, rest = messages[0]["content"], [dict(m) for m in messages[1:]]
    rest[0]["content"] = f"{sys_text}\n\n{rest[0]['content']}"
    return rest


# --- answer parsing -------------------------------------------------------------

_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.S | re.I)
_NON_WORD = re.compile(r"[^\w\s-]", re.U)


def fold(s: str) -> str:
    """Lower-case and strip Polish diacritics (ł is not decomposed by NFKD)."""
    s = s.lower().replace("ł", "l")
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def parse_label(output: str, labels: list[str]) -> int | None:
    """Map raw model output to a label index, or None if no label can be found.

    Strategy: exact match of the whole (normalised) answer, otherwise the label that
    occurs earliest as a whole word (ties -> longer label). Unparseable outputs are
    counted as errors and reported separately as ``invalid_rate``.
    """
    text = _NON_WORD.sub(" ", fold(_THINK.sub(" ", output)))
    text = " ".join(text.split())
    norm = [fold(lab) for lab in labels]
    for i, lab in enumerate(norm):
        if text == lab:
            return i
    best = None
    for i, lab in enumerate(norm):
        m = re.search(rf"(?<![\w-]){re.escape(lab)}(?![\w-])", text)
        if m:
            key = (m.start(), -len(lab))
            if best is None or key < best[0]:
                best = (key, i)
    return best[1] if best else None
