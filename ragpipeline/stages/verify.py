"""Verify pass: proofread a transcript with the local LLM, fix, re-verify.

Speech-to-text mishears context (broken words, implausible numbers and
names). One proofread pass asks the local llama-server for suspected
mishearings as JSON corrections; fixes are applied in order and the text
is re-proofed while it still has corrections, at most `max_passes` times.
A malformed or absent payload is a clean pass — verification never sinks
the ingest.
"""

SYSTEM = (
    "You proofread speech-to-text transcripts. Return JSON of the form "
    '{"corrections": [{"wrong": "<misheard fragment>", '
    '"right": "<corrected fragment>"}]}. List only fragments that are '
    "clearly wrong in context (broken words, implausible numbers or "
    "names); return an empty corrections list when the text reads clean."
)


def _corrections(payload):
    """Normalise a chat_json payload to a list of usable corrections."""
    if isinstance(payload, dict):
        raw = payload.get("corrections")
    elif isinstance(payload, list):
        raw = payload
    else:
        raw = None
    return [c for c in (raw or [])
            if isinstance(c, dict) and c.get("wrong") and c.get("right")]


def verify_transcript(text: str, llm, max_passes: int = 2) -> tuple[str, int]:
    """Proofread `text` through `llm`; return (final_text, total_fixes).

    At most `max_passes` proofread passes; stops early on a clean pass.
    An LLM error or malformed payload ends verification with whatever
    fixes were applied so far — never an exception out of the stage.
    """
    fixes_total = 0
    for _ in range(max_passes):
        try:
            payload = llm.chat_json(SYSTEM, text)
        except Exception:
            return text, fixes_total
        corrections = _corrections(payload)
        if not corrections:
            return text, fixes_total
        for c in corrections:
            if c["wrong"] in text:
                text = text.replace(c["wrong"], c["right"], 1)
                fixes_total += 1
    return text, fixes_total
