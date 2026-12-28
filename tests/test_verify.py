"""Verify pass: LLM proofread -> apply fixes -> re-verify."""
import json

from ragpipeline.stages.verify import verify_transcript


class FakeLLM:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    def chat_json(self, system, user, max_tokens=300):
        self.calls.append(user)
        return self.payloads.pop(0) if self.payloads else {}


def test_verify_applies_fixes_then_reverifies_clean():
    llm = FakeLLM([{"corrections": [{"wrong": "their", "right": "there"}]},
                   {"corrections": []}])
    text, fixes = verify_transcript("use their mic", llm)
    assert text == "use there mic"
    assert fixes == 1
    assert len(llm.calls) == 2


def test_verify_stops_after_two_fix_passes():
    llm = FakeLLM([{"corrections": [{"wrong": "a", "right": "b"}]}] * 5)
    text, fixes = verify_transcript("a", llm)
    assert len(llm.calls) == 2
    assert fixes <= 2


def test_verify_malformed_payload_is_clean_pass():
    llm = FakeLLM(["not json at all"])
    text, fixes = verify_transcript("use their mic", llm)
    assert text == "use their mic"
    assert fixes == 0
