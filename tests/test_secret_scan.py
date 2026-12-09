"""Tests for scripts/secret_scan.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import secret_scan  # noqa: E402


def _scan(line):
    """Run all patterns against one line; return finding labels."""
    out = []
    for pat, label in secret_scan.PATTERNS:
        for m in pat.finditer(line):
            if not secret_scan.ALLOWLIST.search(m.group(0)):
                out.append(label)
    return out


def test_detects_hardcoded_credential():
    assert _scan("""api_key = "sk-abc123XYZ987functional654""")


def test_detects_key_format():
    assert _scan("key: ghp_aBcDeFgHiJkLmNoPqRsT")


def test_detects_personal_path():
    assert _scan(r"log written to C:/Users/dev/project/run.log")


def test_detects_anaconda_path():
    assert _scan(r"falling back to C:\Users\x\anaconda3\ssl\cacert.pem")


def test_allows_placeholder():
    assert _scan('api_key="not-needed"') == []
    assert _scan("api_key = 'your-api-key-here'") == []
    assert _scan("password: <INSERT>") == []


def test_allows_plain_word_skips():
    # regression: 'sk' prefix must not match inside ordinary words
    assert _scan("test_skips_completed_stage checkpoint") == []
    assert _scan("def test_resume_skips_completed_stage(tmp_path):") == []


def test_scan_file_finds_and_cleans(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text('token = "ghp_aBcDeFgHiJkLmNoPqRsTuV"\n', encoding="utf-8")
    findings = secret_scan.scan_file(bad)
    assert len(findings) == 1
    good = tmp_path / "good.py"
    good.write_text('token = "not-needed"\n', encoding="utf-8")
    assert secret_scan.scan_file(good) == []
