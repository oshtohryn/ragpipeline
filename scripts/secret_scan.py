"""Secret & sensitive-path scanner.

Scans tracked files for API keys, tokens, passwords, and personal
filesystem paths (usernames, home directories). Designed to run as a
pre-commit hook or standalone:

    python scripts/secret_scan.py            # scan git-tracked files
    python scripts/secret_scan.py --all      # scan everything not ignored

Exit code 1 on findings, 0 when clean.
"""
import re
import subprocess
import sys
from pathlib import Path

# binary / lock / venv noise we never scan
SKIP_EXT = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".gguf",
            ".lance", ".so", ".dll", ".pyd", ".exe", ".zip", ".gz",
            ".whl", ".tar", ".log"}  # logs are gitignored local artifacts
SKIP_DIRS = {".venv", ".git", "node_modules", "__pycache__", "data",
             ".prefect", ".pytest_cache", ".serena", ".superpowers"}

# the scanner's own source and its test fixtures contain pattern strings
# and synthetic "secrets" by design — never flag those
SKIP_FILES = {"scripts/secret_scan.py", "tests/test_secret_scan.py",
              # archify-generated artifact: carries renderer tokens
              # that look like keys but are not secrets
              "docs/architecture-diagram.html"}

PATTERNS = [
    # explicit key-ish assignments with a real-looking value
    (re.compile(r"""(?i)(api[_-]?key|secret|passwd|password|access[_-]?token)"""
                r"""\s*[:=]\s*['"]([A-Za-z0-9_\-/+]{16,})['"]"""),
     "possible hardcoded credential"),
    # common key formats (word-boundary guarded: must not match inside
    # ordinary words like 'skips_completed_stage')
    (re.compile(r"""(?ix)
        (?<![A-Za-z0-9_])
        (?:sk|xoxb|ghp|github_pat|AKIA|AIza)[A-Za-z0-9_\-]{16,}
    """), "known API-key format"),
    # personal filesystem paths
    (re.compile(r"""[A-Za-z]:[\\/](?:Users|home)[\\/][A-Za-z0-9_.\-]+[\\/]"""),
     "personal home-dir path"),
    (re.compile(r"""(?i)(anaconda3|AppData\\/(?:Roaming|Local))"""),
     "personal toolchain path"),
]

# values that are obviously placeholders, not secrets
ALLOWLIST = re.compile(
    r"""(?i)not[-_]?needed|your[-_]?(api[-_]?)?key|xxx|placeholder|example|
    changeme|dummy|fake|test|none|null|<.*>|\{\{.*\}\}|\$\{.*\}""", re.VERBOSE)


def iter_files(scan_all: bool):
    root = Path(__file__).resolve().parent.parent
    if scan_all:
        for p in root.rglob("*"):
            rel = p.relative_to(root).as_posix()
            if (p.is_file() and p.suffix.lower() not in SKIP_EXT
                    and rel not in SKIP_FILES
                    and not any(part in SKIP_DIRS
                                for part in p.parts)):
                yield p
    else:
        out = subprocess.run(["git", "ls-files"], cwd=root,
                             capture_output=True, text=True)
        for rel in out.stdout.splitlines():
            p = root / rel
            if (p.is_file() and p.suffix.lower() not in SKIP_EXT
                    and rel not in SKIP_FILES
                    and not any(part in SKIP_DIRS
                                for part in p.parts)):
                yield p


def scan_file(path: Path):
    findings = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return findings
    for i, line in enumerate(text.splitlines(), 1):
        for pat, label in PATTERNS:
            for m in pat.finditer(line):
                value = m.group(0)
                if ALLOWLIST.search(value):
                    continue
                findings.append((path, i, label, value[:60]))
    return findings


def main(argv=None):
    scan_all = "--all" in (argv or sys.argv[1:])
    findings = []
    for f in iter_files(scan_all):
        findings.extend(scan_file(f))
    if findings:
        print(f"secret_scan: {len(findings)} finding(s):")
        for path, lineno, label, value in findings:
            print(f"  {path}:{lineno}: {label}: {value}")
        return 1
    print("secret_scan: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
