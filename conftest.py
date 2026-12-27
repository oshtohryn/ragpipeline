"""Root conftest: repo-root importability regardless of pytest invocation.

`python -m pytest` puts the cwd on sys.path, but a bare `pytest` console
script does not — tests/fetchers_helpers.py is imported as
`tests.fetchers_helpers`, which needs the root. One line of insurance so
CI (and any contributor) never hits an import-path surprise.
"""
import sys
from pathlib import Path

# append, never insert(0): the repo's ragstore/ directory would otherwise
# shadow the editable-installed src-layout package as a namespace.
_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.append(_ROOT)
