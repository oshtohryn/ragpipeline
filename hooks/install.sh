#!/bin/sh
# Install repo hooks into .git/hooks (idempotent).
set -e
ROOT="$(git rev-parse --show-toplevel)"
cp "$ROOT/hooks/pre-commit" "$ROOT/.git/hooks/pre-commit"
chmod +x "$ROOT/.git/hooks/pre-commit"
echo "installed pre-commit hook -> .git/hooks/pre-commit"