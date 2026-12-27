"""Small shared helpers."""
import re


def slugify(name: str) -> str:
    """'RF Circuit Design (2nd ed)!' -> 'rf-circuit-design-2nd-ed'"""
    name = name.lower()
    name = re.sub(r"[^a-z0-9]+", "-", name)
    return name.strip("-")
