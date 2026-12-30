"""Small shared helpers."""
import ipaddress
import re
from urllib.parse import urlparse


def is_local_url(url: str) -> bool:
    """True for loopback/private hosts (the project's local-first stance).

    Public DNS names and public IPs are treated as remote — TLS there keeps
    the default verification. Hostnames are not resolved; an unresolvable,
    empty or public name defaults to the safe side.
    """
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private


def slugify(name: str) -> str:
    """'RF Circuit Design (2nd ed)!' -> 'rf-circuit-design-2nd-ed'"""
    name = name.lower()
    name = re.sub(r"[^a-z0-9]+", "-", name)
    return name.strip("-")
