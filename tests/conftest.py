import os
import sys
from pathlib import Path

# keep Prefect's state inside the repo and off the network during tests
os.environ.setdefault("PREFECT_HOME", str(Path(__file__).parent.parent / ".prefect"))
os.environ.setdefault("PREFECT.analytics.enabled", "false")
os.environ.setdefault("PREFECT_API_URL", "")

# this machine's SSL_CERT_FILE points at a missing Anaconda cacert.pem,
# which breaks httpx/prefect imports; fall back to certifi's bundle
_cert = os.environ.get("SSL_CERT_FILE", "")
if not ( _cert and Path(_cert).exists()):
    import certifi
    os.environ["SSL_CERT_FILE"] = certifi.where()
