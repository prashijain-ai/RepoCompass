"""RepoCompass: hybrid-retrieval chat over a GitHub repository."""

import os
import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
