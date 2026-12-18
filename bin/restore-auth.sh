#!/usr/bin/env bash
# Puts the Colab CLI sign-in from the COLAB_CLI_TOKEN secret into the
# runner's file keyring, where `colab` looks for it. Never prints the value.
set -euo pipefail
if [ -z "${COLAB_CLI_TOKEN:-}" ]; then
  echo "::warning::The COLAB_CLI_TOKEN secret is not set, so colab commands that need a sign-in will fail. See README.md."
  echo "COLAB_PROXY_AUTH=missing" >> "$GITHUB_ENV"
  exit 0
fi
"$HOME/colab-venv/bin/python" -I - <<'PY'
import json, os, sys
import keyring

raw = os.environ["COLAB_CLI_TOKEN"].strip()
try:
    data = json.loads(raw)
except ValueError:
    sys.exit("COLAB_CLI_TOKEN is not the JSON the Colab CLI keeps in its keyring. See README.md.")
if not data.get("refresh_token"):
    sys.exit("COLAB_CLI_TOKEN has no refresh_token. See README.md.")
# Hide the parts of the secret too, not only the whole string.
for key in ("token", "refresh_token", "id_token"):
    value = data.get(key)
    if isinstance(value, str) and value:
        print(f"::add-mask::{value}")
keyring.set_password("google-colab-cli", "oauth_token", raw)
print("Colab sign-in restored from the secret.")
PY
echo "COLAB_PROXY_AUTH=ok" >> "$GITHUB_ENV"
