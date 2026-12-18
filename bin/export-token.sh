#!/usr/bin/env bash
# Run on YOUR OWN computer, after signing the Colab CLI in there.
# Writes the CLI's saved sign-in to a pipe, for `gh secret set` or a clipboard.
# Refuses to print it on the screen.
#
#   bin/export-token.sh | gh secret set COLAB_CLI_TOKEN --repo rickyegl/colab-proxy
set -euo pipefail
if [ -t 1 ]; then
  echo "Pipe this into 'gh secret set' or your clipboard; it won't print the sign-in on screen." >&2
  exit 2
fi
colab_bin="$(command -v colab || true)"
[ -n "$colab_bin" ] || { echo "colab is not installed; see README.md step 1" >&2; exit 1; }
py="$(head -n 1 "$colab_bin" | sed 's/^#!//')"
case "$py" in */env\ *|"") py="python3" ;; esac
exec "$py" -I -c '
import json, sys
import keyring
raw = keyring.get_password("google-colab-cli", "oauth_token")
if not raw:
    sys.exit("No Colab sign-in found here. Run `colab sessions` and sign in first (README.md step 2).")
if not json.loads(raw).get("refresh_token"):
    sys.exit("The saved sign-in has no refresh token; run `colab logout`, then `colab sessions` again.")
sys.stdout.write(raw)
'
