#!/usr/bin/env bash
# One-shot setup from a GitHub Codespace (works from a phone browser) or any
# Linux shell: signs the Colab CLI in, saves the sign-in as the COLAB_CLI_TOKEN
# secret, then removes every copy from this machine.
#
#   bin/phone-setup.sh
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="${COLAB_PROXY_REPO:-rickyegl/colab-proxy}"
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
venv="$HOME/colab-venv"

cleanup() {
  "$venv/bin/colab" logout >/dev/null 2>&1 || true
  rm -rf "$HOME/.local/share/python_keyring" "$HOME/.config/colab-cli"
  rm -f "$(dirname "$here")/SIGN-IN.md" "$(dirname "$here")/PASTE-CODE-HERE.txt"
  if [ -n "${GH_LOGGED_IN:-}" ]; then
    env -u GITHUB_TOKEN -u GH_TOKEN gh auth logout -h github.com >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [ ! -x "$venv/bin/colab" ]; then
  echo "Installing the Colab CLI (about a minute)..."
  python3 -m venv "$venv"
  "$venv/bin/pip" install -q --disable-pip-version-check "google-colab-cli==0.8.1" "keyrings.alt>=5"
fi
export PATH="$venv/bin:$PATH"

echo
echo "== Step 1 of 2: Colab sign-in"
"$venv/bin/python" -I "$here/phone_signin.py" "$(dirname "$here")" </dev/tty

echo
echo "== Step 2 of 2: save it as the COLAB_CLI_TOKEN secret"
if "$here/export-token.sh" | gh secret set COLAB_CLI_TOKEN --repo "$repo" 2>/dev/null; then
  :
else
  echo "GitHub needs you to approve this once. Copy the code it shows, open"
  echo "github.com/login/device, paste the code and approve."
  env -u GITHUB_TOKEN -u GH_TOKEN gh auth login -h github.com -p https -w -s repo </dev/tty
  GH_LOGGED_IN=1
  "$here/export-token.sh" | env -u GITHUB_TOKEN -u GH_TOKEN gh secret set COLAB_CLI_TOKEN --repo "$repo"
fi

echo
echo "Done: COLAB_CLI_TOKEN is saved, and the sign-in is removed from this codespace."
echo "You can delete the codespace now at github.com/codespaces."
