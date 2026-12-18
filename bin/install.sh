#!/usr/bin/env bash
# Installs a pinned Colab CLI in a venv and points it at a file keyring.
set -euo pipefail
if ! "$HOME/colab-venv/bin/colab" version >/dev/null 2>&1; then
  rm -rf "$HOME/colab-venv"
  python3 -m venv "$HOME/colab-venv"
  "$HOME/colab-venv/bin/pip" install -q --disable-pip-version-check \
    "google-colab-cli==0.8.1" "keyrings.alt>=5"
fi
echo "$HOME/colab-venv/bin" >> "$GITHUB_PATH"
# A file keyring in this runner's home directory; the runner is thrown away
# after the job.
echo "PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring" >> "$GITHUB_ENV"
# No update checks against PyPI on every command.
mkdir -p "$HOME/.config/colab-cli"
printf '{"enable_update_check": false}\n' > "$HOME/.config/colab-cli/settings.json"
chmod 600 "$HOME/.config/colab-cli/settings.json"
# colab ssh needs a local key; this one lives and dies with the runner.
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
[ -f "$HOME/.ssh/id_ed25519" ] || ssh-keygen -q -t ed25519 -N '' -f "$HOME/.ssh/id_ed25519"
"$HOME/colab-venv/bin/colab" version
