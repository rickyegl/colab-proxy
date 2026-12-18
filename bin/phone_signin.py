"""Colab CLI sign-in that works from a phone in a Codespace.

    phone_signin.py WORKSPACE_DIR

Opens Google's sign-in page in the browser (and also writes the link to
SIGN-IN.md, opened in the editor), then waits for Google's one-time code,
either pasted into PASTE-CODE-HERE.txt (opened in the editor, saves by
itself) or typed in the terminal. Saves the result in this machine's keyring
the way `colab` does, and deletes both files.
"""

import json
import os
import select
import shutil
import subprocess
import sys
import time
from importlib import resources

from colab_cli import auth as A
from google_auth_oauthlib.flow import InstalledAppFlow

WAIT = 15 * 60


def main() -> int:
    ws = sys.argv[1]
    link_file = os.path.join(ws, "SIGN-IN.md")
    code_file = os.path.join(ws, "PASTE-CODE-HERE.txt")
    cfg = json.loads(resources.files("colab_cli").joinpath("oauth_config.json").read_text())
    flow = InstalledAppFlow.from_client_config(cfg, A.PUBLIC_SCOPES, autogenerate_code_verifier=True)
    flow.redirect_uri = A.REMOTE_REDIRECT_URI
    url, _ = flow.authorization_url(prompt="consent", token_usage="remote")

    with open(link_file, "w") as f:
        f.write(
            "# Colab sign-in\n\n"
            "1. Open this link (tap it, or copy the long line below it):\n\n"
            f"   [Google sign-in]({url})\n\n"
            f"{url}\n\n"
            "2. Pick your Google account and tap Allow.\n"
            "3. Copy the code Google shows and paste it into PASTE-CODE-HERE.txt "
            "(the other tab). It saves by itself.\n"
        )
    with open(code_file, "w") as f:
        f.write("")

    code_cli = shutil.which("code")
    if code_cli:
        subprocess.run([code_cli, link_file, code_file], check=False)
    browser = os.environ.get("BROWSER")
    if browser:
        subprocess.Popen([browser, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("A Google sign-in page should open (tap Open if VS Code asks).")
    print("The link is also in SIGN-IN.md, open in the editor above.")
    print("Paste Google's code into PASTE-CODE-HERE.txt, or type it here and press Enter.")
    print("Waiting for the code...", flush=True)

    code = ""
    deadline = time.time() + WAIT
    try:
        while time.time() < deadline and not code:
            try:
                with open(code_file) as f:
                    code = next((ln.strip() for ln in f if ln.strip()), "")
            except OSError:
                pass
            if code:
                break
            r, _, _ = select.select([sys.stdin], [], [], 1.0)
            if r:
                code = sys.stdin.readline().strip()
        if not code:
            print("No code arrived within 15 minutes. Run bin/phone-setup.sh again.", file=sys.stderr)
            return 1
        flow.oauth2session.scope = None
        try:
            token = flow.fetch_token(code=code)
        except Exception as e:  # noqa: BLE001
            print(
                f"Google refused the code ({type(e).__name__}). Codes work once and expire "
                "within minutes: run bin/phone-setup.sh again for a new link.",
                file=sys.stderr,
            )
            return 1
        flow.oauth2session.scope = token.get("scope")
        A._save_token_to_keyring(flow.credentials.to_json())
        print("Colab sign-in done.")
        return 0
    finally:
        for p in (link_file, code_file):
            try:
                os.remove(p)
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
