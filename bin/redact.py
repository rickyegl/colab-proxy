"""Removes the Colab sign-in and runtime tokens from output.

    redact.py stream          copy stdin to stdout, line by line, redacted
    redact.py files PATH...   redact files in place (bytes, so any file type)
    redact.py check PATH...   exit 1 if a token is in the files, looking inside
                              gzip files too (for transfers that can't be edited)

The values come from the runner's keyring (the sign-in, refreshed or not) and
from the CLI's session file (runtime proxy tokens), and are re-read when
either file changes.
"""

import json
import os
import sys

MARK = b"[REDACTED]"
SESSIONS = os.path.expanduser("~/.config/colab-cli/sessions.json")
KEYRING_DIR = os.path.expanduser("~/.local/share/python_keyring")


def _stamp():
    out = []
    for p in [SESSIONS, KEYRING_DIR] + (
        [os.path.join(KEYRING_DIR, n) for n in os.listdir(KEYRING_DIR)] if os.path.isdir(KEYRING_DIR) else []
    ):
        try:
            out.append(os.stat(p).st_mtime_ns)
        except OSError:
            out.append(0)
    return tuple(out)


def secrets():
    vals = set()
    try:
        import keyring

        raw = keyring.get_password("google-colab-cli", "oauth_token")
        if raw:
            vals.add(raw.strip())
            data = json.loads(raw)
            for k in ("token", "refresh_token", "id_token", "client_secret"):
                v = data.get(k)
                if isinstance(v, str):
                    vals.add(v)
    except Exception:  # noqa: BLE001
        pass
    try:
        with open(SESSIONS) as f:
            for s in json.load(f).values():
                v = s.get("token")
                if isinstance(v, str):
                    vals.add(v)
    except Exception:  # noqa: BLE001
        pass
    return sorted((v.encode() for v in vals if len(v) >= 8), key=len, reverse=True)


def scrub(data: bytes, vals) -> bytes:
    for v in vals:
        if v in data:
            data = data.replace(v, MARK)
    return data


def stream():
    vals, stamp = secrets(), _stamp()
    out = sys.stdout.buffer
    for line in iter(sys.stdin.buffer.readline, b""):
        now = _stamp()
        if now != stamp:
            vals, stamp = secrets(), now
        out.write(scrub(line, vals))
        out.flush()


def files(paths):
    vals = secrets()
    for p in paths:
        with open(p, "rb") as f:
            data = f.read()
        new = scrub(data, vals)
        if new != data:
            with open(p, "wb") as f:
                f.write(new)
            print(f"[proxy] redacted a token in {os.path.basename(p)}", file=sys.stderr)


def check(paths):
    import gzip

    vals = secrets()
    if not vals:
        return 0
    keep = max(len(v) for v in vals)
    for p in paths:
        with open(p, "rb") as raw:
            magic = raw.read(2)
        opener = gzip.open if magic == b"\x1f\x8b" else open
        tail = b""
        with opener(p, "rb") as f:
            while True:
                block = f.read(1 << 20)
                if not block:
                    break
                buf = tail + block
                if any(v in buf for v in vals):
                    print(f"[proxy] a token was found in {os.path.basename(p)}; not sending it", file=sys.stderr)
                    return 1
                tail = buf[-keep:]
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["stream"]:
        stream()
    elif sys.argv[1:2] == ["files"]:
        files(sys.argv[2:])
    elif sys.argv[1:2] == ["check"]:
        sys.exit(check(sys.argv[2:]))
    else:
        sys.exit(__doc__)
