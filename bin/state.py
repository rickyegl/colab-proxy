"""Carries the CLI's session list from one Actions run to the next.

    state.py load PATH   restore ~/.config/colab-cli/sessions.json from PATH
                         and adopt runtimes that are assigned on the server
                         but missing locally (named adopted-<endpoint tail>)
    state.py save PATH   write the session list to PATH without tokens

Saved entries keep the name, endpoint, kernel id and hardware, but no runtime
proxy token: with no token and no expiry, the CLI fetches a fresh token from
the server the first time it uses the session.
"""

import json
import os
import sys

LOCAL = os.path.expanduser("~/.config/colab-cli/sessions.json")


def sanitize(sessions: dict) -> dict:
    out = {}
    for name, s in sessions.items():
        s = dict(s)
        s["token"] = ""
        s["token_expires_at"] = None
        out[name] = s
    return out


def load(path):
    sessions = {}
    if os.path.exists(path):
        with open(path) as f:
            sessions = sanitize(json.load(f))
    os.makedirs(os.path.dirname(LOCAL), exist_ok=True)
    fd = os.open(LOCAL, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(sessions, f, indent=2)
    if os.environ.get("COLAB_PROXY_AUTH") != "ok":
        return
    try:
        from colab_cli.client import Client, Prod
        from colab_cli.auth import get_credentials
        from colab_cli.state import SessionState, StateStore

        client = Client(Prod(), get_credentials())
        known = {s["endpoint"] for s in sessions.values()}
        store = StateStore(LOCAL)
        for a in client.list_assignments():
            if a.endpoint in known:
                continue
            name = "adopted-" + a.endpoint[-6:]
            store.add(
                SessionState(
                    name=name,
                    token="",
                    url=a.runtime_proxy_info.url,
                    endpoint=a.endpoint,
                    token_expires_at=None,
                    variant=a.variant.name,
                    accelerator=a.accelerator.value,
                    machine_shape=a.machine_shape.name,
                )
            )
            print(f"[proxy] adopted a running runtime with no saved name as '{name}'")
    except Exception as e:  # noqa: BLE001
        print(f"[proxy] could not check the server for running runtimes: {type(e).__name__}: {e}")


def save(path):
    sessions = {}
    if os.path.exists(LOCAL):
        with open(LOCAL) as f:
            try:
                sessions = json.load(f)
            except ValueError:
                sessions = {}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(sanitize(sessions), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cmd, path = sys.argv[1], sys.argv[2]
    {"load": load, "save": save}[cmd](path)
