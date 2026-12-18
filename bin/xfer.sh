#!/usr/bin/env bash
# Moves files between this runner and a Colab runtime. Called from a request's
# run.sh (process.sh puts bin/ on PATH as `xfer`).
#
#   xfer put SESSION REMOTE_DIR        $IN/payload.tgz -> extracted into REMOTE_DIR
#   xfer get SESSION REMOTE_PATH...    paths (files or folders) -> $XFER_OUT/payload.tgz
#
# Relative remote paths are under /content. Streams over `colab ssh` (real
# OpenSSH through the CLI's websocket bridge) and checks a sha256 at both
# ends; if ssh fails, falls back to the CLI's contents API in 24 MB pieces.
set -euo pipefail
mode="${1:?put or get}"; s="${2:?session}"; shift 2
tmp="/tmp/colabx-${REQ_ID:-x}-$$.tgz"
q() { printf '%q ' "$@"; }
rsh() { colab ssh -s "$s" -- "$1"; }
abs() { case "$1" in /*) printf '%s' "$1" ;; *) printf '/content/%s' "$1" ;; esac; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

pyexec() {  # $1 = python code; remaining = --env pairs
  local code="$1"; shift
  printf '%s\n' "$code" | colab exec -s "$s" "$@"
}

put_contents_api() {  # fallback: upload pieces, join and check in the kernel
  local dir; dir="$(mktemp -d)"
  split -b 24m -d -a 4 "$IN/payload.tgz" "$dir/p"
  for p in "$dir"/p*; do
    colab upload -s "$s" "$p" "$tmp.$(basename "$p")" >/dev/null
  done
  pyexec '
import glob, hashlib, os
t = os.environ["XT"]
parts = sorted(glob.glob(t + ".p*"))
with open(t, "wb") as o:
    for p in parts:
        with open(p, "rb") as f: o.write(f.read())
        os.remove(p)
print(hashlib.sha256(open(t, "rb").read()).hexdigest())
' --env "XT=$tmp"
}

case "$mode" in
put)
  dest="$(abs "${1:?remote dir}")"
  want="$(sha "$IN/payload.tgz")"
  size="$(stat -c %s "$IN/payload.tgz")"
  got=""
  if rsh "cat > $(q "$tmp")" < "$IN/payload.tgz"; then
    got="$(rsh "sha256sum $(q "$tmp")" </dev/null | cut -d' ' -f1)" || got=""
  fi
  via=ssh
  if [ "$got" != "$want" ]; then
    echo "[xfer] ssh stream failed or did not match; using the contents API" >&2
    via=contents-api
    got="$(put_contents_api | tail -n 1)"
  fi
  [ "$got" = "$want" ] || { echo "[xfer] FAILED: sha256 on the runtime does not match" >&2; exit 1; }
  if [ "$via" = ssh ]; then
    rsh "mkdir -p $(q "$dest") && tar -xzf $(q "$tmp") -C $(q "$dest") && rm -f $(q "$tmp")" </dev/null
  else
    pyexec '
import os, tarfile
os.makedirs(os.environ["XD"], exist_ok=True)
with tarfile.open(os.environ["XT"]) as t: t.extractall(os.environ["XD"])
os.remove(os.environ["XT"])
' --env "XT=$tmp" --env "XD=$dest"
  fi
  echo "[xfer] put $size bytes into $dest via $via (sha256 $want)"
  tar -tzf "$IN/payload.tgz" | sed 's/^/[xfer]   /' | head -50
  ;;
get)
  [ $# -gt 0 ] || { echo "[xfer] give at least one remote path" >&2; exit 2; }
  targs=(); rels=""
  for p in "$@"; do
    a="$(abs "${p%/}")"; targs+=(-C "$(dirname "$a")" "$(basename "$a")"); rels+="$a"$'\n'
  done
  mkdir -p "$XFER_OUT"
  out="$XFER_OUT/payload.tgz"
  want=""
  if want="$(rsh "{ tar -czf $(q "$tmp") $(q "${targs[@]}") && sha256sum $(q "$tmp"); } || { rm -f $(q "$tmp"); exit 1; }" </dev/null | cut -d' ' -f1)" && [ -n "$want" ] \
     && rsh "cat $(q "$tmp")" </dev/null > "$out" && [ "$(sha "$out")" = "$want" ]; then
    via=ssh
  else
    echo "[xfer] ssh stream failed or did not match; using the contents API" >&2
    via=contents-api
    want="$(pyexec '
import hashlib, os, tarfile
t = os.environ["XT"]
try:
    with tarfile.open(t, "w:gz") as z:
        for a in os.environ["XR"].splitlines():
            if a: z.add(a, arcname=os.path.basename(a))
except BaseException:
    if os.path.exists(t): os.remove(t)
    raise
data = open(t, "rb").read()
n = 0
for i in range(0, len(data), 24 << 20):
    open(f"{t}.p{n:04d}", "wb").write(data[i:i + (24 << 20)]); n += 1
os.remove(t)
print(n, hashlib.sha256(data).hexdigest())
' --env "XT=$tmp" --env "XR=$rels" | tail -n 1)"
    n="${want%% *}"; want="${want##* }"
    : > "$out"
    for ((i = 0; i < n; i++)); do
      part="$(printf '%s.p%04d' "$tmp" "$i")"
      colab download -s "$s" "$part" "$out.part" >/dev/null
      cat "$out.part" >> "$out"; rm -f "$out.part"
    done
    pyexec 'import glob,os; [os.remove(p) for p in glob.glob(os.environ["XT"] + ".p*")]' --env "XT=$tmp" >/dev/null || true
    [ "$(sha "$out")" = "$want" ] || { echo "[xfer] FAILED: download does not match the runtime's sha256" >&2; exit 1; }
  fi
  [ "$via" = ssh ] && rsh "rm -f $(q "$tmp")" </dev/null || true
  echo "[xfer] got $(stat -c %s "$out") bytes via $via (sha256 $want)"
  tar -tzf "$out" | sed 's/^/[xfer]   /' | head -50
  ;;
*) echo "usage: xfer put|get SESSION ..." >&2; exit 2 ;;
esac
