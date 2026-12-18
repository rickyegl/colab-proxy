#!/usr/bin/env bash
# Sends a request to the colab workflow and waits for its result.
#
#   client/ask.sh [-f FILE]... [-t MINUTES] [-w WAIT_MIN] SCRIPT_FILE
#   client/ask.sh [-f FILE]... [-t MINUTES] [-w WAIT_MIN] -c 'colab sessions'
#   client/ask.sh -r ID              # show the result of an earlier request
#
#   -f FILE     send FILE along; run.sh sees it in its own folder
#   -t MINUTES  time limit for the request on the runner (default 30)
#   -w WAIT_MIN how long to wait here for the result (default 20)
#
# Needs push access to the repo. Clones it to $COLAB_PROXY_DIR
# (default ~/.cache/colab-proxy). Result files are copied to
# ./colab-results/<id>/.
set -euo pipefail
REPO_URL="${COLAB_PROXY_URL:-https://github.com/rickyegl/colab-proxy}"
dir="${COLAB_PROXY_DIR:-$HOME/.cache/colab-proxy}"
files=(); limit=""; wait_min=20; cmd=""; script=""; result_id=""
while [ $# -gt 0 ]; do
  case "$1" in
    -f) files+=("$2"); shift 2 ;;
    -t) limit="$2"; shift 2 ;;
    -w) wait_min="$2"; shift 2 ;;
    -c) cmd="$2"; shift 2 ;;
    -r) result_id="$2"; shift 2 ;;
    -h|--help) sed -n 2,16p "$0"; exit 0 ;;
    *) script="$1"; shift ;;
  esac
done

if [ ! -d "$dir/.git" ]; then
  git clone -q --depth=1 "$REPO_URL" "$dir"
fi

show() {  # $1 = id; returns 0 when the result is final
  local id="$1"
  git -C "$dir" fetch -q --depth=1 origin outbox 2>/dev/null || return 1
  local st
  st="$(git -C "$dir" show "FETCH_HEAD:results/$id/status" 2>/dev/null)" || return 1
  if git -C "$dir" cat-file -e "FETCH_HEAD:results/$id/exit_code" 2>/dev/null; then
    echo "== $id: $st"
    git -C "$dir" show "FETCH_HEAD:results/$id/output.log" 2>/dev/null || true
    if git -C "$dir" cat-file -e "FETCH_HEAD:results/$id/files" 2>/dev/null; then
      mkdir -p "colab-results/$id"
      git -C "$dir" archive FETCH_HEAD "results/$id/files" | tar -x -C "colab-results/$id" --strip-components=3
      echo "== files copied to colab-results/$id/"
    fi
    return 0
  fi
  echo "   $st" >&2
  return 1
}

if [ -n "$result_id" ]; then
  show "$result_id" || { echo "no final result yet for $result_id" >&2; exit 1; }
  exit 0
fi

[ -n "$cmd" ] || [ -n "$script" ] || { echo "give a script file or -c 'commands'" >&2; exit 2; }
id="$(date -u +%Y%m%dT%H%M%SZ)-$(od -An -N2 -tx1 /dev/urandom | tr -d ' \n')"
git -C "$dir" fetch -q --depth=1 origin main
git -C "$dir" checkout -q -B main FETCH_HEAD
req="$dir/requests/$id"
mkdir -p "$req"
if [ -n "$cmd" ]; then printf '%s\n' "$cmd" > "$req/run.sh"; else cp "$script" "$req/run.sh"; fi
[ -n "$limit" ] && echo "$limit" > "$req/timeout_minutes"
for f in "${files[@]+"${files[@]}"}"; do cp "$f" "$req/"; done
git -C "$dir" add "requests/$id"
git -C "$dir" commit -qm "request $id"
for i in 1 2 3 4 5; do
  if git -C "$dir" push -q origin main; then break; fi
  git -C "$dir" pull -q --rebase origin main
  [ "$i" = 5 ] && { echo "could not push the request" >&2; exit 1; }
done
echo "sent request $id; waiting up to ${wait_min} min" >&2

deadline=$(( $(date +%s) + wait_min * 60 ))
sleep 20
while [ "$(date +%s)" -lt "$deadline" ]; do
  show "$id" && exit 0
  sleep 15
done
echo "still not finished; check later with: $0 -r $id" >&2
exit 3
