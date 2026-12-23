mkdir -p "$XFER_OUT"; S=root-l4; colab sessions
cat > r.sh <<'X'
L=/content/runs/az/b/last.pt; for i in $(seq 25); do a=$(( $(date +%s) - $(stat -c %Y $L) )); [ $a -lt 12 ] && break; sleep 8; done; sleep 2; pkill -f "[d]og.sh"; pkill -f "cloud/[a]z.sh"; pkill -f "[r]ootbot.gpu_exit"; sleep 2; tail -n 1 /content/runs/az/b/log.jsonl | cut -c1-300 >&2; md5sum $L >&2; cp $L /content/release.pt
X
colab ssh -s $S -- 'cat > /content/r.sh' < r.sh; colab ssh -s $S -- 'bash /content/r.sh' </dev/null; colab ssh -s $S -- 'cat /content/release.pt' </dev/null > "$XFER_OUT/az-release.pt"; colab ssh -s $S -- 'cat /content/runs/az/b/log.jsonl' </dev/null > "$XFER_OUT/az-b-log.jsonl"; md5sum "$XFER_OUT/az-release.pt"
