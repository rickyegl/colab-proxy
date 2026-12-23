mkdir -p "$XFER_OUT"; colab sessions
for x in root-l4:az:b root-long1:big:c root-long2:fix:c; do S=${x%%:*}; r=${x#*:}; R=/content/runs/${r%:*}; s=${r#*:}
cat > r.sh <<X
R=$R; D=\$R/$s; L=\$D/last.pt; for i in \$(seq 40); do a=\$(( \$(date +%s) - \$(stat -c %Y \$L) )); [ \$a -lt 12 ] && break; sleep 5; done; sleep 2; rm -rf /content/ckpt; mkdir -p /content/ckpt/$S; cd /content/ckpt/$S; cp \$L last.pt; cp \$D/log.jsonl \$D/total .; cp \$R/run.txt stages.txt; P=\$(pgrep -f "[p]ython3 -u -m rootbot" | head -1); tr '\\0' ' ' < /proc/\$P/cmdline > command.txt; readlink /proc/\$P/cwd >> command.txt; md5sum last.pt log.jsonl total command.txt > md5.txt; tail -n 1 log.jsonl | cut -c1-100 >&2; cat md5.txt >&2; tar cf - -C /content/ckpt $S
X
colab ssh -s $S -- 'cat > /content/r-ck.sh' < r.sh; colab ssh -s $S -- 'bash /content/r-ck.sh' </dev/null > "$XFER_OUT/$S.tar" & done; wait; ls -la "$XFER_OUT"
