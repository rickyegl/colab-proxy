mkdir -p "$XFER_OUT"
for x in root-long1:hybrid:/content/runs/big root-long2:ppo:/content/runs/big; do IFS=: read S n R <<< "$x"; colab ssh -s $S -- "for i in \$(seq 40); do [ -f $R/a/DONE ] && break; sleep 5; done; tail -n 3 $R/run.txt >&2; cat $R/slim/a.pt" </dev/null > $n.pt; done
S=root-l4; colab ssh -s $S -- 'cat > /content/match/nets/hybrid.pt' < hybrid.pt; colab ssh -s $S -- 'cat > /content/match/nets/ppo.pt' < ppo.pt; colab ssh -s $S -- 'cat > /content/match/rootbot/gpu_match.py' < gpu_match.py
cat > r.sh <<'X'
cd /content/match; for i in $(seq 40); do pgrep -f "cloud/[a]z.sh" >/dev/null || break; sleep 5; done; tail -n 4 /content/runs/az/run.txt; pgrep -af "[g]pu_exit" | cut -c1-80; cp /content/runs/az/slim/a.pt nets/az.pt; tail -n 2 /content/runs/az/a/run.txt | cut -c1-200; ls -la /content/runs/az/a /content/runs/az/keep; md5sum /content/runs/az/a/last.pt /content/runs/az/keep/a.pt
python3 - <<'P'
from rootbot.model import load
for k in ("hybrid","ppo","az"): n,d=load(f"nets/{k}.pt"); n.export(f"nets/{k}.bin"); print(k,n.cfg,round(d["mins"],1))
P
t() { echo $1=tree:nets/$1.bin:$2:0.3:1:1; }
timeout 260 python3 -m rootbot.gpu_match table 3000 $(t hybrid 200) $(t ppo 200) $(t az 200) $(t tuned2 200) $(t round1 200)
X
colab ssh -s $S -- 'cat > /content/match/r.sh' < r.sh; colab ssh -s $S -- 'bash /content/match/r.sh' </dev/null
colab ssh -s $S -- 'cat /content/match/nets/az.pt' </dev/null > az.pt; colab ssh -s $S -- 'cat /content/runs/az/keep/a.pt' </dev/null > az-full.pt; cp hybrid.pt ppo.pt az.pt az-full.pt "$XFER_OUT/"; ls -la "$XFER_OUT"; md5sum az-full.pt
