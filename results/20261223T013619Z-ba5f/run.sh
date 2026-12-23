S=root-l4; colab ssh -s $S -- 'mkdir -p /content/match && tar -xz -C /content/match' < "$IN/pay5.tgz"
colab ssh -s root-long1 -- 'cat /content/runs/big/slim/a.pt' </dev/null > h.pt; colab ssh -s root-long2 -- 'cat /content/runs/big/slim/a.pt' </dev/null > p.pt; ls -la h.pt p.pt
colab ssh -s $S -- 'cat > /content/match/nets/hybrid.pt' < h.pt; colab ssh -s $S -- 'cat > /content/match/nets/ppo.pt' < p.pt
cat > r.sh <<'X'
cd /content/match; make -s build/libroot.so 2>&1 | grep -wi error; cp /content/runs/az/slim/a.pt nets/az.pt; touch /content/runs/az/STOP
python3 - <<'P'
from rootbot.model import load
for k in ("hybrid","ppo","az"): n,d=load(f"nets/{k}.pt"); n.export(f"nets/{k}.bin"); print(k,n.cfg,round(d["mins"],1))
P
t() { echo $1=tree:nets/$1.bin:$2:0.3:1:1; }
timeout 280 python3 -m rootbot.gpu_match table 480 $(t hybrid 100) $(t ppo 100) $(t az 100) $(t tuned2 100) $(t round1 100)
tail -n 1 /content/runs/az/a/run.txt | cut -c1-200
X
colab ssh -s $S -- 'cat > /content/match/r.sh' < r.sh; colab ssh -s $S -- 'bash /content/match/r.sh' </dev/null
