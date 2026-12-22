set -e
S=root-cpu3; i=3
colab new -s $S --high-mem
for k in 1 2 3 4; do colab ssh -s $S -- nproc </dev/null && break; sleep 15; done
colab ssh -s $S -- 'mkdir -p /content/root && tar -xz -C /content/root' < "$IN/code.tgz"
colab ssh -s $S -- 'cat > /content/start_r2.sh' < start_r2.sh
colab ssh -s $S -- "bash /content/start_r2.sh $i" </dev/null
colab usage
