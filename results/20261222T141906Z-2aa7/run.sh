for i in 1 2; do S=root-cpu$i
( colab ssh -s $S -- 'mkdir -p /content/root && tar -xz -C /content/root' < "$IN/code.tgz"
colab ssh -s $S -- 'cat > /content/start_r2.sh' < start_r2.sh
colab ssh -s $S -- "bash /content/start_r2.sh $i" </dev/null ) > $S.txt 2>&1 &
done; wait; cat root-cpu*.txt; cd "$(git rev-parse --show-toplevel)"; git config user.name x; git config user.email x@users.noreply.github.com
