for i in 1 2; do S=root-cpu$i
( colab ssh -s $S -- 'mkdir -p /content/root && tar -xz -C /content/root' < "$IN/code.tgz"
colab ssh -s $S -- "cd /content/root; pkill -f 'cloud/[er][xl][i.][ts]'; pkill -f 'rootbot.train_[er]'; sleep 2; make -s build/libroot.so; rm -rf /content/runs/r1; (setsid nohup bash cloud/round1.sh /content/runs/r1 $i > /content/runs/job.txt 2>&1 < /dev/null &) ; sleep 60; tail -n 2 /content/runs/r1/run.txt; cat /content/runs/job.txt; pgrep -af 'rootbot|[c]loud/' | cut -c1-150; uptime" </dev/null ) > $S.txt 2>&1 &
done; wait; cat root-cpu*.txt; colab usage
