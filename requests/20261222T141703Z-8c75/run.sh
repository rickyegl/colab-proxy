for i in 1 2; do S=root-cpu$i
( colab ssh -s $S -- "cat /content/runs/r1/exam.txt | cut -c1-230; tail -n 1 /content/runs/r1/run.txt" </dev/null
colab ssh -s $S -- 'tar -czf - -C /content/runs/r1 exam.txt run.txt nets' </dev/null > "$OUT/r1-seed$i.tgz"; ls -la "$OUT/r1-seed$i.tgz"
colab ssh -s $S -- 'tar -xz -C /content/root' < "$IN/code.tgz"
colab ssh -s $S -- "cd /content/root; pkill -f 'cloud/[r]ound1.sh'; pkill -f 'rootbot[.]'; sleep 2; make -s build/libroot.so 2>&1 | grep -i error; mkdir -p /content/runs/r2; (setsid nohup bash cloud/round1.sh /content/runs/r2 $i > /content/runs/job.txt 2>&1 < /dev/null &) ; sleep 50; tail -n 2 /content/runs/r2/run.txt; cat /content/runs/job.txt; pgrep -af 'python3 -u' | cut -c1-150; uptime" </dev/null ) > $S.txt 2>&1 &
done; wait; cat root-cpu*.txt; colab usage
