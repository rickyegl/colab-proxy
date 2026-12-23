colab ssh -s root-l4 -- 'date -u; df -h /dev/shm /content | cat; tail -n 2 /content/runs/az/b/run.txt | cut -c1-500; tail -n 3 /content/runs/az/run.txt; ls /content/az2/start | head' </dev/null
