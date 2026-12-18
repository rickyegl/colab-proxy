colab ssh -s l4 -- "pkill -f train.py; sleep 2; tail -n 2 /content/runs/train.log" </dev/null; colab stop -s l4; colab sessions; colab usage
