set -x
colab new -s l4 --gpu L4 || exit $?
colab status -s l4
colab ssh -s l4 -- nvidia-smi </dev/null || echo "!nvidia-smi" | colab exec -s l4
echo "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))" | colab exec -s l4
colab usage
