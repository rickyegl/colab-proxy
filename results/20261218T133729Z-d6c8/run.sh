colab ssh -s l4  -- rm\ -rf\ /tmp/colabx-test\ \&\&\ ls\ /tmp\ \|\ grep\ -c\ colabx\;\ nvidia-smi\ --query-gpu=utilization.gpu\,memory.used\ --format=csv  </dev/null
