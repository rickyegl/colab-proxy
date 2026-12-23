S=root-l4; colab sessions | tee s.txt; if ! grep -q "root-long2" s.txt || grep -qE "Variant: (GPU|TPU)" s.txt; then echo "LIST NOT READ OR A GPU IN USE: STOPPING HERE"; exit 3; fi
colab new -s $S --gpu L4 2>&1 | tail -5; sleep 5; colab sessions | tee s2.txt; grep -q "^.$S\].*L4" s2.txt || { echo "NO L4 FOR US"; exit 4; }
echo "L4 GRANTED"
