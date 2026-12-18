set -x
colab drivemount -s l4 /content/drive
colab ssh -s l4 -- 'ls -la /content/drive/MyDrive/mariomax/roms 2>&1; echo "--- sfc files"; timeout 120 find /content/drive/MyDrive -maxdepth 4 -iname "*.sfc" 2>/dev/null | head -20' </dev/null
