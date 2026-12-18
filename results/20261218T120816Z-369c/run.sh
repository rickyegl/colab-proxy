set -x
colab new -s l4 --gpu L4 || exit $?
colab drivemount -s l4 /content/drive || { echo "DRIVE_MOUNT_FAILED: stopping l4"; colab stop -s l4; colab sessions; exit 4; }
found="$(colab ssh -s l4 -- 'ls -1 /content/drive/MyDrive/mariomax/roms/*.sfc 2>/dev/null | head -1; timeout 180 find /content/drive/MyDrive -maxdepth 5 -iname "*.sfc" 2>/dev/null | head -10' </dev/null)"
echo "ROM search: [$found]"
rom="$(printf '%s\n' "$found" | grep -i '\.sfc$' | head -1)"
if [ -z "$rom" ]; then
  echo "NO_ROM_FOUND: stopping l4"
  colab ssh -s l4 -- 'ls /content/drive/MyDrive 2>&1 | head -30' </dev/null
  colab stop -s l4; colab sessions
  exit 3
fi
echo "ROM_FOUND"
colab ssh -s l4 -- 'mkdir -p /content/xfer' </dev/null
colab upload -s l4 mm.tgz /content/xfer/mm.tgz
colab upload -s l4 setup.sh /content/xfer/setup.sh
colab ssh -s l4 -- "bash /content/xfer/setup.sh '$rom' 290" </dev/null
colab usage
