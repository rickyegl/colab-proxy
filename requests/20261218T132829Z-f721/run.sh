set -x
root="$(git rev-parse --show-toplevel)"
mkdir -p rom && unzip -q -o "$root/roms/Super Mario World (USA).zip" -d rom
sha256sum rom/*.sfc
colab new -s l4 --gpu L4 || exit $?
colab ssh -s l4 -- 'mkdir -p /content/xfer' </dev/null
colab upload -s l4 mm.tgz /content/xfer/mm.tgz || { colab stop -s l4; exit 5; }
colab upload -s l4 setup.sh /content/xfer/setup.sh || { colab stop -s l4; exit 5; }
colab upload -s l4 "rom/Super Mario World (USA).sfc" /content/xfer/smw.sfc || { colab stop -s l4; exit 5; }
colab ssh -s l4 -- 'sha256sum /content/xfer/*; ls -la /content/xfer' </dev/null
if ! colab ssh -s l4 -- "bash /content/xfer/setup.sh /content/xfer/smw.sfc 340" </dev/null; then
  echo "SETUP_FAILED: stopping l4"; colab stop -s l4; colab sessions; exit 6
fi
colab ssh -s l4 -- 'pgrep -af train.py | head -3' </dev/null
colab usage
