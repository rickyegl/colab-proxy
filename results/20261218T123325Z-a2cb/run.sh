# free test: no colab calls. Copies the sent file back through the transfer branches.
ls -la "$IN"; cp "$IN"/* "$XFER_OUT"/; sha256sum "$XFER_OUT"/*
