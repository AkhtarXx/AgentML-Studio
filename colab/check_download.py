# KC12b — poll the Criteo download state on the VM.
import os

p = "/content/dac.tar.gz"
print("dl_bytes", os.path.getsize(p) if os.path.exists(p) else -1)
s = "/content/dl_state.txt"
print("state", open(s).read().strip() if os.path.exists(s) else "none")
