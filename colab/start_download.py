# KC12b — kick off the Criteo dac.tar.gz download on the Colab VM (non-blocking).
# KC12 acquisition, reproduced: figshare 10082655 (the recommenders-library mirror),
# MD5-verified against the winners' own README (github.com/guestwalk/kaggle-2014-criteo).
# The subprocess runs detached on the VM; poll state via dl_state.txt.
import subprocess

SCRIPT = r"""
set -e
cd /content
echo running > dl_state.txt
curl -L --retry 5 --retry-delay 5 -o dac.tar.gz https://ndownloader.figshare.com/files/10082655
echo "dac.tar.gz $(md5sum dac.tar.gz | cut -d' ' -f1)" >> dl_state.txt
tar xzf dac.tar.gz train.txt
rm dac.tar.gz
echo "label,I1,I2,I3,I4,I5,I6,I7,I8,I9,I10,I11,I12,I13,C1,C2,C3,C4,C5,C6,C7,C8,C9,C10,C11,C12,C13,C14,C15,C16,C17,C18,C19,C20,C21,C22,C23,C24,C25,C26" > train.csv
cat train.txt >> train.csv
rm train.txt
echo "train.csv rows $(wc -l < train.csv)" >> dl_state.txt
echo done >> dl_state.txt
"""

with open("/content/dl.sh", "w") as fh:
    fh.write(SCRIPT)
subprocess.Popen(
    ["bash", "/content/dl.sh"],
    stdout=open("/content/dl.log", "w"),
    stderr=subprocess.STDOUT,
)
print("download_started: poll /content/dl_state.txt")
