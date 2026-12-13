set -x
ls -la /content/agentml/datalake_colab/datasets/ 2>/dev/null
echo ---CRITEO_FULL---
ls -la /content/agentml/datalake_colab/datasets/criteo_full/ 2>/dev/null
find /content/agentml/datalake_colab/datasets/criteo_full -type f | head -10
echo ---ROWCOUNT---
F=$(find /content/agentml/datalake_colab/datasets/criteo_full -name "*.csv" | head -1)
if [ -n "$F" ]; then ls -la "$F"; timeout 300 wc -l "$F"; fi
echo ---DISK---
df -h /content | tail -1
free -g | head -2
