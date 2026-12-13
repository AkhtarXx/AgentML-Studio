set -x
find /content/agentml/datalake_colab -name "*.csv" | head -8
echo ---STORED_CRITEO_1000K---
for f in $(find /content/agentml/datalake_colab/datasets/criteo_1000k -name "*.csv" | head -2); do echo "FILE: $f"; head -c 250 "$f" | cat -A | head -3; echo; wc -l "$f"; done
echo ---SQL_CHECK---
cd /content/agentml
AGENTANALYSE_LAKE_ROOT=/content/agentml/datalake_colab python -m studio.cli sql criteo_1000k "SELECT count(*) AS n FROM data" 2>&1 | tail -3
AGENTANALYSE_LAKE_ROOT=/content/agentml/datalake_colab python -m studio.cli sql criteo_1000k "SELECT label, I1, C1 FROM data LIMIT 3" 2>&1 | tail -5
