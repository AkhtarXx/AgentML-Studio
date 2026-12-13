# KC12b — probe the Colab session's machine envelope before the ladder.
# Prints RAM / CPU / disk so the ladder rungs can be sized by measurement.
import os
import platform
import shutil
import multiprocessing

mem_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
total, used, free_ = shutil.disk_usage("/content")
print(f"RAM_GB={mem_bytes / (1024 ** 3):.2f}")
print(f"CPUS={multiprocessing.cpu_count()}")
print(f"DISK_TOTAL_GB={total / (1024 ** 3):.1f}")
print(f"DISK_FREE_GB={free_ / (1024 ** 3):.1f}")
print(f"PYTHON={platform.python_version()}")
print(f"ARCH={platform.machine()}")
