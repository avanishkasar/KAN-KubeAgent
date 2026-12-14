"""Resource guards for long-running replay stages."""
from __future__ import annotations

import time


def wait_for_memory() -> None:
    import psutil

    while (available := psutil.virtual_memory().available) < 4 * 2**30:
        print(f"Only {available / 2**30:.2f} GiB available. Retrying in 60 seconds.", flush=True)
        time.sleep(60)
