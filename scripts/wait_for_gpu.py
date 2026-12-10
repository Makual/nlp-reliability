"""Wait for spare capacity on the shared GPU before each experiment."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--min-free-mib", type=int, default=24576)
    ap.add_argument("--max-util", type=int, default=20)
    ap.add_argument("--min-disk-gib", type=int, default=20)
    ap.add_argument("--disk-path", required=True)
    ap.add_argument("--status", default="runs/resource-status.json")
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()
    while True:
        query = subprocess.check_output([
            "nvidia-smi", "-i", args.gpu,
            "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits",
        ], text=True)
        free, util = [int(v.strip()) for v in query.strip().split(",")]
        disk_free = shutil.disk_usage(args.disk_path).free / 2**30
        ready = (free >= args.min_free_mib and util <= args.max_util
                 and disk_free >= args.min_disk_gib)
        status = {"state": "ready" if ready else "waiting_for_resources",
                  "checked_at": time.time(), "gpu": args.gpu,
                  "free_mib": free, "utilization_percent": util,
                  "disk_free_gib": round(disk_free, 1),
                  "min_free_mib": args.min_free_mib, "max_util": args.max_util}
        path = Path(args.status)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=2) + "\n")
        os.replace(tmp, path)
        print(json.dumps(status), flush=True)
        if ready:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
