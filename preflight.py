#!/usr/bin/env python3
"""Preflight gate for the Salad Vidu test container.

Reads nvidia-smi (name, driver, total/free VRAM) and decides whether this
node can run the selected test mode:
  - microbluey: CUDA 13 stack -> host driver >= 580, free VRAM >= 17 GiB
    (repo allocates ~15.44 GiB at 384; margin for WSL2 desktop use)
  - efficient:  CUDA 12.8 stack -> host driver >= 572 (5090 launch driver;
    WSL CUDA 12.8 floor is 571.96), free VRAM >= 28.5 GiB
    (Studio requires >=28 GiB free; Salad/Windows reserve is unpublished,
    measured desktop use is typically 0.35-1.9 GiB, outliers >3 GiB)

If the node fails and SALAD_IMDS_REALLOCATE=1, requests reallocation via
Salad IMDS (http://169.254.169.254/v1/reallocate) so the instance moves to
another node instead of burning test time on a bad host. Reallocation is
free (image download unbilled) but Salad warns aggressive rejection can
exhaust capacity, so this only fires on hard gate failures.

Exit codes: 0 = pass, 2 = gate failed (reallocation requested if enabled),
3 = nvidia-smi unavailable/unparseable.
Writes result JSON to $STATE_FILE merge + prints one line. Never prints secrets.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

MODE = os.environ.get("TEST_MODE", "microbluey").lower()
GATES = {
    # mode: (min_driver_major, min_free_mib)
    "microbluey": (580, 17 * 1024),
    "efficient": (572, int(28.5 * 1024)),
}
IMDS_URL = "http://169.254.169.254/v1/reallocate"


def query_gpu():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or "nvidia-smi failed")
    name, driver, total, free = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
    return {"name": name, "driver": driver,
            "driver_major": int(driver.split(".")[0]),
            "total_mib": int(total), "free_mib": int(free)}


def record(result):
    path = os.environ.get("STATE_FILE", "/tmp/vidu-test-state.json")
    try:
        cur = json.load(open(path))
    except Exception:
        cur = {"history": []}
    cur["preflight"] = result
    cur.setdefault("history", []).append(
        {"stage": "preflight", "detail": result["verdict"], "at": time.time()})
    json.dump(cur, open(path, "w"), indent=2)


def main():
    if MODE not in GATES:
        print(f"[preflight] unknown TEST_MODE={MODE!r}", flush=True)
        return 3
    min_driver, min_free = GATES[MODE]
    try:
        gpu = query_gpu()
    except Exception as e:
        result = {"mode": MODE, "verdict": f"FAIL nvidia-smi: {e}"}
        record(result)
        print(f"[preflight] {result['verdict']}", flush=True)
        return 3
    problems = []
    if gpu["driver_major"] < min_driver:
        problems.append(f"driver {gpu['driver']} < {min_driver}")
    if gpu["free_mib"] < min_free:
        problems.append(f"free VRAM {gpu['free_mib']} MiB < {min_free} MiB")
    result = {"mode": MODE, "gpu": gpu,
              "gate": {"min_driver_major": min_driver, "min_free_mib": min_free},
              "verdict": "PASS" if not problems else "FAIL " + "; ".join(problems)}
    record(result)
    print(f"[preflight] {gpu['name']} driver={gpu['driver']} "
          f"free={gpu['free_mib']}/{gpu['total_mib']} MiB -> {result['verdict']}",
          flush=True)
    if problems:
        if os.environ.get("SALAD_IMDS_REALLOCATE") == "1":
            try:
                req = urllib.request.Request(IMDS_URL, data=b"{}", method="POST",
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as r:
                    print(f"[preflight] IMDS reallocate -> HTTP {r.status}", flush=True)
            except Exception as e:
                print(f"[preflight] IMDS reallocate failed: {e}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
