"""Single-command launcher for the PS03 Adaptive Traffic Signal Simulator.

Run directly with:
    python run.py
or double-click `run.bat` on Windows.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import web_server


def _open_browser_soon(url: str, delay: float = 0.8) -> None:
    time.sleep(delay)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Start PS03 Adaptive Traffic Signal Simulator")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Start server without opening browser")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 60, flush=True)
    print("PS03 Adaptive Traffic Signal Simulator", flush=True)
    print(f"URL: {url}", flush=True)
    print("Editable Algorithm Files:", flush=True)
    print("  1. algorithm_1_best.py   (Time-of-Day Adaptive Algorithm)", flush=True)
    print("  2. algorithm_2_custom.py (Adaptive Green Wave: J1-J5 + Office Progression)", flush=True)
    print("  3. algorithm_3_custom.py (Blank Starter - Custom Algorithm 3)", flush=True)
    print("=" * 60, flush=True)

    if not args.no_browser:
        threading.Thread(target=_open_browser_soon, args=(url,), daemon=True).start()

    web_server.run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
