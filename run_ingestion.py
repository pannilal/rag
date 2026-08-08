"""One-click launcher for the standalone Ask AgPulse ingestion app."""

from __future__ import annotations

import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
APP_PATH = ROOT / "commodity_rag" / "ingestion_app.py"
URL = "http://localhost:8502"


def main() -> int:
    if not APP_PATH.exists():
        print(f"Could not find the ingestion app at: {APP_PATH}")
        input("Press Enter to exit...")
        return 1

    streamlit_executable = shutil.which("streamlit")
    command = [streamlit_executable, "run", str(APP_PATH), "--server.port", "8502"] if streamlit_executable else [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.port",
        "8502",
    ]

    print("Starting Ask AgPulse Data Ingestion...")
    print(f"URL: {URL}")
    print("Keep this window open while using the ingestion app.")
    print()

    try:
        webbrowser.open(URL)
        return subprocess.call(command, cwd=ROOT)
    except KeyboardInterrupt:
        print("\nCommodity Data Ingestion stopped.")
        return 0
    except Exception as exc:
        print(f"Failed to start the ingestion app: {exc}")
        input("Press Enter to exit...")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
