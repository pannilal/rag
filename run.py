"""One-click launcher for the offline Ask AgPulse Streamlit app.

Double-click this file on Windows, or run:

    python run.py

The launcher starts Streamlit for commodity_rag/app.py and opens the browser.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
APP_PATH = ROOT / "commodity_rag" / "app.py"
URL = "http://localhost:8501"


def main() -> int:
    if not APP_PATH.exists():
        print(f"Could not find the Streamlit app at: {APP_PATH}")
        input("Press Enter to exit...")
        return 1

    streamlit_executable = shutil.which("streamlit")
    command = [streamlit_executable, "run", str(APP_PATH), "--server.port", "8501"] if streamlit_executable else [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.port",
        "8501",
    ]

    print("Starting Ask AgPulse Offline Analyst...")
    print(f"App: {APP_PATH}")
    print(f"URL: {URL}")
    print()
    print("Keep this window open while using the app.")
    print("Press Ctrl+C here to stop it.")
    print()

    try:
        webbrowser.open(URL)
        return subprocess.call(command, cwd=ROOT)
    except KeyboardInterrupt:
        print("\nAsk AgPulse Offline Analyst stopped.")
        return 0
    except Exception as exc:
        print(f"Failed to start the app: {exc}")
        print()
        print("Make sure dependencies are installed:")
        print(r"  pip install -r commodity_rag\requirements.txt")
        input("Press Enter to exit...")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
