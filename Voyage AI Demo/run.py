"""
Convenience launcher: starts the FastAPI service and the Streamlit UI
together, waits for the API to report healthy, and shuts both down
cleanly on Ctrl+C. Exists so a live demo only needs one command instead of
two terminals.

Usage:
    python run.py
"""
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

from config import API_BASE_URL, API_HOST, API_PORT, STREAMLIT_PORT

HEALTH_URL = f"{API_BASE_URL}/health"
HEALTH_TIMEOUT_SECONDS = 30


def _wait_for_api(timeout_seconds: int = HEALTH_TIMEOUT_SECONDS) -> bool:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.5)
    return False


def main() -> None:
    api_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api.main:app",
            "--host",
            API_HOST,
            "--port",
            str(API_PORT),
        ]
    )

    print(f"Starting API at http://localhost:{API_PORT} ...")
    if _wait_for_api():
        print(f"API is up — docs at http://localhost:{API_PORT}/docs")
    else:
        print(
            f"Warning: API did not report healthy within {HEALTH_TIMEOUT_SECONDS}s — "
            "check MONGODB_URI / VOYAGE_API_KEY in .env. Continuing anyway."
        )

    print(f"Starting Streamlit UI at http://localhost:{STREAMLIT_PORT} ...")
    ui_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.port",
            str(STREAMLIT_PORT),
        ]
    )

    def shutdown(*_args) -> None:
        print("\nShutting down...")
        for proc in (ui_proc, api_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (ui_proc, api_proc):
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Block until either process exits on its own (e.g. a crash), then tear
    # down the other one too rather than leaving an orphaned process.
    while True:
        if api_proc.poll() is not None or ui_proc.poll() is not None:
            shutdown()
        time.sleep(1)


if __name__ == "__main__":
    main()
