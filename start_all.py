"""Single cross-platform launcher for all 4 Deep Research Engine services.

Starts in dependency order:
  1. mcp-server    (:8001) — arXiv, GitHub, SEC EDGAR, Tavily MCP plugins
  2. a2a-server    (:8002) — Domain sub-agents + MCPPluginManager + Kafka publisher
  3. orchestrator  (:8000) — FastAPI orchestrator (Windows SelectorEventLoop safe)
  4. streamlit UI  (:8501) — Isolated pure-Python HTTP UI

Usage:
    uv run --extra ui python start_all.py
    uv run --extra ui python start_all.py --with-docker
    uv run --extra ui python start_all.py --no-ui
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass
class ServiceSpec:
    name: str
    cmd: list[str]
    cwd: Path
    port: int
    env: dict[str, str] | None = None


def _stream_output(name: str, proc: subprocess.Popen[str]) -> None:
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(f"[{name}] {line}")
        sys.stdout.flush()


def _wait_for_port(port: int, timeout: float = 25.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.3)
    return False


def _stop_all(procs: list[tuple[str, subprocess.Popen[str]]]) -> None:
    for name, proc in reversed(procs):
        if proc.poll() is None:
            print(f"[launcher] Stopping {name} (pid={proc.pid})...")
            proc.terminate()
    deadline = time.monotonic() + 5.0
    for name, proc in reversed(procs):
        remaining = max(0.2, deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            print(f"[launcher] Force-killing {name} (pid={proc.pid})...")
            proc.kill()


def _build_services(*, include_ui: bool, orchestrator_port: int) -> list[ServiceSpec]:
    py = sys.executable
    services = [
        ServiceSpec(
            name="mcp",
            cmd=[py, "main.py"],
            cwd=ROOT / "mcp-server",
            port=8001,
        ),
        ServiceSpec(
            name="a2a",
            cmd=[py, "-m", "a2a_server.main"],
            cwd=ROOT / "a2a-server",
            port=8002,
        ),
        ServiceSpec(
            name="orch",
            cmd=[py, "main.py"],
            cwd=ROOT,
            port=orchestrator_port,
        ),
    ]
    if include_ui:
        ui_env = {**os.environ, "ORCHESTRATOR_URL": f"http://localhost:{orchestrator_port}"}
        services.append(
            ServiceSpec(
                name="ui",
                cmd=[
                    py,
                    "-m",
                    "streamlit",
                    "run",
                    "ui/app.py",
                    "--server.port",
                    "8501",
                    "--server.headless",
                    "true",
                ],
                cwd=ROOT,
                port=8501,
                env=ui_env,
            )
        )
    return services


def main() -> int:
    parser = argparse.ArgumentParser(description="Start all Deep Research Engine services.")
    parser.add_argument(
        "--with-docker",
        action="store_true",
        help="Run `docker compose up -d` (Postgres + Kafka + Kafka UI) before starting Python services.",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Start only the 3 backend services (skip Streamlit UI).",
    )
    args = parser.parse_args()

    if args.with_docker:
        print("[launcher] Starting Docker Compose (Postgres, Kafka, Kafka UI)...")
        result = subprocess.run(["docker", "compose", "up", "-d"], cwd=ROOT, check=False)
        if result.returncode != 0:
            print("[launcher] docker compose up -d failed.", file=sys.stderr)
            return result.returncode
        time.sleep(3.0)

    services = _build_services(include_ui=not args.no_ui, orchestrator_port=8000)
    procs: list[tuple[str, subprocess.Popen[str]]] = []
    threads: list[threading.Thread] = []

    def _handle_sig(*_args) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    try:
        for spec in services:
            print(f"[launcher] Starting {spec.name} on :{spec.port}...")
            env = spec.env or {**os.environ, "PYTHONUNBUFFERED": "1"}
            env.setdefault("PYTHONUNBUFFERED", "1")
            proc = subprocess.Popen(
                spec.cmd,
                cwd=str(spec.cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            procs.append((spec.name, proc))
            t = threading.Thread(target=_stream_output, args=(spec.name, proc), daemon=True)
            t.start()
            threads.append(t)

            # Wait for MCP plugin server before A2A connects to it on boot.
            if spec.name == "mcp":
                if _wait_for_port(spec.port, timeout=25.0):
                    print(f"[launcher] {spec.name} ready on :{spec.port}")
                else:
                    print(f"[launcher] Warning: {spec.name} did not open :{spec.port} in time")

        print("\n[launcher] All services launched:")
        print("  • MCP Plugin Server : http://localhost:8001  (/plugins, /arxiv/mcp, /github/mcp, /sec/mcp, /tavily/mcp)")
        print("  • A2A Sub-Agent     : http://localhost:8002  (/agent, /plugins)")
        print("  • Orchestrator API  : http://localhost:8000  (/docs)")
        if not args.no_ui:
            print("  • Streamlit UI      : http://localhost:8501")
        print("Press Ctrl+C to stop all services.\n")

        while True:
            for name, proc in procs:
                code = proc.poll()
                if code is not None:
                    print(f"[launcher] Service '{name}' exited with code {code}. Shutting down...")
                    return code
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[launcher] Shutdown requested.")
        return 0
    finally:
        _stop_all(procs)
        print("[launcher] All services stopped.")


if __name__ == "__main__":
    raise SystemExit(main())
