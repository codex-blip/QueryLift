"""Starts the server of the demo for tests: the same settings as in app/server.py, on a free port."""
import importlib.util
import socket
import sys
import threading
import time
from contextlib import contextmanager

import pytest

from querylift.data import ROOT


def load_server():
    """app/server.py as a module. It is not part of the package."""
    pytest.importorskip("fastapi")
    if "server" not in sys.modules:
        spec = importlib.util.spec_from_file_location("server", ROOT / "app" / "server.py")
        sys.modules["server"] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules["server"]


@contextmanager
def running(app):
    """Gives the port. After the test the server must stop by itself."""
    uvicorn = pytest.importorskip("uvicorn")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="critical", timeout_graceful_shutdown=1, **load_server().SERVER))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive(), "the server did not start"
            time.sleep(0.02)
        yield port
    finally:
        server.should_exit = True
        thread.join(10)
    assert not thread.is_alive()
