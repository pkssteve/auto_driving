import os
import socket
import sys
import time
from importlib.metadata import version

import carla

if version("carla") != "0.9.15":
    sys.exit("Expected CARLA Python client 0.9.15.")
port, simulator_pid, startup_timeout = map(int, sys.argv[1:])
deadline = time.monotonic() + startup_timeout
last_error = None
while time.monotonic() < deadline:
    try:
        os.kill(simulator_pid, 0)
    except ProcessLookupError:
        sys.exit("CARLA exited before RPC became ready. Inspect carla.log and carla-engine.log.")
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            pass
        client = carla.Client("127.0.0.1", port)
        client.set_timeout(2.0)
        server_version = client.get_server_version()
    except (OSError, RuntimeError) as error:
        last_error = error
        time.sleep(1)
        continue
    if server_version != "0.9.15":
        sys.exit(f"Unexpected simulator version: {server_version}")
    print(f"CARLA RPC ready: {server_version} at 127.0.0.1:{port}", flush=True)
    break
else:
    sys.exit(f"CARLA RPC on port {port} did not become ready within {startup_timeout} seconds. "
             f"Last error: {last_error}. Inspect carla.log and carla-engine.log.")
