"""Install a wheel into a fresh venv and exercise its real product entrypoints.

Run after ``python -m build --wheel``. The smoke child uses isolated Python from
an unrelated working directory, without PYTHONPATH or editable-install support.
Only Mock/none paths run; no model or dataset downloads are involved.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv


SMOKE = r'''
import asyncio
import importlib.metadata
import importlib.resources
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import threading
import urllib.request

root = Path.cwd()
# Inherited developer connections must not influence the clean installation.
for key in list(os.environ):
    if key.startswith("LMEM_"):
        os.environ.pop(key)
os.environ.update(LMEM_LLM="mock", LMEM_EMBED="none", EMBED_BACKEND="none",
                  LMEM_DATA_DIR=str(root / "state"),
                  LMEM_LISTEN_DIR=str(root / "listener"),
                  LMEM_ASSET_ROOT=str(root / "assets"), PYTHONIOENCODING="utf-8")
import lmem
import systems.interactive
prefix = Path(sys.prefix).resolve()
for module in (lmem, systems.interactive):
    assert Path(module.__file__).resolve().is_relative_to(prefix), module.__file__
assets = importlib.resources.files("lmem").joinpath("webui")
for name in ("index.html", "app.js", "dial.js", "fx.js", "endfield.css", "fonts.css",
             "lmem.css", "memory-stack.svg", "contours/contour-a.svg", "contours/contour-b.svg"):
    assert assets.joinpath(name).is_file(), name
resources = importlib.resources.files("lmem")
from lmem import apiprofiles, settings
from lmem.protocols import LLM_PROTOCOLS, API_EMBED_TIERS
packaged_schema = json.loads(resources.joinpath("schemas/config.schema.json").read_text("utf-8"))
assert packaged_schema == settings.schema_document()
assert apiprofiles.default_profile().protocol == "mock"
assert settings.default_document()["embedding"]["tier"] == "none"
assert {p.protocol for p in apiprofiles.PRESETS} == set(LLM_PROTOCOLS)
assert {p["tier"] for p in apiprofiles.EMBED_PRESETS} == set(API_EMBED_TIERS)
for name in ("schemas/config.schema.json", "presets/bge16.json", "assets/lmem.ico",
             "assets/isla-avatar.png", "assets/lmem-isla.ico",
             "assets/isla-avatar-v2.png", "assets/lmem-isla-v2.ico",
             "assets/fonts/Saira-w112-400.ttf", "assets/fonts/OFL-Saira.txt"):
    assert resources.joinpath(name).is_file(), name
entries = {p.name for p in importlib.metadata.distribution("lmem").entry_points}
assert {"lmem", "lmem-mcp", "lmem-desktop"} <= entries
scripts = Path(sysconfig.get_path("scripts"))
suffix = ".exe" if os.name == "nt" else ""
def cli(name, *args):
    result = subprocess.run([str(scripts / (name + suffix)), *args],
                            capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, (result.stdout, result.stderr)
    return result.stdout
assert "ingest" in cli("lmem", "--help")
assert cli("lmem", "--version").strip() == "lmem " + importlib.metadata.version("lmem")
configuration = root / "configuration" / "shared.json"
cli("lmem", "--config", str(configuration), "config", "init")
cli("lmem", "--config", str(configuration), "config", "set", "storage.path",
    json.dumps("../memory.sqlite3"))
cli("lmem", "--config", str(configuration), "config", "set", "listener.rounds_per_store", "9")
cli("lmem", "--config", str(configuration), "config", "validate")
schema = json.loads(cli("lmem", "config", "schema"))
assert "2020-12" in schema["$schema"] and "listener" in schema["properties"]
document = json.loads(cli("lmem", "--config", str(configuration), "config", "show"))
assert document["listener"]["rounds_per_store"] == 9
assert document["embedding"]["tier"] == "none"
data = json.loads(cli("lmem", "--config", str(configuration), "ingest",
                      "I live in Beijing.", "--date", "2026-11-02", "--conversation-id", "wheel"))
assert data["sessions"] == 1 and data["cards"] > 0
assert (root / "memory.sqlite3").is_file()
assert json.loads(cli("lmem-mcp", "--config", str(configuration), "--selfcheck"))["ok"] is True

# Exercise the actual stdio transport and tool dispatch, not just registration.
async def mcp_roundtrip():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=str(scripts / ("lmem-mcp" + suffix)),
                                   args=["--config", str(configuration)],
                                   env=dict(os.environ), cwd=str(root))
    with (root / "mcp-stderr.log").open("w", encoding="utf-8") as errors:
        async with stdio_client(params, errlog=errors) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                names = {tool.name for tool in (await session.list_tools()).tools}
                assert {"add_memory", "search_memory", "memory_stats"} <= names
                async def call(name, arguments=None):
                    result = await session.call_tool(name, arguments or {})
                    assert not result.isError, result
                    return "\n".join(getattr(part, "text", "") for part in result.content)
                stats = await call("memory_stats")
                assert "llm=mock" in stats and "embed=none" in stats, stats
                # CLI and MCP must open the same configured database.
                found = json.loads(await call("search_memory", {"query": "Beijing"}))
                assert any("Beijing" in row["content"] for row in found["results"])
                await call("add_memory", {"text": "I like jasmine tea.",
                           "date": "2026-11-03", "conversation_id": "wheel-mcp"})
                found = json.loads(await call("search_memory", {"query": "jasmine tea"}))
                assert any("jasmine" in row["content"] for row in found["results"])
try:
    asyncio.run(asyncio.wait_for(mcp_roundtrip(), timeout=60))
except BaseException:
    print((root / "mcp-stderr.log").read_text(encoding="utf-8"), file=sys.stderr)
    raise

# Desktop and its HTTP configuration editor use the same CLI-created document.
from lmem import desktop
desktop.STATE = desktop.State(config_path=configuration)
assert Path(desktop.STATE.store_path) == root / "memory.sqlite3"
server = desktop._NoReuseServer(("127.0.0.1", 0), desktop.make_handler())
desktop._bound_port[0] = server.server_address[1]
worker = threading.Thread(target=server.serve_forever, daemon=True)
worker.start()
try:
    base = f"http://127.0.0.1:{server.server_address[1]}"
    for path in ("/", "/app.js", "/endfield.css", "/fonts.css", "/lmem.css",
                 "/contours/contour-a.svg", "/contours/contour-b.svg", "/assets/lmem.ico",
                 "/assets/isla-avatar.png", "/assets/lmem-isla.ico",
                 "/assets/isla-avatar-v2.png", "/assets/lmem-isla-v2.ico",
                 "/assets/fonts/Saira-w112-400.ttf"):
        with urllib.request.urlopen(base + path, timeout=10) as response:
            assert response.status == 200 and response.read(), path
    def post(path, payload):
        request = urllib.request.Request(base + path, json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            assert response.status == 200
            return json.loads(response.read())
    with urllib.request.urlopen(base + "/api/config", timeout=10) as response:
        snapshot = json.loads(response.read())
    assert snapshot["document"]["listener"]["rounds_per_store"] == 9
    snapshot["document"]["listener"]["rounds_per_store"] = 12
    post("/api/config", {"document": snapshot["document"], "revision": snapshot["revision"]})
    updated = json.loads(cli("lmem", "--config", str(configuration), "config", "show"))
    assert updated["listener"]["rounds_per_store"] == 12
    database = root / "memory.sqlite3"
    before_trial = database.read_bytes()
    trial = post("/api/try-offline", {})
    assert trial["query"] in trial["result"] and database.read_bytes() == before_trial
    with urllib.request.urlopen(base + "/api/state", timeout=10) as response:
        assert not json.loads(response.read())["running"]
    saved = post("/api/note", {"text": "Wednesday: collect the sunflower print."})
    assert saved["status"] == "inserted" and saved["persistent"], saved
    with urllib.request.urlopen(base + "/api/state", timeout=10) as response:
        started = json.loads(response.read())
    assert started["llm"] == "mock" and started["embed"].startswith("none"), started
    with urllib.request.urlopen(base + "/api/records?q=sunflower", timeout=10) as response:
        matches = json.loads(response.read())["rows"]
        assert any(row["id"] == saved["id"] for row in matches), matches
    added = post("/api/ingest", {"text": "I like coffee.",
                                "conversation_id": "wheel-desktop"})
    assert added["sessions"] == 1 and added["cards"] > started["cards"], added
    with urllib.request.urlopen(base + "/api/records?q=coffee", timeout=10) as response:
        assert "coffee" in response.read().decode("utf-8")
    with urllib.request.urlopen(base + "/api/records?q=Beijing", timeout=10) as response:
        assert "Beijing" in response.read().decode("utf-8")
finally:
    server.shutdown()
    server.server_close()
    worker.join(timeout=5)
    desktop.STATE.close()
    assert desktop.STATE.memory is None
print("Installed wheel: shared JSON, CLI ingest, MCP stdio tools, desktop HTTP and shared store passed.")
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-dir", type=Path, default=Path("dist"))
    parser.add_argument("--wheelhouse", type=Path,
                        help="Local dependency wheels, including pip>=26.2; disables package-index access")
    parser.add_argument("--temp-root", type=Path,
                        help="Parent for the disposable installation and foreign working directory")
    args = parser.parse_args()
    wheels = list(args.wheel_dir.resolve().glob("lmem-*.whl"))
    if len(wheels) != 1:
        parser.error(f"expected exactly one lmem wheel, found {len(wheels)}")
    with tempfile.TemporaryDirectory(prefix="lmem-wheel-", dir=args.temp_root) as directory:
        root = Path(directory).resolve()
        environment = root / "env"
        venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        command = [str(python), "-m", "pip", "install"]
        if args.wheelhouse:
            command.extend(["--no-index", "--find-links", str(args.wheelhouse.resolve())])
        subprocess.run([*command, "--upgrade", "pip>=26.2"], check=True, timeout=600)
        subprocess.run([*command, str(wheels[0]) + "[mcp,api]"], check=True, timeout=600)
        outside = root / "outside checkout"
        outside.mkdir()
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        subprocess.run([str(python), "-I", "-c", SMOKE], cwd=outside, env=env, check=True, timeout=180)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
