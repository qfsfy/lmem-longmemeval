import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest


def test_rest_requires_token_for_non_loopback(monkeypatch):
    pytest.importorskip("uvicorn")
    pytest.importorskip("fastapi")
    from lmem.agent_api import create_server

    monkeypatch.setenv("LMEM_API_TOKEN", " ")
    for host in ("0.0.0.0", "::", "192.0.2.4", "example.invalid"):
        with pytest.raises(ValueError, match="LMEM_API_TOKEN"):
            create_server(object(), host, 8001)


def test_rest_port_host_origin_and_auth_guards(monkeypatch):
    testclient = pytest.importorskip("fastapi.testclient")
    pytest.importorskip("uvicorn")
    from lmem.agent_api import create_server

    monkeypatch.setenv("LMEM_API_TOKEN", "fixture-rest-token")
    monkeypatch.setenv("LMEM_API_PORT", "9000")
    memory = SimpleNamespace(stats=lambda: {"cards": 0})
    local = create_server(memory, "127.0.0.1", 8001)
    remote = create_server(memory, "0.0.0.0", 8002)
    headers = {"Authorization": "Bearer fixture-rest-token"}
    with testclient.TestClient(local.config.app, base_url="http://127.0.0.1:8001") as client:
        assert client.get("/stats").status_code == 401
        assert client.get("/stats", headers=headers).json() == {"cards": 0}
        assert client.get("/stats", headers={**headers, "Host": "testserver"}).status_code == 403
        assert client.get("/stats", headers={**headers, "Origin": "null"}).status_code == 403
    with testclient.TestClient(remote.config.app, base_url="http://192.0.2.4:8002") as client:
        assert client.get("/stats").status_code == 401
        assert client.get("/stats", headers=headers).json() == {"cards": 0}


@pytest.mark.parametrize("host,share", [("0.0.0.0", False), ("127.0.0.1", True)])
def test_gradio_requires_both_credentials_for_non_local_access(monkeypatch, host, share):
    from lmem.ui.app import launch

    monkeypatch.setenv("LMEM_UI_USERNAME", "fixture-ui-user")
    monkeypatch.delenv("LMEM_UI_PASSWORD", raising=False)
    with pytest.raises(ValueError, match="LMEM_UI_USERNAME and LMEM_UI_PASSWORD"):
        launch(object(), host=host, share=share)


def test_gradio_passes_auth_to_server(monkeypatch):
    gradio = pytest.importorskip("gradio")
    from lmem.ui.app import launch
    from systems.interactive import InteractiveMemory

    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("LMEM_UI_USERNAME", "fixture-ui-user")
    monkeypatch.setenv("LMEM_UI_PASSWORD", "fixture-ui-password")
    launched = []
    monkeypatch.setattr(gradio.Blocks, "launch", lambda self, **kwargs: launched.append(kwargs))
    with InteractiveMemory() as memory:
        launch(memory, share=True)
    assert launched[0]["auth"] == ("fixture-ui-user", "fixture-ui-password")
    assert launched[0]["show_error"] is False


def test_embedding_health_probes_reject_non_http_urls(tmp_path):
    from systems.embedders import embed_server_alive
    from systems.health import check_embed

    (tmp_path / "health").write_text("probe fixture", encoding="utf-8")
    base = tmp_path.as_uri()
    assert embed_server_alive(base) is False
    assert check_embed(base).status == "network_error"


def test_embedding_health_probes_follow_only_http_redirects(tmp_path):
    from systems.embedders import embed_server_alive
    from systems.health import check_embed

    fixture_file = tmp_path / "health"
    fixture_file.write_text("probe fixture", encoding="utf-8")
    redirects = {"/redirect/health": "/health",
                 "/redirect-to-file/health": fixture_file.as_uri()}

    class ProbeHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in redirects:
                self.send_response(302)
                self.send_header("Location", redirects[self.path])
            elif self.path == "/redirect-to-websocket/health":
                self.send_response(302)
                self.send_header("Location", f"ws://{self.headers['Host']}/health")
            else:
                self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), ProbeHandler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            assert embed_server_alive(f"{base}/redirect") is True
            assert check_embed(f"{base}/redirect").status == "ok"
            assert embed_server_alive(f"{base}/redirect-to-file") is False
            assert check_embed(f"{base}/redirect-to-file").status == "network_error"
            assert embed_server_alive(f"{base}/redirect-to-websocket") is False
            assert check_embed(f"{base}/redirect-to-websocket").status == "network_error"
            ws_base = base.replace("http://", "ws://")
            assert embed_server_alive(ws_base) is False
            assert check_embed(ws_base).status == "network_error"
        finally:
            server.shutdown()
            worker.join()
