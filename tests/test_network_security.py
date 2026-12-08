import os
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


def test_local_proxy_defaults_preserve_redirect_and_explicit_proxy_routing(monkeypatch):
    from urllib.request import build_opener

    from lmem.network import LoopbackProxyHandler, openai_http_client
    from systems.health import get_embedding_health

    remote = "http://lmem-endpoint.invalid/health"
    proxy_requests = []

    class OriginHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/remote/health":
                self.send_response(302)
                self.send_header("Location", remote)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"direct")

        def log_message(self, *_args):
            pass

    class ProxyHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            proxy_requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"proxied")

        def log_message(self, *_args):
            pass

    with (
        ThreadingHTTPServer(("127.0.0.1", 0), OriginHandler) as origin,
        ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler) as proxy,
    ):
        workers = [threading.Thread(target=s.serve_forever, daemon=True) for s in (origin, proxy)]
        for worker in workers:
            worker.start()
        try:
            base = f"http://127.0.0.1:{origin.server_port}"
            proxy_url = f"http://127.0.0.1:{proxy.server_port}"
            monkeypatch.setenv("HTTP_PROXY", proxy_url)
            monkeypatch.setenv("http_proxy", proxy_url)
            monkeypatch.delenv("NO_PROXY", raising=False)
            monkeypatch.delenv("no_proxy", raising=False)
            monkeypatch.delenv("REQUEST_METHOD", raising=False)
            assert get_embedding_health(base, 3).content == b"direct"
            assert get_embedding_health(f"{base}/remote", 3).content == b"proxied"
            with build_opener(LoopbackProxyHandler()).open(f"{base}/remote/health", timeout=3) as response:
                assert response.read() == b"proxied"
            with openai_http_client() as client:
                assert client.get(f"{base}/health", timeout=3).content == b"direct"
            assert proxy_requests == [remote, remote]

            monkeypatch.setenv("NO_PROXY", "another-endpoint.invalid")
            assert get_embedding_health(base, 3).content == b"proxied"
            with build_opener(LoopbackProxyHandler()).open(f"{base}/health", timeout=3) as response:
                assert response.read() == b"proxied"
            with openai_http_client() as client:
                assert client.get(f"{base}/health", timeout=3).content == b"proxied"
            assert proxy_requests[-3:] == [f"{base}/health"] * 3
        finally:
            for server in (origin, proxy):
                server.shutdown()
            for worker in workers:
                worker.join()


@pytest.mark.parametrize("configured_bypass", [None, "127.0.0.1,explicit-bypass.invalid"])
def test_gradio_startup_keeps_loopback_access_with_proxy(monkeypatch, configured_bypass):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("GRADIO_SSR_MODE", "False")
    gradio = pytest.importorskip("gradio")
    from lmem.ui.app import launch
    from systems.interactive import InteractiveMemory

    observed_bypass = []
    actual_launch = gradio.Blocks.launch

    def launch_without_browser(self, **kwargs):
        observed_bypass.append(os.environ.get("NO_PROXY"))
        kwargs.update(inbrowser=False, quiet=True, prevent_thread_lock=True, server_port=None)
        return actual_launch(self, **kwargs)

    monkeypatch.setattr(gradio.Blocks, "launch", launch_without_browser)
    proxy_requests = []

    class RejectProxy(BaseHTTPRequestHandler):
        def do_GET(self):
            proxy_requests.append(self.path)
            self.send_error(502)

        do_HEAD = do_GET

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), RejectProxy) as proxy:
        worker = threading.Thread(target=proxy.serve_forever, daemon=True)
        worker.start()
        try:
            proxy_url = f"http://127.0.0.1:{proxy.server_port}"
            monkeypatch.setenv("HTTP_PROXY", proxy_url)
            monkeypatch.setenv("http_proxy", proxy_url)
            monkeypatch.delenv("REQUEST_METHOD", raising=False)
            monkeypatch.delenv("NO_PROXY", raising=False)
            monkeypatch.delenv("no_proxy", raising=False)
            if configured_bypass is not None:
                monkeypatch.setenv("NO_PROXY", configured_bypass)
            with InteractiveMemory(store_path=":memory:") as memory:
                launch(memory)
            assert not proxy_requests
            assert os.environ.get("NO_PROXY") == configured_bypass
            if configured_bypass is None:
                assert "no_proxy" not in os.environ
                assert "127.0.0.1" in observed_bypass[0].split(",")
            else:
                assert observed_bypass == [configured_bypass]
        finally:
            proxy.shutdown()
            worker.join()
