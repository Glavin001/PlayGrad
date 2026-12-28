import threading
from urllib.request import urlopen
from urllib.error import HTTPError

import pytest
from playgrad import viewer, runtime


def test_viewer_report_allowlist():
    with viewer.server(runtime.THRUST, "127.0.0.1", 0) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{http.server_port}"
        try:
            for url, path in viewer.PUBLICATIONS.items():
                with urlopen(base+url, timeout=5) as r:
                    assert r.read()==path.read_bytes()
                    assert r.headers.get_content_type()==("text/html" if url.endswith(".html") else "application/json")
            for url in ("/modal/billing.json", "/reports/coverage.json", "/../GOAL.md", "/%2e%2e/GOAL.md"):
                with pytest.raises(HTTPError) as error:
                    urlopen(base+url, timeout=5)
                assert error.value.code==404
        finally:
            http.shutdown()
