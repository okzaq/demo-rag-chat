"""HTTPの受付・PDFの読み取り・回答生成の動作確認（APIキー不要）。

Claude API は手元の偽サーバーで置き換えるため、外部通信も課金も発生しない。
"""

import io
import json
import os
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402
from pypdf import PdfReader, PdfWriter  # noqa: E402

from app.main import MAX_PDF_BYTES, app  # noqa: E402

SAMPLE_PDF = Path(__file__).resolve().parent / "fixtures" / "sample.pdf"

client = TestClient(app)


@contextmanager
def _without_api_key():
    with patch.dict(os.environ):
        os.environ.pop("ANTHROPIC_API_KEY", None)
        yield


@contextmanager
def _fake_claude(text: str, status: int = 200, stop_reason: str = "end_turn"):
    """指定した本文を返す偽の Claude API。受け取ったリクエストのリストを渡す。"""
    received: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            received.append(body)
            payload = json.dumps({
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "test"},
                    {"type": "text", "text": text},
                ],
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {
        "ANTHROPIC_API_KEY": "dummy",
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{server.server_port}",
    }
    try:
        with patch.dict(os.environ, env):
            yield received
    finally:
        server.shutdown()
        server.server_close()


def test_index():
    assert client.get("/").status_code == 200


def _upload(content: bytes):
    return client.post("/api/upload-pdf", files={"file": ("保証.pdf", content, "application/pdf")})


def test_docs():
    assert client.get("/api/docs").json()


def test_upload_pdf_keeps_page_numbers():
    body = _upload(SAMPLE_PDF.read_bytes()).json()
    assert body["pages"] == 2
    assert [c["location"] for c in body["chunks"]] == ["p.1", "p.2"]
    assert "保証期間は1年" in body["chunks"][0]["text"]


def test_upload_rejects_invalid_pdf():
    assert _upload(b"hello").status_code == 400
    assert _upload(b"a" * (MAX_PDF_BYTES + 1)).status_code == 400


def test_upload_rejects_password_protected_pdf():
    writer = PdfWriter(clone_from=PdfReader(SAMPLE_PDF))
    writer.encrypt("secret", algorithm="RC4-128")
    protected = io.BytesIO()
    writer.write(protected)
    response = _upload(protected.getvalue())
    assert response.status_code == 400
    assert "パスワード付き" in response.json()["detail"]


def test_ask_without_api_key():
    with _without_api_key():
        body = client.post("/api/ask", json={"question": "保証期間は何年ですか"}).json()
    assert body["ai_used"] is False
    assert body["sources"]


def test_ask_answered_by_claude_with_uploaded_pdf():
    chunks = _upload(SAMPLE_PDF.read_bytes()).json()["chunks"]
    question = {"question": "架空製品の保証期間は何年ですか", "extra_chunks": chunks}
    with _fake_claude("1年です【1】") as received:
        body = client.post("/api/ask", json=question).json()
    assert body["ai_used"] is True
    assert body["answer"] == "1年です【1】"
    assert "架空製品の保証期間は1年" in received[0]["messages"][0]["content"]
    assert received[0]["model"] == "claude-haiku-5-5"


def test_ask_reports_failure_in_japanese():
    # APIのエラー・空の回答・回答の途中切れ・AIが回答を断った場合
    for answer, status, stop_reason in (
        ("", 401, "end_turn"),
        ("", 200, "end_turn"),
        ("保証期間は1年です。ただし", 200, "max_tokens"),
        ("保証期間は", 200, "refusal"),
    ):
        with _fake_claude(answer, status, stop_reason):
            response = client.post("/api/ask", json={"question": "保証期間は何年ですか"})
        assert response.status_code == 503
        assert "生成できませんでした" in response.json()["detail"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
    print("all tests passed")
