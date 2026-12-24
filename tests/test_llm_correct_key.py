"""llm_correct_lines must send the Gemini key in a header, never in the URL.
Run: python tests/test_llm_correct_key.py (or pytest if installed)."""
import os, sys, types
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
for name in ("numpy", "soundfile", "uvicorn", "faster_whisper", "db", "embedder", "ui"):
    m = types.ModuleType(name)
    m.WhisperModel = m.Database = m.Embedder = object
    sys.modules.setdefault(name, m)
os.environ.setdefault("LLM_CORRECTION_ENABLED", "1")
import tempfile
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())
os.environ.setdefault("MODELS_DIR", tempfile.mkdtemp())
import httpx
import main
import summariser

KEY = "SECRET-TEST-KEY"


def _run(statuses):
    seen = []

    def handler(req):
        seen.append(req)
        st = statuses[min(len(seen) - 1, len(statuses) - 1)]
        if st != 200:
            return httpx.Response(st, json={})
        body = {"candidates": [{"content": {"parts": [{"text": '["hello"]'}]}}]}
        return httpx.Response(200, json=body)

    real = httpx.Client
    with mock.patch.object(main, "LLM_CORRECTION_ENABLED", True), \
         mock.patch.object(summariser, "GEMINI_API_KEY", KEY, create=True), \
         mock.patch.object(main.time, "sleep"), \
         mock.patch.object(main.httpx, "Client",
                           lambda **kw: real(transport=httpx.MockTransport(handler), **kw)):
        out = main.llm_correct_lines(["helo"])
    return out, seen


def test_key_in_header_not_url():
    out, seen = _run([200])
    assert out == ["hello"]
    assert KEY not in str(seen[0].url)
    assert seen[0].headers["x-goog-api-key"] == KEY


def test_retries_transient():
    out, seen = _run([503, 429, 200])
    assert out == ["hello"] and len(seen) == 3


def test_failure_keeps_raw_and_does_not_log_key():
    import io, logging
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    main.log.addHandler(h)
    try:
        out, seen = _run([503])
    finally:
        main.log.removeHandler(h)
    assert out == ["helo"] and len(seen) == 4
    assert KEY not in buf.getvalue()


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
