import http.server
import importlib.util
import json
import pathlib
import socketserver
import threading
import time
import unittest

SOAK_PATH = pathlib.Path(__file__).resolve().parents[2] / "tools/deepseek41/soak.py"
spec = importlib.util.spec_from_file_location("ds41_soak", SOAK_PATH)
soak = importlib.util.module_from_spec(spec)
spec.loader.exec_module(soak)


class _MockSSEHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/health":
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt = req["messages"][0]["content"]
        if prompt == "malformed":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"data: {not-json}\n\ndata: [DONE]\n\n")
            self.wfile.flush()
            return
        if prompt == "timeout":
            time.sleep(1.5)
            self.send_response(200)
            self.end_headers()
            return
        if prompt == "http500":
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        chunks = [
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":""}}]}\n\n',
            b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":10,"completion_tokens":4}}\n\n',
            b'data: [DONE]\n\n',
        ]
        for ch in chunks:
            try:
                half = len(ch) // 2
                self.wfile.write(ch[:half])
                self.wfile.flush()
                time.sleep(0.01)
                self.wfile.write(ch[half:])
                self.wfile.flush()
            except BrokenPipeError:
                return


class _ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class SoakTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = _ThreadingServer(("127.0.0.1", 0), _MockSSEHandler)
        cls.port = cls.srv.server_address[1]
        cls.url = f"http://127.0.0.1:{cls.port}"
        cls.t = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.t.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def test_sse_split_and_empty_delta(self):
        r = soak.execute_chat_request(
            self.url,
            {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
            stream=True, ttft_timeout=5.0, idle_timeout=5.0, total_timeout=10.0,
        )
        self.assertEqual(r["http_status"], 200)
        self.assertIsNone(r["error"])
        self.assertTrue(r["done_seen"])
        self.assertEqual(r["completion_tokens"], 4)
        self.assertEqual(r["content_events"], 2)
        self.assertIsNotNone(r["first_reasoning_ms"])
        self.assertIsNotNone(r["first_content_ms"])
        self.assertGreaterEqual(r["first_content_ms"], r["first_reasoning_ms"])

    def test_abort_and_malformed_and_timeout(self):
        ab = soak.execute_chat_request(
            self.url,
            {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
            stream=True, ttft_timeout=5.0, idle_timeout=5.0, total_timeout=10.0,
            abort_after_content_events=1,
        )
        self.assertTrue(ab["aborted_expected"])
        self.assertIsNone(ab["error"])

        mf = soak.execute_chat_request(
            self.url,
            {"model": "m", "messages": [{"role": "user", "content": "malformed"}]},
            stream=True, ttft_timeout=5.0, idle_timeout=5.0, total_timeout=10.0,
        )
        self.assertEqual(mf["malformed_events"], 1)
        self.assertEqual(mf["error"], "malformed_sse_json")

        to = soak.execute_chat_request(
            self.url,
            {"model": "m", "messages": [{"role": "user", "content": "timeout"}]},
            stream=True, ttft_timeout=0.2, idle_timeout=0.2, total_timeout=0.5,
        )
        self.assertIn(to["error"], ("ttft_timeout", "total_timeout"))

        e5 = soak.execute_chat_request(
            self.url,
            {"model": "m", "messages": [{"role": "user", "content": "http500"}]},
            stream=True, ttft_timeout=5.0, idle_timeout=5.0, total_timeout=10.0,
        )
        self.assertEqual(e5["error"], "http_500")

    def test_delta_counters_pid_restart_and_missing(self):
        a = {"compute_pid": 100, "compute": {"stat": {"minflt": 10, "majflt": 2}, "io": {"read_bytes": 4096, "write_bytes": 0}}}
        b = {"compute_pid": 100, "compute": {"stat": {"minflt": 25, "majflt": 5}, "io": {"read_bytes": 8192, "write_bytes": 512}}}
        c = {"compute_pid": 200, "compute": {"stat": {"minflt": 5, "majflt": 0}, "io": {"read_bytes": 1024, "write_bytes": 0}}}
        self.assertEqual(soak.delta_counters(a, b, "compute"), {"minflt": 15, "majflt": 3, "read_bytes": 4096, "write_bytes": 512})
        self.assertEqual(soak.delta_counters(b, c, "compute"), {"minflt": None, "majflt": None, "read_bytes": None, "write_bytes": None})
        self.assertEqual(soak.delta_counters(None, b, "compute"), {"minflt": None, "majflt": None, "read_bytes": None, "write_bytes": None})

    def test_compare_summaries_and_mismatch(self):
        base = {
            "meta": {"devices": "0,1,2", "preset": "balanced", "workload_sha": "abc"},
            "by_label": {"short": {"count": 5, "ttft_ms": {"median": 100.0}, "total_ms": {"median": 200.0}}},
        }
        good = {
            "meta": {"devices": "0,1,2", "preset": "balanced", "workload_sha": "abc"},
            "by_label": {"short": {"count": 5, "ttft_ms": {"median": 105.0}, "total_ms": {"median": 210.0}}},
        }
        bad = {
            "meta": {"devices": "0,1,2", "preset": "balanced", "workload_sha": "abc"},
            "by_label": {"short": {"count": 5, "ttft_ms": {"median": 150.0}, "total_ms": {"median": 210.0}}},
        }
        mismatch = {
            "meta": {"devices": "0,1", "preset": "balanced", "workload_sha": "abc"},
            "by_label": {"short": {"count": 5, "ttft_ms": {"median": 100.0}, "total_ms": {"median": 200.0}}},
        }
        self.assertEqual(soak.compare_summaries(base, good)["status"], "pass")
        self.assertEqual(soak.compare_summaries(base, bad)["status"], "fail")
        self.assertEqual(soak.compare_summaries(base, mismatch)["status"], "incompatible")
        self.assertEqual(soak.compare_summaries(base, good, min_samples=10)["status"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
