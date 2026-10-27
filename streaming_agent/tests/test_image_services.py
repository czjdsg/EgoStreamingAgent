import concurrent.futures
import socket
import tempfile
import threading
import unittest
from pathlib import Path

from streaming_agent.image_services import build_origin


class ImageOriginConnectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.image = bytes(range(256)) * 32
        (self.root / "frame.jpg").write_bytes(self.image)
        self.server = build_origin(self.root, "test-prefix", port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()

    def request(self, method, path, *, chunked=False):
        with socket.create_connection(self.server.server_address, timeout=3) as sock:
            headers = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n"
            if chunked:
                headers += "Transfer-Encoding: chunked\r\n"
            sock.sendall((headers + "\r\n" + ("0\r\n\r\n" if chunked else "")).encode())
            chunks = []
            while chunk := sock.recv(32768):
                chunks.append(chunk)
        return b"".join(chunks).split(b"\r\n\r\n", 1)

    def test_empty_chunked_get_has_no_error_html_after_body(self):
        header, body = self.request("GET", "/healthz", chunked=True)
        self.assertIn(b"200 OK", header)
        self.assertEqual(body, b"ok\n")

    def test_empty_chunked_head_remains_bodyless(self):
        header, body = self.request("HEAD", "/test-prefix/frame.jpg", chunked=True)
        self.assertIn(b"200 OK", header)
        self.assertIn(f"Content-Length: {len(self.image)}".encode(), header)
        self.assertEqual(body, b"")

    def test_concurrent_image_fetches_preserve_exact_bytes(self):
        def fetch(i):
            header, body = self.request("GET", "/test-prefix/frame.jpg", chunked=bool(i % 2))
            self.assertIn(b"200 OK", header)
            self.assertIn(b"public, max-age=31536000, immutable", header)
            self.assertEqual(body, self.image)
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(fetch, range(64)))

    def test_access_prefix_and_directory_listing_stay_protected(self):
        for path in ["/frame.jpg", "/test-prefix/"]:
            header, _ = self.request("GET", path)
            self.assertIn(b"404", header)

    def test_encoded_parent_path_cannot_escape_publish_directory(self):
        header, _ = self.request("GET", "/test-prefix/%2e%2e/not-in-pool.jpg")
        self.assertIn(b"404", header)

    def test_symlink_cannot_publish_a_file_outside_pool(self):
        with tempfile.TemporaryDirectory() as outside:
            target = Path(outside) / "outside.jpg"
            target.write_bytes(b"SCRIPTED private outside-pool fixture")
            (self.root / "link.jpg").symlink_to(target)
            header, _ = self.request("GET", "/test-prefix/link.jpg")
            self.assertIn(b"404", header)


if __name__ == "__main__":
    unittest.main()
