"""Optional self-contained image origin for URL transport; base64 needs no server."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
import os
from pathlib import Path
import re
import shutil
from urllib.parse import unquote, urlsplit


def build_origin(directory, url_prefix, *, bind="127.0.0.1", port=38081):
    root = Path(directory).expanduser().resolve()
    prefix = str(url_prefix).strip("/")
    if not root.is_dir():
        raise ValueError("Image publish directory must exist")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", prefix):
        raise ValueError("Image URL prefix must be a nonempty URL-safe path segment")

    class Handler(BaseHTTPRequestHandler):
        # Close each connection: trailing empty chunked GET/HEAD bytes must not
        # become a bogus next request appended to the image response.
        protocol_version = "HTTP/1.0"

        def log_message(self, *args):
            pass  # Do not log the private access prefix.

        def do_GET(self):
            self._serve(head=False)

        def do_HEAD(self):
            self._serve(head=True)

        def _serve(self, *, head):
            self.close_connection = True
            path = unquote(urlsplit(self.path).path)
            if path == "/healthz":
                payload = b"ok\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if not head:
                    self.wfile.write(payload)
                return
            expected = "/" + prefix + "/"
            if not path.startswith(expected):
                self.send_error(404)
                return
            target = (root / path[len(expected):]).resolve()
            if (not target.is_relative_to(root) or not target.is_file()
                    or target.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".gif"}):
                self.send_error(404)
                return
            with target.open("rb") as source:
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(target.stat().st_size))
                self.send_header("Cache-Control", "public, max-age=31536000, immutable")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                if not head:
                    shutil.copyfileobj(source, self.wfile)

    server = ThreadingHTTPServer((bind, port), Handler)
    server.daemon_threads = True
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("server", "tunnel"))
    parser.add_argument("--directory", default=os.environ.get("EGO_IMAGE_DIR", "runs/image_cache"))
    parser.add_argument("--prefix-env", default="EGO_IMAGE_URL_PREFIX")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=38081)
    parser.add_argument("--cloudflared", default=os.environ.get("CLOUDFLARED_BIN") or shutil.which("cloudflared"))
    parser.add_argument("--token-env", default="EGO_CLOUDFLARE_TUNNEL_TOKEN")
    args = parser.parse_args()
    if args.component == "tunnel":
        if not args.cloudflared or not os.environ.get(args.token_env):
            parser.error("Set cloudflared executable and the selected tunnel-token environment variable")
        os.execvpe(args.cloudflared,
            [args.cloudflared, "tunnel", "--no-autoupdate", "--protocol", "http2", "run"],
            {**os.environ, "TUNNEL_TOKEN": os.environ[args.token_env]})
    prefix = os.environ.get(args.prefix_env)
    if not prefix:
        parser.error(f"Set {args.prefix_env}; the access prefix is not printed")
    Path(args.directory).expanduser().mkdir(parents=True, exist_ok=True)
    server = build_origin(args.directory, prefix, bind=args.host, port=args.port)
    print(f"Image-only origin listening on {args.host}:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
