"""Pass an authorized Hugging Face credential to A6000 through SSH stdin."""

import base64
import getpass
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys


if not sys.stdin.isatty():
    raise SystemExit("A secure interactive input is required")

source_file = Path(__file__).with_name("egolongqa-download-remote.py")
source = source_file.read_bytes()
compile(source, str(source_file), "exec")
bootstrap = """
import base64
import json
import sys
payload = json.load(sys.stdin)
scope = {'__name__': 'egolongqa_download'}
exec(compile(base64.b64decode(payload['script']), 'egolongqa_download.py', 'exec'), scope)
try:
    scope['dispatch'](payload.pop('token'))
except Exception as error:
    print(json.dumps({'phase': 'authorization_or_setup_failed', **scope['safe_error'](error)}), flush=True)
    raise SystemExit(2)
"""

token = getpass.getpass("READY_HF_INPUT (hidden): ")
if not re.fullmatch(r"hf_[A-Za-z0-9]{20,128}", token):
    raise SystemExit("Unrecognized Hugging Face credential format")
payload = json.dumps({"script": base64.b64encode(source).decode("ascii"), "token": token}).encode()
command = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=16", "-o", "ConnectionAttempts=1", "A6000",
           "/mnt/lc_share/czj/streaming-video-repro/envs/joyai/bin/python", "-B", "-u", "-c", shlex.quote(bootstrap)]
raise SystemExit(subprocess.run(command, input=payload, timeout=50).returncode)
