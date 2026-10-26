#!/usr/bin/env python3
"""Run the adapter integration harness with installed Chrome, without npm."""
import functools
import http.server
import pathlib
import shutil
import subprocess
import tempfile
import threading
import sys

root = pathlib.Path(__file__).resolve().parents[1]
class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass
try:
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(QuietHandler, directory=str(root)))
except OSError as error:
    sys.exit(f'Cannot start localhost test server: {error}. Try tools/test_runtime.py on Linux with JavaScriptCore.')
threading.Thread(target=server.serve_forever, daemon=True).start()
chrome = shutil.which('google-chrome') or shutil.which('chromium') or shutil.which('chromium-browser')
if not chrome:
    sys.exit('Chrome/Chromium required; alternatively open tests/harness.html through a local HTTP server.')
try:
    with tempfile.TemporaryDirectory(prefix='figgie-test-') as profile:
        run = subprocess.run([chrome, '--headless', '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage',
                              '--no-first-run', '--no-default-browser-check', f'--user-data-dir={profile}',
                              '--virtual-time-budget=5000', '--dump-dom', f'http://127.0.0.1:{server.server_port}/tests/harness.html'],
                             capture_output=True, text=True, timeout=30)
        import html, re
        result = re.search(r'<pre id="result">(.*?)</pre>', run.stdout, re.S)
        output = html.unescape(result.group(1)) if result else run.stderr
        print(output)
        sys.exit(0 if result and 'ALL PASSED' in output else 1)
finally:
    server.shutdown()
