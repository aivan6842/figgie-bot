#!/usr/bin/env python3
"""Run both simulated browser test pages with installed Chrome/Chromium."""
import functools
import html
import http.server
import pathlib
import re
import shutil
import subprocess
import tempfile
import threading
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGES = ('adapter.html', 'relay.html')


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def main():
    chrome = shutil.which('google-chrome') or shutil.which('chromium') or shutil.which('chromium-browser')
    if not chrome:
        sys.exit('Chrome/Chromium required. Alternatively serve the repository and open tests/browser/adapter.html and relay.html.')
    try:
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(QuietHandler, directory=str(ROOT)))
    except OSError as error:
        sys.exit(f'Cannot start localhost test server: {error}. Try tests/browser/run_jsc.py on Linux with JavaScriptCore.')
    threading.Thread(target=server.serve_forever, daemon=True).start()
    passed = True
    try:
        for page in PAGES:
            with tempfile.TemporaryDirectory(prefix='figgie-test-') as profile:
                run = subprocess.run([chrome, '--headless', '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage',
                                      '--no-first-run', '--no-default-browser-check', f'--user-data-dir={profile}',
                                      '--virtual-time-budget=20000', '--dump-dom',
                                      f'http://127.0.0.1:{server.server_port}/tests/browser/{page}'],
                                     capture_output=True, text=True, timeout=30)
                result = re.search(r'<pre id="result">(.*?)</pre>', run.stdout, re.S)
                output = html.unescape(result.group(1)) if result else run.stderr
                print(f'{page}:\n{output}')
                passed = passed and result is not None and 'ALL PASSED' in output
    finally:
        server.shutdown()
        server.server_close()
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
