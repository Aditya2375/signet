# Layout probe: no horizontal overflow and no nav collision at phone widths.
# Usage: python3 tests/layout.probe.py [url]   (needs playwright and Chrome)
import sys, http.server, socketserver, threading, functools, os
from playwright.sync_api import sync_playwright
url = sys.argv[1] if len(sys.argv) > 1 else None
if not url:
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
    class Q(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass
    class T(socketserver.ThreadingTCPServer): allow_reuse_address = True
    srv = T(('127.0.0.1', 8912), Q)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = 'http://127.0.0.1:8912/index.html'
bad = 0
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get('CHROME') or None, args=['--no-sandbox'])
    for w in (320, 360, 390, 768, 1280):
        pg = b.new_context(viewport={'width': w, 'height': 700}).new_page()
        pg.goto(url, wait_until='networkidle'); pg.wait_for_timeout(1500)
        sw = pg.evaluate('document.documentElement.scrollWidth')
        gap = pg.evaluate("""(() => { const m = document.querySelector('.nav-mark').getBoundingClientRect();
          const vis = [...document.querySelectorAll('.nav-links a')].filter(a => a.offsetParent);
          return Math.min(...vis.map(a => a.getBoundingClientRect().left)) - m.right; })()""")
        ok = sw <= w and gap >= 8
        bad += not ok
        print(w, 'scrollWidth', sw, 'brand-to-links gap', round(gap, 1), 'ok' if ok else 'FAIL')
sys.exit(1 if bad else 0)
