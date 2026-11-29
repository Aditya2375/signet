import json, os, sys, threading, http.server, socketserver, functools
from playwright.sync_api import sync_playwright
test = {v: g for v, g, u, f in json.load(open('/tmp/wlasl_test.json'))}
clips = sorted(f[:-4] for f in os.listdir('/tmp/wlasl_clips') if f.endswith('.mp4'))
import sys
LIM=int(sys.argv[2]) if len(sys.argv)>2 else 999
VAR=sys.argv[1] if len(sys.argv)>1 else 'base'
out = f'/tmp/webcam_eval_{VAR}.json'
done = json.load(open(out)) if os.path.exists(out) else {}
os.chdir('/tmp/signet')
os.system('mkdir -p eval/clips; for f in /tmp/wlasl_clips/*.mp4; do ln -sf $f eval/clips/; done')
H = functools.partial(http.server.SimpleHTTPRequestHandler)
class T(socketserver.ThreadingTCPServer): allow_reuse_address = True
srv = T(('127.0.0.1', 8911), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
import time; t0 = time.time()
with sync_playwright() as p:
    b = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True, args=['--no-sandbox','--autoplay-policy=no-user-gesture-required'])
    pg = b.new_page(); errs=[]
    pg.on('pageerror', lambda e: errs.append(str(e)[:150]))
    pg.goto('http://127.0.0.1:8911/eval/harness.html'); pg.wait_for_function('window.ready===true', timeout=90000); pg.evaluate({'base':'window.__fill=-2;window.__swap=0','fixed':'0','fill0':'window.__fill=0;window.__swap=0','swap':'window.__fill=-2;window.__swap=1'}[VAR])
    for vid in clips:
        if vid in done: continue
        if time.time() - t0 > 100 or len(done) >= LIM: break
        try: done[vid] = pg.evaluate(f"runClip('{vid}', {len(os.listdir('/tmp/signet/eval/frames/'+vid))})")
        except Exception as e: done[vid] = {'error': str(e)[:150]}
        done[vid]['gloss'] = test[vid]
        json.dump(done, open(out, 'w'))
    print('done', len(done), 'of', len(clips), 'errs', errs[:3])
