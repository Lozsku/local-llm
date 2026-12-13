"""
A tiny local story server: a web page with a prompt box, served by Python's standard library.

    uv run serve.py                                  # the 31M model, http://127.0.0.1:8000
    uv run serve.py experiments/cp7-size-3.4M 8001   # another model or port

Listens on 127.0.0.1 only (this Mac), loads the model once, and uses generate.py, so the same memory caps apply.
"""
import sys
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
import mlx.core as mx
from mlx.utils import tree_flatten
from generate import load, generate

run = sys.argv[1] if len(sys.argv) > 1 else 'experiments/cp7-size-31M'
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
model, encode, decode, settings = load(run)
name = f"{run.split('/')[-1]} ({sum(v.size for _, v in tree_flatten(model.parameters())) / 1e6:.1f}M parameters)"

PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Tiny Storyteller</title><style>
body{font:17px/1.6 Georgia,serif;max-width:700px;margin:40px auto;padding:0 16px;background:#f6f4ee;color:#222}
h1{font:700 28px system-ui,sans-serif;margin:0 0 4px} .m{font:13px ui-monospace,monospace;color:#777}
textarea{width:100%;height:70px;font:16px Georgia,serif;padding:10px;box-sizing:border-box;margin-top:16px}
.row{display:flex;gap:16px;flex-wrap:wrap;margin:10px 0;font:14px system-ui,sans-serif}
button{font:600 15px system-ui,sans-serif;padding:8px 18px;cursor:pointer}
#out{white-space:pre-wrap;margin-top:20px;padding:16px;background:#fff;border-left:3px solid #2b55c9;min-height:60px}
</style></head><body><h1>Tiny Storyteller</h1><div class="m">MODEL</div>
<textarea id="p">Once upon a time, there was a little girl named Mia who found a shiny key.</textarea>
<div class="row"><label>temperature <input id="t" type="number" value="1.0" step="0.1" min="0" max="2"></label>
<label>min-p <input id="mp" type="number" value="0.1" step="0.05" min="0" max="1"></label>
<label>tokens <input id="n" type="number" value="200" step="50" min="20" max="400"></label>
<button onclick="go()">Write</button></div><div id="out"></div><div class="m" id="s"></div>
<script>
async function go(){const o=document.getElementById('out');o.textContent='writing...';
const r=await fetch('/generate',{method:'POST',body:JSON.stringify({prompt:p.value,temperature:+t.value,
min_p:+mp.value,max_new_tokens:+n.value})});const j=await r.json();o.textContent=j.story||j.error;
document.getElementById('s').textContent=j.tokens_per_s?j.tokens_per_s+' tokens/s':'';}
</script></body></html>""".replace('MODEL', name)


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind):
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        self.reply(200, PAGE, 'text/html; charset=utf-8')

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            n = max(1, min(int(req.get('max_new_tokens', 200)), 400))
            ids = mx.array([encode(req.get('prompt', 'Once upon a time'))[-100:]])
            t = time.time()
            out = generate(model, ids, n, use_cache=False, temperature=float(req.get('temperature', 1.0)),
                           min_p=float(req.get('min_p', 0.1)))
            story = decode(out[0].tolist()).split('<|endoftext|>')[0]
            self.reply(200, json.dumps({'story': story, 'tokens_per_s': round(n / (time.time() - t))}),
                       'application/json')
        except Exception as e:
            self.reply(400, json.dumps({'error': str(e)}), 'application/json')

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    print(f'{name}: http://127.0.0.1:{port}  (Ctrl+C to stop)', flush=True)
    HTTPServer(('127.0.0.1', port), Handler).serve_forever()  # one thread: MLX runs where the model was loaded
