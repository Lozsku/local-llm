"""
Tiny Storyteller: a local web page where the model writes a story word by word, as it generates.

    uv run serve.py            # http://127.0.0.1:8000
    uv run serve.py 8001       # another port

Listens on 127.0.0.1 only (this Mac). Three model sizes are loaded on first use. Generation streams each new token to
the page (server-sent events) together with the probability the model gave it. Uses generate.py's memory caps.
"""
import sys
import json
import time
from urllib.parse import urlparse, parse_qs
from http.server import BaseHTTPRequestHandler, HTTPServer
import mlx.core as mx
from generate import load, pick, check_memory

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
MODELS = {'tiny': ('Tiny', '1.3M', 'experiments/cp7-size-1.3M'),
          'small': ('Small', '3.4M', 'experiments/cp7-iso-3.4M'),
          'big': ('Big', '31M', 'experiments/cp7-size-31M')}
loaded = {}
END = '<|endoftext|>'


def get(key):
    if key not in loaded:
        loaded[key] = load(MODELS[key][2])
    return loaded[key]


def write_story(key, prompt, n, temperature, min_p):
    """Yield (text piece, probability) for each new token; stops at the end-of-story marker."""
    model, encode, decode, _ = get(key)
    ids = encode(prompt)[-100:]
    held = ''                                   # text held back while it could be the start of END
    for step in range(n):
        if step % 16 == 0:
            check_memory()
        logits, _ = model(mx.array([ids[-model.c.block_size:]]))   # a sliding window: the trained length
        last = logits[:, -1, :].astype(mx.float32)
        tok = pick(last, None, temperature=temperature, min_p=min_p).item()
        p = mx.softmax(last, axis=-1)[0, tok].item()
        ids.append(tok)
        held += decode([tok])
        if END in held:
            if held.split(END)[0]:
                yield held.split(END)[0], p
            return
        keep = next((k for k in range(min(len(held), len(END) - 1), 0, -1) if END.startswith(held[-k:])), 0)
        if len(held) > keep:
            yield held[:len(held) - keep], p
            held = held[len(held) - keep:]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        if url.path == '/stream':
            return self.stream(parse_qs(url.query))
        body = PAGE.encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def stream(self, q):
        arg = lambda k, d: q.get(k, [d])[0]
        key = arg('model', 'big') if arg('model', 'big') in MODELS else 'big'
        n = max(10, min(int(arg('tokens', '200')), 400))
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        send = lambda obj: (self.wfile.write(f'data: {json.dumps(obj)}\n\n'.encode()), self.wfile.flush())
        try:
            send({'status': 'loading' if key not in loaded else 'writing'})
            t, count = time.time(), 0
            for piece, p in write_story(key, arg('prompt', 'Once upon a time'), n,
                                        float(arg('temperature', '1.0')), float(arg('min_p', '0.1'))):
                count += 1
                send({'t': piece, 'p': round(p, 3)})
            send({'done': True, 'tokens': count, 'seconds': round(time.time() - t, 2)})
        except (BrokenPipeError, ConnectionResetError):
            pass                                      # the page pressed Stop or closed
        except Exception as e:
            try:
                send({'error': str(e)})
            except OSError:
                pass

    def log_message(self, *args):
        pass


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tiny Storyteller</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=Literata:ital,opsz,wght@0,7..72,400;0,7..72,500;1,7..72,400&display=swap" rel="stylesheet">
<style>
:root{--bg:#0e1422;--bg2:#141c2e;--card:#18223a;--line:#2a3654;--ink:#e9edf5;--ink2:#a9b3c7;--ink3:#7a859c;
--accent:#8fadff;--gold:#f2c14e;--ok:#4fd6a8;
--ui:"Bricolage Grotesque",ui-sans-serif,system-ui,sans-serif;--story:"Literata",Georgia,"Times New Roman",serif;color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;background:radial-gradient(1200px 600px at 50% -200px,#1d2a4a 0%,var(--bg) 60%);
color:var(--ink);font:15px/1.5 var(--ui)}
.wrap{max-width:820px;margin:0 auto;padding:40px max(18px,env(safe-area-inset-left)) 60px}
header{margin-bottom:26px}
h1{font-size:40px;font-weight:800;letter-spacing:-.02em;margin:0;line-height:1}
h1 span{color:var(--gold)}
.sub{color:var(--ink2);margin:8px 0 0;max-width:56ch}
.panel{background:var(--bg2);border:1px solid var(--line);border-radius:18px;padding:20px;display:grid;gap:16px}
.h{font-weight:700;font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--ink3)}
textarea{width:100%;min-height:76px;resize:vertical;background:var(--card);color:var(--ink);border:1px solid var(--line);
border-radius:12px;padding:14px 16px;font:18px/1.5 var(--story)}
textarea:focus,button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{background:transparent;border:1px solid var(--line);color:var(--ink2);border-radius:999px;padding:6px 12px;
font:13px var(--ui);cursor:pointer}
.chip:hover{border-color:var(--accent);color:var(--ink)}
.controls{display:grid;grid-template-columns:1.2fr 1fr 1fr;gap:18px}
@media (max-width:700px){.controls{grid-template-columns:1fr}h1{font-size:32px}}
.ctl{display:grid;gap:8px;align-content:start}
.seg{display:grid;grid-template-columns:repeat(3,1fr);background:var(--card);border:1px solid var(--line);border-radius:12px;padding:4px;gap:4px}
.seg button{border:0;background:transparent;color:var(--ink2);border-radius:9px;padding:8px 4px;font:600 14px var(--ui);cursor:pointer;line-height:1.15}
.seg button small{display:block;font-weight:400;font-size:11px;color:var(--ink3)}
.seg button[aria-pressed=true]{background:var(--accent);color:#0e1422}
.seg button[aria-pressed=true] small{color:#1f2b4a}
input[type=range]{width:100%;accent-color:var(--accent)}
.ends{display:flex;justify-content:space-between;font-size:12px;color:var(--ink3)}
.val{color:var(--ink);font-weight:600;text-transform:none;letter-spacing:0}
details{color:var(--ink2);font-size:13px}
summary{cursor:pointer;color:var(--ink3)}
details .row{display:flex;gap:10px;align-items:center;margin-top:10px;flex-wrap:wrap}
details input[type=number]{width:80px;background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:6px 8px}
.actions{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.go{background:var(--gold);color:#1b1404;border:0;border-radius:12px;padding:12px 22px;font:700 16px var(--ui);cursor:pointer}
.go:hover{filter:brightness(1.05)} .go:disabled{opacity:.5;cursor:default}
.hint{font-size:12px;color:var(--ink3)}
.ghost{background:transparent;color:var(--ink2);border:1px solid var(--line);border-radius:12px;padding:11px 16px;font:600 14px var(--ui);cursor:pointer}
.ghost:hover{color:var(--ink);border-color:var(--ink3)}
.story{margin-top:22px;background:var(--card);border:1px solid var(--line);border-radius:18px;padding:26px 28px;min-height:220px}
.storyhead{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.status{font-size:13px;color:var(--ink3);display:flex;align-items:center;gap:8px}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ink3)}
.dot.live{background:var(--ok);animation:pulse 1.4s infinite}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(79,214,168,.6)}70%{box-shadow:0 0 0 8px rgba(79,214,168,0)}100%{box-shadow:0 0 0 0 rgba(79,214,168,0)}}
.text{font:19px/1.75 var(--story);white-space:pre-wrap;overflow-wrap:break-word}
.text .prompt{color:var(--ink2);font-style:italic}
.text span.w{animation:fade .35s ease-out}
@keyframes fade{from{opacity:0;filter:blur(2px)}to{opacity:1;filter:none}}
.caret{display:inline-block;width:2px;height:1.1em;background:var(--gold);vertical-align:-3px;margin-left:2px;animation:blink 1s steps(1) infinite}
@keyframes blink{50%{opacity:0}}
.empty{color:var(--ink3);font:italic 18px var(--story)}
.sure .w.unsure{background:rgba(242,193,78,.18);border-radius:3px}
.sure .w.longshot{background:rgba(240,138,93,.32);border-radius:3px}
.legend{display:none;gap:14px;font-size:12px;color:var(--ink3);margin-top:14px;flex-wrap:wrap}
.sure~.legend{display:flex}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-2px;margin-right:5px}
.toggle{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--ink2);cursor:pointer}
.toggle input{accent-color:var(--gold)}
footer{margin-top:28px;color:var(--ink3);font-size:13px;line-height:1.6}
@media (prefers-reduced-motion:reduce){.text span.w,.caret,.dot.live{animation:none}}
</style></head>
<body><div class="wrap">
<header><h1>Tiny <span>Storyteller</span></h1>
<p class="sub">A language model trained from scratch on a MacBook Air. It has only ever read children's stories, so it
writes best when you start like one.</p></header>

<section class="panel" aria-label="Story settings">
  <div class="ctl"><label class="h" for="prompt">Start the story</label>
    <textarea id="prompt">Once upon a time, there was a little girl named Mia who found a shiny key.</textarea>
    <div class="chips" id="chips"></div></div>
  <div class="controls">
    <div class="ctl"><span class="h" id="szl">Storyteller</span>
      <div class="seg" role="group" aria-labelledby="szl" id="size">
        <button data-k="tiny" aria-pressed="false">Tiny<small>1.3M</small></button>
        <button data-k="small" aria-pressed="false">Small<small>3.4M</small></button>
        <button data-k="big" aria-pressed="true">Big<small>31M · best</small></button></div></div>
    <div class="ctl"><label class="h" for="temp">Creativity <span class="val" id="tv"></span></label>
      <input id="temp" type="range" min="0.5" max="1.5" step="0.1" value="1.0">
      <div class="ends"><span>careful</span><span>wild</span></div></div>
    <div class="ctl"><label class="h" for="len">Length <span class="val" id="lv"></span></label>
      <input id="len" type="range" min="60" max="400" step="20" value="200">
      <div class="ends"><span>short</span><span>long</span></div></div>
  </div>
  <details><summary>Advanced</summary><div class="row">
    <label for="minp">min-p</label><input id="minp" type="number" min="0" max="0.9" step="0.05" value="0.1">
    <span>drops any word less likely than this share of the top word (0 = off). 0.1 worked best in our tests.</span></div></details>
  <div class="actions"><button class="go" id="go">Write the story</button>
    <button class="ghost" id="stop" hidden>Stop</button><span class="hint">or press ⌘ + Enter</span></div>
</section>

<section class="story" aria-label="Story">
  <div class="storyhead"><div class="status" role="status"><span class="dot" id="dot"></span><span id="st">Ready</span></div>
    <div class="actions"><label class="toggle"><input type="checkbox" id="sure"> Show how sure it was</label>
      <button class="ghost" id="copy" hidden>Copy</button></div></div>
  <div class="text" id="out"><span class="empty">Your story will appear here, one word at a time.</span></div>
  <div class="legend"><span><i style="border:1px solid var(--line)"></i>confident (over 30%)</span>
    <span><i style="background:rgba(242,193,78,.45)"></i>unsure (5-30%)</span>
    <span><i style="background:rgba(240,138,93,.6)"></i>a long shot (under 5%)</span></div>
</section>

<footer>Runs only on this Mac (127.0.0.1). The model picks each next word from its own probabilities as it writes; with
"Show how sure it was" on, each word is shaded by how likely the model thought it was. Bigger storytellers keep
characters straighter, but none of them is perfect.</footer>
</div>
<script>
const $=id=>document.getElementById(id);
const starters=['Once upon a time, there was a little girl named Mia who found a shiny key.','One day, a small turtle decided to climb a hill.',
'Ben lost his red balloon at the park.','A kind dragon lived on top of a mountain.','The little star was too shy to shine.','Lily and her dog went to the beach.'];
for(const s of starters){const b=document.createElement('button');b.className='chip';b.textContent=s.length>38?s.slice(0,36)+'…':s;b.title=s;
 b.onclick=()=>{$('prompt').value=s;$('prompt').focus()};$('chips').appendChild(b)}
let model='big',es=null,words=0,t0=0;
document.querySelectorAll('#size button').forEach(b=>b.onclick=()=>{model=b.dataset.k;
 document.querySelectorAll('#size button').forEach(x=>x.setAttribute('aria-pressed',x===b))});
const upd=()=>{$('tv').textContent=(+$('temp').value).toFixed(1);$('lv').textContent='~'+Math.round($('len').value*0.75)+' words'};
$('temp').oninput=$('len').oninput=upd;upd();
$('sure').onchange=()=>$('out').classList.toggle('sure',$('sure').checked);
function status(text,live){$('st').textContent=text;$('dot').className='dot'+(live?' live':'')}
function finish(text){if(es){es.close();es=null}document.querySelector('.caret')?.remove();$('go').disabled=false;$('stop').hidden=true;
 $('copy').hidden=false;status(text,false)}
$('go').onclick=()=>{
 const prompt=$('prompt').value.trim()||'Once upon a time';const out=$('out');out.innerHTML='';
 const p=document.createElement('span');p.className='prompt';p.textContent=prompt;out.appendChild(p);
 const caret=document.createElement('span');caret.className='caret';out.appendChild(caret);
 $('go').disabled=true;$('stop').hidden=false;$('copy').hidden=true;words=0;
 const q=new URLSearchParams({prompt,model,temperature:$('temp').value,tokens:$('len').value,min_p:$('minp').value});
 es=new EventSource('/stream?'+q);
 es.onmessage=e=>{const d=JSON.parse(e.data);
  if(d.status){status(d.status==='loading'?'Waking up the storyteller…':'Writing…',true);return}
  if(d.error){finish('Error: '+d.error);return}
  if(d.done){finish(`Done · ${d.tokens} tokens in ${d.seconds}s · ${Math.round(d.tokens/Math.max(d.seconds,0.01))} tokens/s`);return}
  if(!words)t0=performance.now();words++;
  const w=document.createElement('span');w.className='w '+(d.p<0.05?'longshot':d.p<0.3?'unsure':'sure');w.textContent=d.t;
  w.title=Math.round(d.p*100)+'% likely';out.insertBefore(w,caret);
  status(`Writing… ${words} tokens · ${Math.round(words/((performance.now()-t0)/1000+1e-3))} tokens/s`,true)};
 es.onerror=()=>{if(es)finish(words?'Stopped':'Could not reach the storyteller')}};
$('stop').onclick=()=>finish('Stopped');
$('copy').onclick=async()=>{const t=$('out').innerText;try{await navigator.clipboard.writeText(t);$('copy').textContent='Copied'}catch(e){}
 setTimeout(()=>$('copy').textContent='Copy',1500)};
$('prompt').addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.metaKey||e.ctrlKey))$('go').click()});
// optional URL settings, e.g. /?model=big&sure=1&go=1 (starts writing on load)
const u=new URLSearchParams(location.search);
if(u.get('prompt'))$('prompt').value=u.get('prompt');
if(u.get('model'))document.querySelector(`#size button[data-k="${u.get('model')}"]`)?.click();
if(u.get('sure')==='1'){$('sure').checked=true;$('sure').onchange()}
if(u.get('go')==='1')$('go').click();
</script></body></html>"""


if __name__ == '__main__':
    print(f'Tiny Storyteller: http://127.0.0.1:{port}  (Ctrl+C to stop)', flush=True)
    HTTPServer(('127.0.0.1', port), Handler).serve_forever()  # one thread: MLX runs where the model was loaded
