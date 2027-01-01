"""Local WebUI to review misclassified images found across the dataset by Dual-Head SigLIP."""

from __future__ import annotations

import argparse
import io
import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

DEFAULT_DIR = Path(__file__).resolve().parent / "runs" / "siglip_v2_dual_head"

HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>数据集误判复核 WebUI (方案 A 双头)</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--panel2:#1f2630;--line:#30363d;--text:#e6edf3;--muted:#8b949e;--accent:#58a6ff;--green:#3fb950;--red:#f85149;--amber:#d29922}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 system-ui,-apple-system,"Segoe UI","Noto Sans SC",sans-serif}
header{position:sticky;top:0;z-index:20;background:rgba(13,17,23,.94);backdrop-filter:blur(10px);border-bottom:1px solid var(--line);padding:12px 20px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header h1{margin:0;font-size:17px}
.stats{color:var(--muted);font-size:13px;display:flex;gap:12px}.stats b{color:var(--text)}
.filters{margin-left:auto;display:flex;gap:7px;flex-wrap:wrap}
.btn{cursor:pointer;border:1px solid var(--line);background:var(--panel2);color:var(--text);padding:6px 11px;border-radius:8px;font-size:12px;font-weight:550}
.btn:hover{border-color:var(--accent)}.btn.active{background:var(--accent);color:#0d1117;border-color:var(--accent)}
.btn.green{border-color:#2ea043;background:rgba(63,185,80,.14);color:#7ee787}
.btn.red{border-color:#da3633;background:rgba(248,81,73,.14);color:#ff7b72}
.btn.amber{border-color:#9e6a03;background:rgba(210,153,34,.14);color:#f2cc60}
main{max-width:1520px;margin:0 auto;padding:18px 20px 80px;display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:16px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden;display:flex;flex-direction:column}
.card.done{border-color:rgba(63,185,80,.5);opacity:.78}
.thumb{height:300px;background:#05070a;display:flex;align-items:center;justify-content:center;cursor:zoom-in;position:relative;overflow:hidden;flex:none}
.thumb img{width:100%;height:100%;object-fit:contain;display:block}
.info{padding:10px 12px;display:grid;gap:6px;font-size:12px}
.row{display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap}
.badge{font-size:11px;padding:2px 8px;border-radius:99px;font-weight:650;border:1px solid transparent}
.badge.FP{color:#ff7b72;background:rgba(248,81,73,.15);border-color:rgba(248,81,73,.35)}
.badge.FN{color:#f2cc60;background:rgba(210,153,34,.15);border-color:rgba(210,153,34,.35)}
.badge.info{color:var(--accent);background:rgba(88,166,255,.12);border-color:rgba(88,166,255,.3)}
.badge.ok{color:#7ee787;background:rgba(63,185,80,.18);border-color:#3fb950}
.scores{color:var(--muted);font-variant-numeric:tabular-nums;font-size:11px}
.scores b{color:var(--text)}
.actions{padding:0 12px 12px;display:flex;gap:6px;flex-wrap:wrap}
.actions .btn{flex:1;min-width:74px;text-align:center}
.modal{position:fixed;inset:0;background:rgba(0,0,0,.88);display:none;place-items:center;z-index:50;cursor:zoom-out}
.modal.show{display:grid}.modal img{max-width:95vw;max-height:92vh;object-fit:contain}
.pager{display:flex;justify-content:center;gap:8px;align-items:center;padding:10px 0 40px}
.toast{position:fixed;right:20px;bottom:20px;z-index:60;display:grid;gap:6px}
.toast .t{background:var(--panel2);border:1px solid var(--line);border-left:3px solid var(--accent);padding:9px 13px;border-radius:8px;font-size:13px}
</style>
</head>
<body>
<header>
  <h1>误判复核（方案 A 双头 SigLIP）</h1>
  <div class="stats">
    <span>总误判: <b id="stTot">—</b></span>
    <span>已复核: <b id="stDone">0</b></span>
    <span>FP(误收): <b id="stFP">—</b></span>
    <span>FN(漏收): <b id="stFN">—</b></span>
  </div>
  <div class="filters">
    <button class="btn active" data-f="unreviewed">未复核</button>
    <button class="btn" data-f="FP">只看 FP 误收</button>
    <button class="btn" data-f="FN">只看 FN 漏收</button>
    <button class="btn" data-f="test">只看 test</button>
    <button class="btn" data-f="reviewed">已复核</button>
    <button class="btn" data-f="all">全部</button>
  </div>
</header>
<main id="grid"></main>
<div class="pager" id="pager"></div>
<div class="modal" id="modal"><img id="mImg"></div>
<div class="toast" id="toast"></div>
<script>
const S={items:[],reviews:{},filter:'unreviewed',page:0,pageSize:24};
const $=id=>document.getElementById(id);
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function toast(m){const d=document.createElement('div');d.className='t';d.textContent=m;$('toast').appendChild(d);setTimeout(()=>d.remove(),2600)}
function filtered(){
  return S.items.filter(it=>{
    const r=S.reviews[it.id];
    if(S.filter==='unreviewed')return !r;
    if(S.filter==='reviewed')return !!r;
    if(S.filter==='FP')return it.kind==='FP' && !r;
    if(S.filter==='FN')return it.kind==='FN' && !r;
    if(S.filter==='test')return it.split==='test';
    return true;
  });
}
function render(){
  $('stTot').textContent=S.items.length;
  $('stDone').textContent=Object.keys(S.reviews).length;
  $('stFP').textContent=S.items.filter(x=>x.kind==='FP').length;
  $('stFN').textContent=S.items.filter(x=>x.kind==='FN').length;
  const rows=filtered();
  const pages=Math.max(1,Math.ceil(rows.length/S.pageSize));
  if(S.page>=pages)S.page=pages-1;
  const slice=rows.slice(S.page*S.pageSize,(S.page+1)*S.pageSize);
  $('grid').innerHTML=slice.length?slice.map(it=>{
    const r=S.reviews[it.id];
    return `<article class="card${r?' done':''}" data-id="${esc(it.id)}">
      <div class="thumb" data-full="${esc(it.id)}"><img src="/api/img?id=${encodeURIComponent(it.id)}" loading="lazy"></div>
      <div class="info">
        <div class="row">
          <span class="badge ${it.kind}">${it.kind==='FP'?'FP 误判 collect':'FN 漏判 skip'}</span>
          <span class="badge info">${esc(it.split)} · 原标 ${esc(it.true_label)}</span>
          ${r?`<span class="badge ok">已定: ${esc(r.action)}</span>`:''}
        </div>
        <div class="scores">粗筛 <b>${it.p_coarse.toFixed(3)}</b> · 细分 <b>${it.p_fine.toFixed(3)}</b> · 综合 <b>${it.p_final.toFixed(3)}</b></div>
        <div class="scores" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(it.file)}</div>
      </div>
      <div class="actions">
        <button class="btn green" data-act="collect" data-id="${esc(it.id)}">应为 collect</button>
        <button class="btn red" data-act="skip" data-id="${esc(it.id)}">应为 skip</button>
        <button class="btn amber" data-act="suspicious" data-id="${esc(it.id)}">suspicious</button>
        <button class="btn" data-act="drop" data-id="${esc(it.id)}">丢弃</button>
      </div>
    </article>`;
  }).join(''):'<div style="grid-column:1/-1;text-align:center;padding:60px;color:var(--muted)">当前筛选下没有图片</div>';
  $('pager').innerHTML=`<button class="btn" ${S.page<=0?'disabled':''} id="pp">上一页</button><span style="color:var(--muted)">第 ${S.page+1}/${pages} 页（${rows.length} 张）</span><button class="btn" ${S.page>=pages-1?'disabled':''} id="np">下一页</button>`;
  if($('pp'))$('pp').onclick=()=>{S.page--;render();window.scrollTo(0,0)};
  if($('np'))$('np').onclick=()=>{S.page++;render();window.scrollTo(0,0)};
}
async function act(id,action){
  const r=await fetch('/api/review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id,action})});
  if(!r.ok){toast('保存失败');return}
  S.reviews[id]={action};toast(`已标记: ${action}`);render();
}
document.querySelectorAll('[data-f]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-f]').forEach(x=>x.classList.remove('active'));b.classList.add('active');S.filter=b.dataset.f;S.page=0;render()});
$('grid').addEventListener('click',e=>{
  const b=e.target.closest('[data-act]');if(b){act(b.dataset.id,b.dataset.act);return}
  const f=e.target.closest('[data-full]');if(f){$('mImg').src='/api/img?id='+encodeURIComponent(f.dataset.full);$('modal').classList.add('show')}
});
$('modal').onclick=()=>$('modal').classList.remove('show');
fetch('/api/data').then(r=>r.json()).then(d=>{S.items=d.items||[];S.reviews=d.reviews||{};render()});
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    mistakes = json.loads((args.dir / "mistakes.json").read_text(encoding="utf-8"))
    items = mistakes["items"]
    id_map = {it["id"]: it for it in items}
    rev_path = args.dir / "mistake_reviews.json"
    reviews: dict[str, Any] = json.loads(rev_path.read_text(encoding="utf-8")) if rev_path.is_file() else {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            pass

        def _json(self, obj: Any, status: int = 200) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            p = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(p.query)
            if p.path == "/":
                b = HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
                return
            if p.path == "/api/data":
                self._json({"items": items, "reviews": reviews})
                return
            if p.path == "/api/img":
                iid = (qs.get("id") or [""])[0]
                it = id_map.get(iid)
                if not it or not Path(it["path"]).is_file():
                    self.send_error(404)
                    return
                data = Path(it["path"]).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "max-age=3600")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            p = urllib.parse.urlparse(self.path)
            n = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            if p.path == "/api/review":
                iid = body.get("id", "")
                action = body.get("action", "")
                if iid not in id_map or action not in ("collect", "skip", "suspicious", "drop"):
                    self._json({"error": "invalid"}, 400)
                    return
                reviews[iid] = {"action": action, "path": id_map[iid]["path"], "split": id_map[iid]["split"]}
                rev_path.write_text(json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8")
                self._json({"ok": True})
                return
            self.send_error(404)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Mistakes Review WebUI listening at http://{args.host}:{args.port}/ ({len(items)} items)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
