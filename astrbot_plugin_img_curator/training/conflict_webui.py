from __future__ import annotations

import argparse
import io
import json
import mimetypes
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from visual_dedupe import CLEAN_DIR, WORK_DIR, export_clean_dataset

HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>视觉去重冲突标注工具</title>
<style>
:root{
  --bg:#0d1117;--panel:#161b22;--panel2:#1f2630;--line:#2d3643;--text:#e6edf3;--muted:#8b949e;
  --accent:#58a6ff;--green:#3fb950;--amber:#d29922;--red:#f85149;--purple:#bc8cff;
}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 system-ui,-apple-system,"Segoe UI","Noto Sans SC",sans-serif}
header{position:sticky;top:0;z-index:20;background:rgba(13,17,23,.92);backdrop-filter:blur(10px);border-bottom:1px solid var(--line);padding:12px 20px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header h1{margin:0;font-size:17px}
.stats{display:flex;gap:12px;align-items:center;color:var(--muted);font-size:13px}
.stats b{color:var(--text)}
.bar-wrap{width:160px;height:8px;background:var(--panel2);border-radius:99px;overflow:hidden;border:1px solid var(--line)}
.bar{height:100%;background:var(--green);width:0%;transition:width .2s}
.filters{margin-left:auto;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.btn{cursor:pointer;border:1px solid var(--line);background:var(--panel2);color:var(--text);padding:6px 12px;border-radius:8px;font-size:13px;font-weight:550;transition:.12s}
.btn:hover{border-color:var(--accent)}
.btn.active{background:var(--accent);color:#0d1117;border-color:var(--accent)}
.btn.green{border-color:#2ea043;background:rgba(63,185,80,.15);color:#7ee787}
.btn.green:hover{background:rgba(63,185,80,.28)}
.btn.red{border-color:#da3633;background:rgba(248,81,73,.15);color:#ff7b72}
.btn.red:hover{background:rgba(248,81,73,.28)}
.btn.amber{border-color:#9e6a03;background:rgba(210,153,34,.15);color:#f2cc60}
.btn.amber:hover{background:rgba(210,153,34,.28)}
.btn.purple{border-color:#8957e5;background:rgba(188,140,255,.15);color:#d2a8ff}
.btn.purple:hover{background:rgba(188,140,255,.28)}
.btn.primary{background:#238636;border-color:#2ea043;color:#fff}
.btn.primary:hover{filter:brightness(1.1)}
main{max-width:1440px;margin:0 auto;padding:18px 20px 80px;display:grid;gap:18px}
.cluster{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden}
.cluster.resolved{border-color:rgba(63,185,80,.45);opacity:.86}
.cluster.focused{box-shadow:0 0 0 2px var(--accent)}
.c-head{padding:12px 16px;background:var(--panel2);border-bottom:1px solid var(--line);display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.badge{font-size:11px;padding:2px 8px;border-radius:99px;font-weight:650;border:1px solid transparent}
.badge.collect{color:#7ee787;background:rgba(63,185,80,.15);border-color:rgba(63,185,80,.35)}
.badge.skip{color:#ff7b72;background:rgba(248,81,73,.15);border-color:rgba(248,81,73,.35)}
.badge.suspicious{color:#f2cc60;background:rgba(210,153,34,.15);border-color:rgba(210,153,34,.35)}
.badge.info{color:var(--accent);background:rgba(88,166,255,.12);border-color:rgba(88,166,255,.3)}
.badge.done{color:#7ee787;background:rgba(63,185,80,.2);border-color:#3fb950}
.members{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px;padding:14px 16px}
.m-card{background:#0b0f14;border:1px solid var(--line);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}
.m-media{position:relative;height:320px;background:#05070a;display:grid;place-items:center;cursor:zoom-in}
.m-media img,.m-media video{max-width:100%;max-height:100%;object-fit:contain}
.m-info{padding:10px 12px;font-size:12px;display:grid;gap:4px}
.m-top{display:flex;justify-content:space-between;align-items:center;gap:6px}
.m-meta{color:var(--muted);font-size:11px;word-break:break-all}
.c-actions{padding:12px 16px;border-top:1px solid var(--line);display:flex;gap:8px;align-items:center;flex-wrap:wrap;background:rgba(255,255,255,.01)}
.hint{color:var(--muted);font-size:12px;margin-left:auto}
.modal{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;place-items:center;z-index:50;padding:24px;cursor:zoom-out}
.modal.show{display:grid}
.modal img,.modal video{max-width:95vw;max-height:92vh;object-fit:contain;border-radius:8px}
.toast{position:fixed;right:20px;bottom:20px;z-index:60;display:grid;gap:8px}
.toast .t{background:var(--panel2);border:1px solid var(--line);border-left:3px solid var(--accent);padding:10px 14px;border-radius:8px;font-size:13px}
.empty{text-align:center;padding:60px 20px;color:var(--muted);border:1px dashed var(--line);border-radius:12px}
.pager{display:flex;justify-content:center;gap:8px;align-items:center;padding:10px}
</style>
</head>
<body>
<header>
  <h1>视觉去重冲突解决</h1>
  <div class="stats">
    <span>冲突组: <b id="stTotal">—</b></span>
    <span>已解决: <b id="stDone">0</b></span>
    <div class="bar-wrap"><div class="bar" id="stBar"></div></div>
  </div>
  <div class="filters">
    <button class="btn active" data-filter="unresolved">未解决</button>
    <button class="btn" data-filter="collect_skip">collect vs skip</button>
    <button class="btn" data-filter="resolved">已解决</button>
    <button class="btn" data-filter="all">全部</button>
    <button class="btn primary" id="exportBtn">导出干净数据集</button>
  </div>
</header>
<main id="list"><div class="empty">加载中…</div></main>
<div class="pager" id="pager"></div>
<div class="modal" id="modal"><img id="mImg" style="display:none"><video id="mVid" controls style="display:none"></video></div>
<div class="toast" id="toast"></div>
<script>
const S={clusters:[],resolutions:{},summary:{},filter:'unresolved',page:0,pageSize:15,focusIdx:0};
const $=id=>document.getElementById(id);
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function toast(msg){const d=document.createElement('div');d.className='t';d.textContent=msg;$('toast').appendChild(d);setTimeout(()=>d.remove(),3200)}
function filtered(){
  return S.clusters.filter(c=>{
    const done=!!S.resolutions[c.cluster_id];
    if(S.filter==='unresolved')return !done;
    if(S.filter==='resolved')return done;
    if(S.filter==='collect_skip')return !done && c.labels.includes('collect') && c.labels.includes('skip');
    return true;
  });
}
function updateStats(){
  const total=S.clusters.length;
  const done=S.clusters.filter(c=>!!S.resolutions[c.cluster_id]).length;
  $('stTotal').textContent=total;
  $('stDone').textContent=done;
  $('stBar').style.width=(total?Math.round(done/total*100):100)+'%';
}
function resLabel(r){
  if(!r)return '';
  if(r.action==='keep_separate')return '已解决：非重复，各自保留';
  if(r.action==='drop')return '已解决：整组丢弃';
  return '已解决：统一设为 '+r.action;
}
function render(){
  updateStats();
  const rows=filtered();
  const pages=Math.max(1,Math.ceil(rows.length/S.pageSize));
  if(S.page>=pages)S.page=pages-1;
  const slice=rows.slice(S.page*S.pageSize,(S.page+1)*S.pageSize);
  if(!slice.length){
    $('list').innerHTML=`<div class="empty"><strong>当前筛选下没有冲突组</strong>${S.filter==='unresolved'?'🎉 全部冲突已解决！可以点击右上角「导出干净数据集」。':''}</div>`;
    $('pager').innerHTML='';
    return;
  }
  $('list').innerHTML=slice.map((c,idx)=>{
    const res=S.resolutions[c.cluster_id];
    return `<section class="cluster${res?' resolved':''}${idx===S.focusIdx?' focused':''}" data-cid="${c.cluster_id}" data-idx="${idx}">
      <div class="c-head">
        <b>${c.cluster_id}</b>
        <span class="badge info">${c.size} 项 · 相似度 ${c.min_sim}–${c.max_sim}</span>
        ${c.labels.map(l=>`<span class="badge ${l}">${l}</span>`).join('')}
        <span style="color:var(--muted);font-size:12px">${esc((c.reasons||[]).slice(0,4).join(', '))}</span>
        ${res?`<span class="badge done" style="margin-left:auto">${esc(resLabel(res))}</span>`:''}
      </div>
      <div class="members">
        ${c.members.map(m=>`<div class="m-card">
          <div class="m-media" data-full="${esc(m.uid)}" data-type="${esc(m.media_type)}">
            ${m.media_type==='video'
              ? (m.visual_path?`<img src="/api/thumb?uid=${encodeURIComponent(m.uid)}" loading="lazy">`:'<span style="color:var(--muted)">视频（点击播放）</span>')
              : `<img src="/api/thumb?uid=${encodeURIComponent(m.uid)}" loading="lazy">`}
          </div>
          <div class="m-info">
            <div class="m-top">
              <span class="badge ${m.label}">${esc(m.label)}</span>
              <span style="color:var(--muted)">${m.source==='prod'?(m.is_reviewed?'线上·人工':'线上·模型'):'本地旧库'}</span>
            </div>
            <div class="m-meta">${m.media_type==='video'?'🎬 视频 · ':''}${m.width||'?'}×${m.height||'?'} · ${(m.file_size/1024).toFixed(0)} KB${m.score!=null?' · 分数 '+Number(m.score).toFixed(3):''}</div>
            <div class="m-meta">${esc(m.sender_name||m.sender_id||'')} ${esc(m.created_at||'').slice(0,16)}</div>
          </div>
        </div>`).join('')}
      </div>
      <div class="c-actions">
        <button class="btn green" data-act="collect" data-cid="${c.cluster_id}">1 · 统一 collect</button>
        <button class="btn red" data-act="skip" data-cid="${c.cluster_id}">2 · 统一 skip</button>
        <button class="btn amber" data-act="suspicious" data-cid="${c.cluster_id}">3 · 统一 suspicious</button>
        <button class="btn purple" data-act="keep_separate" data-cid="${c.cluster_id}">4 · 非重复，各自保留</button>
        <button class="btn" data-act="drop" data-cid="${c.cluster_id}">5 · 整组丢弃</button>
        <span class="hint">快捷键（聚焦卡片）：1/2/3/4/5 · ↑↓ 切换</span>
      </div>
    </section>`;
  }).join('');
  $('pager').innerHTML=`<button class="btn" ${S.page<=0?'disabled':''} id="prevP">上一页</button><span style="color:var(--muted)">第 ${S.page+1} / ${pages} 页（共 ${rows.length} 组）</span><button class="btn" ${S.page>=pages-1?'disabled':''} id="nextP">下一页</button>`;
  if($('prevP'))$('prevP').onclick=()=>{S.page--;S.focusIdx=0;render();window.scrollTo(0,0)};
  if($('nextP'))$('nextP').onclick=()=>{S.page++;S.focusIdx=0;render();window.scrollTo(0,0)};
}
async function resolveCluster(cid,action){
  const r=await fetch('/api/resolve',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({cluster_id:cid,action})});
  const d=await r.json();
  if(!r.ok){toast('保存失败: '+(d.error||r.status));return}
  S.resolutions[cid]=d.resolution;
  toast(`${cid} → ${action}`);
  render();
}
async function load(){
  const r=await fetch('/api/data');
  const d=await r.json();
  S.clusters=d.conflicts||[];
  S.resolutions=d.resolutions||{};
  S.summary=d.summary||{};
  render();
}
document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('[data-filter]').forEach(x=>x.classList.remove('active'));
  b.classList.add('active');S.filter=b.dataset.filter;S.page=0;S.focusIdx=0;render();
});
$('list').addEventListener('click',e=>{
  const card=e.target.closest('.cluster');
  if(card){S.focusIdx=Number(card.dataset.idx)||0;document.querySelectorAll('.cluster').forEach(x=>x.classList.toggle('focused',x===card))}
  const btn=e.target.closest('[data-act]');
  if(btn){resolveCluster(btn.dataset.cid,btn.dataset.act);return}
  const med=e.target.closest('[data-full]');
  if(med){
    const uid=med.dataset.full,type=med.dataset.type;
    const img=$('mImg'),vid=$('mVid');
    img.style.display='none';vid.style.display='none';vid.pause();
    if(type==='video'){vid.src='/api/file?uid='+encodeURIComponent(uid);vid.style.display='block'}
    else{img.src='/api/file?uid='+encodeURIComponent(uid);img.style.display='block'}
    $('modal').classList.add('show');
  }
});
$('modal').onclick=()=>{ $('modal').classList.remove('show'); $('mVid').pause(); };
$('exportBtn').onclick=async()=>{
  $('exportBtn').disabled=true;$('exportBtn').textContent='导出中…';
  try{
    const r=await fetch('/api/export',{method:'POST'});
    const d=await r.json();
    toast(`导出完成：collect=${d.counts?.collect||0}, skip=${d.counts?.skip||0}, suspicious=${d.counts?.suspicious||0}（未解决冲突 ${d.unresolved_conflicts} 组）`);
  }finally{$('exportBtn').disabled=false;$('exportBtn').textContent='导出干净数据集'}
};
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT')return;
  if(e.key==='Escape'){$('modal').classList.remove('show');$('mVid').pause();return}
  const cards=[...document.querySelectorAll('.cluster')];
  if(!cards.length)return;
  if(e.key==='ArrowDown'){e.preventDefault();S.focusIdx=Math.min(cards.length-1,S.focusIdx+1);cards[S.focusIdx].scrollIntoView({block:'center',behavior:'smooth'});cards.forEach((x,i)=>x.classList.toggle('focused',i===S.focusIdx));return}
  if(e.key==='ArrowUp'){e.preventDefault();S.focusIdx=Math.max(0,S.focusIdx-1);cards[S.focusIdx].scrollIntoView({block:'center',behavior:'smooth'});cards.forEach((x,i)=>x.classList.toggle('focused',i===S.focusIdx));return}
  const map={'1':'collect','2':'skip','3':'suspicious','4':'keep_separate','5':'drop'};
  if(map[e.key]){
    const c=cards[S.focusIdx];
    if(c)resolveCluster(c.dataset.cid,map[e.key]);
  }
});
load();
</script>
</body>
</html>
"""


class ConflictState:
    def __init__(self, work_dir: Path, clean_dir: Path) -> None:
        self.work_dir = work_dir
        self.clean_dir = clean_dir
        self.res_path = work_dir / "resolutions.json"
        clusters = json.loads((work_dir / "clusters.json").read_text(encoding="utf-8"))
        self.summary = json.loads((work_dir / "summary.json").read_text(encoding="utf-8"))
        self.conflicts = [c for c in clusters if c["type"] == "conflict"]
        self.uid_map: dict[str, dict[str, Any]] = {}
        for c in self.conflicts:
            for m in c["members"]:
                self.uid_map[m["uid"]] = m
        self.resolutions: dict[str, Any] = (
            json.loads(self.res_path.read_text(encoding="utf-8")) if self.res_path.is_file() else {}
        )

    def save_resolution(self, cid: str, action: str, keep_uid: str | None = None) -> dict[str, Any]:
        rec = {"action": action}
        if keep_uid:
            rec["keep_uid"] = keep_uid
        self.resolutions[cid] = rec
        self.res_path.write_text(json.dumps(self.resolutions, ensure_ascii=False, indent=2), encoding="utf-8")
        return rec


def make_handler(state: ConflictState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, obj: Any, status: int = 200) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/data":
                self._send_json(
                    {
                        "conflicts": state.conflicts,
                        "resolutions": state.resolutions,
                        "summary": state.summary,
                    }
                )
                return
            if parsed.path == "/api/thumb":
                uid = (qs.get("uid") or [""])[0]
                item = state.uid_map.get(uid)
                if not item or not item.get("visual_path"):
                    self.send_error(404)
                    return
                p = Path(item["visual_path"])
                if not p.is_file():
                    self.send_error(404)
                    return
                try:
                    with Image.open(p) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        im.thumbnail((520, 520), Image.Resampling.BILINEAR)
                        buf = io.BytesIO()
                        im.save(buf, format="JPEG", quality=85)
                        data = buf.getvalue()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "max-age=3600")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except Exception:
                    self.send_error(500)
                return
            if parsed.path == "/api/file":
                uid = (qs.get("uid") or [""])[0]
                item = state.uid_map.get(uid)
                if not item:
                    self.send_error(404)
                    return
                p = Path(item["media_path"])
                if not p.is_file():
                    self.send_error(404)
                    return
                ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
                data = p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if parsed.path == "/api/resolve":
                body = json.loads(raw.decode("utf-8"))
                cid = body.get("cluster_id", "")
                action = body.get("action", "")
                if action not in ("collect", "skip", "suspicious", "keep_separate", "drop"):
                    self._send_json({"error": "invalid action"}, 400)
                    return
                rec = state.save_resolution(cid, action, body.get("keep_uid"))
                self._send_json({"ok": True, "resolution": rec})
                return
            if parsed.path == "/api/export":
                report = export_clean_dataset(state.work_dir, state.clean_dir)
                self._send_json(report)
                return
            self.send_error(404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Conflict resolution Web UI for visual deduplication")
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--clean-dir", type=Path, default=CLEAN_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    state = ConflictState(args.work_dir, args.clean_dir)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Conflict WebUI listening at http://{args.host}:{args.port}/ ({len(state.conflicts)} conflict clusters)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
