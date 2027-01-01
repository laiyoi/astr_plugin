#!/usr/bin/env python3
"""Local HTML5 Canvas WebUI for drawing green Focus bounding boxes on train images.

Shows current SigLIP-B/16 v2.1.0 AttnPool heatmap on the left and an interactive
drawing canvas on the right. Strictly uses dataset_bench/train only (zero val/test leak).
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_DIR))

from attention import overlay_heatmap  # noqa: E402
from benchmark_models import (  # noqa: E402
    BENCH_DIR,
    FlexibleClassifier,
    LetterboxResize,
    load_split_samples,
)
from eval_v2_heatmaps import extract_siglip_maps  # noqa: E402

DEFAULT_RUN_DIR = TRAINING_DIR / "runs" / "taste_siglip_v2_1"
DEFAULT_BOXES_PATH = BENCH_DIR / "attention_boxes.json"

HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SigLIP v2.1 注意力画笔标注 WebUI (绿画笔 Focus)</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--panel2:#1f2630;--line:#30363d;--text:#e6edf3;--muted:#8b949e;--accent:#58a6ff;--green:#3fb950;--red:#f85149;--amber:#d29922}
*{box-sizing:border-box;user-select:none}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 system-ui,-apple-system,"Segoe UI","Noto Sans SC",sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{background:var(--panel);border-bottom:1px solid var(--line);padding:10px 18px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;flex:none}
header h1{margin:0;font-size:16px}
.stats{color:var(--muted);font-size:13px;display:flex;gap:12px}.stats b{color:var(--text)}
.filters{margin-left:auto;display:flex;gap:6px;flex-wrap:wrap}
.btn{cursor:pointer;border:1px solid var(--line);background:var(--panel2);color:var(--text);padding:6px 11px;border-radius:8px;font-size:12px;font-weight:550}
.btn:hover{border-color:var(--accent)}
.btn.active{background:var(--accent);color:#0d1117;border-color:var(--accent)}
.btn.green{border-color:#2ea043;background:rgba(63,185,80,.16);color:#7ee787}
.btn.amber{border-color:#9e6a03;background:rgba(210,153,34,.14);color:#f2cc60}
.btn.red{border-color:#da3633;background:rgba(248,81,73,.14);color:#ff7b72}
.workspace{flex:1;display:grid;grid-template-columns:1fr 1.25fr;gap:14px;padding:14px 18px;min-height:0}
.pane{background:var(--panel);border:1px solid var(--line);border-radius:12px;display:flex;flex-direction:column;min-height:0;overflow:hidden}
.pane-head{padding:8px 12px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;font-size:12px;color:var(--muted);flex:none}
.pane-head b{color:var(--text)}
.pane-body{flex:1;position:relative;display:flex;align-items:center;justify-content:center;background:#05070a;min-height:0;overflow:hidden}
.pane-body img{max-width:100%;max-height:100%;object-fit:contain;display:block}
canvas{display:block;cursor:crosshair}
footer{background:var(--panel);border-top:1px solid var(--line);padding:10px 18px;display:flex;align-items:center;gap:10px;flex-wrap:wrap;flex:none}
.badge{font-size:11px;padding:2px 8px;border-radius:99px;font-weight:650;border:1px solid transparent}
.badge.FP{color:#ff7b72;background:rgba(248,81,73,.15);border-color:rgba(248,81,73,.35)}
.badge.FN{color:#f2cc60;background:rgba(210,153,34,.15);border-color:rgba(210,153,34,.35)}
.badge.boundary{color:#d2a8ff;background:rgba(163,113,247,.15);border-color:rgba(163,113,247,.35)}
.badge.high{color:#7ee787;background:rgba(63,185,80,.15);border-color:rgba(63,185,80,.35)}
.hint{margin-left:auto;color:var(--muted);font-size:12px}
.hint kbd{background:var(--panel2);border:1px solid var(--line);border-radius:4px;padding:1px 5px;color:var(--text);font-family:monospace}
.toast{position:fixed;right:20px;bottom:64px;z-index:60;display:grid;gap:6px}
.toast .t{background:var(--panel2);border:1px solid var(--line);border-left:3px solid var(--green);padding:8px 12px;border-radius:8px;font-size:13px}
</style>
</head>
<body>
<header>
  <h1>注意力画笔纠正（绿画笔 Focus · 仅 train 集）</h1>
  <div class="stats">
    <span>队列: <b id="stTot">—</b></span>
    <span>已标注: <b id="stBoxed">0</b></span>
    <span>注意力OK: <b id="stOk">0</b></span>
    <span>当前: <b id="stIdx">0/0</b></span>
  </div>
  <div class="filters">
    <button class="btn active" data-f="todo">未标</button>
    <button class="btn" data-f="mistake">错题 FP/FN</button>
    <button class="btn" data-f="boundary">边界难例</button>
    <button class="btn" data-f="high">高分抽样</button>
    <button class="btn" data-f="done">已标</button>
    <button class="btn" data-f="all">全部</button>
  </div>
</header>

<div class="workspace">
  <div class="pane">
    <div class="pane-head">
      <span>左：当前 v2.1.0 <b>AttnPool 热力图</b>（看模型现在盯哪儿）</span>
      <span id="metaInfo">—</span>
    </div>
    <div class="pane-body">
      <img id="hmImg" alt="heatmap">
    </div>
  </div>
  <div class="pane">
    <div class="pane-head">
      <span>右：<b>原图绿画笔涂抹</b>（按住左键涂出模型“应该看”的区域，滚轮调笔刷大小）</span>
      <span id="boxInfo">笔刷: 36px · 0 笔</span>
    </div>
    <div class="pane-body" id="canvasWrap">
      <canvas id="cv"></canvas>
    </div>
  </div>
</div>

<footer>
  <button class="btn" id="btnPrev">← 上一张</button>
  <button class="btn" id="btnUndo">撤销一笔 (Z)</button>
  <button class="btn red" id="btnClear">清空 (C)</button>
  <button class="btn" id="btnSmaller">笔刷 - ([)</button>
  <button class="btn" id="btnLarger">笔刷 + (])</button>
  <button class="btn amber" id="btnOk">没问题跳过 (K)</button>
  <button class="btn green" id="btnSaveNext">保存 &amp; 下一张 (Space / →)</button>
  <span style="border-left:1px solid var(--line);height:22px;margin:0 2px"></span>
  <button class="btn green" id="btnRelCol" title="原标签标错了，改为 collect">改判 collect</button>
  <button class="btn red" id="btnRelSkip" title="原标签标错了，改为 skip">改判 skip</button>
  <button class="btn amber" id="btnRelSusp" title="模糊/拿不准，改为 suspicious">改判 suspicious</button>
  <div class="hint">
    左键涂抹 · 滚轮/<kbd>[</kbd><kbd>]</kbd> 调粗细 · <kbd>Z</kbd> 撤销 · <kbd>K</kbd> 跳过 · <kbd>Space</kbd>/<kbd>→</kbd> 下一张
  </div>
</footer>
<div class="toast" id="toast"></div>

<script>
const S = {
  items: [], boxes: {}, filter: 'todo', idx: 0,
  curBoxes: [], curStrokes: [],
  drawing: false, activeStroke: null,
  brushNorm: 0.07, mouseX: -999, mouseY: -999,
  img: null, imgRect: {x:0,y:0,w:1,h:1}
};
const $ = id => document.getElementById(id);
const cv = $('cv'), ctx = cv.getContext('2d');
const maskCv = document.createElement('canvas');
const maskCtx = maskCv.getContext('2d');

function toast(msg){
  const d = document.createElement('div'); d.className = 't'; d.textContent = msg;
  $('toast').appendChild(d); setTimeout(()=>d.remove(), 1800);
}

function hasMask(rec){
  return !!(rec && ((rec.strokes && rec.strokes.length > 0) || (rec.boxes && rec.boxes.length > 0)));
}

function listFiltered(){
  return S.items.filter(it => {
    const rec = S.boxes[it.stem];
    if(S.filter === 'todo') return !rec;
    if(S.filter === 'done') return !!rec;
    if(S.filter === 'mistake') return (it.bucket === 'FP' || it.bucket === 'FN');
    if(S.filter === 'boundary') return it.bucket === 'boundary';
    if(S.filter === 'high') return it.bucket === 'high_collect' || it.bucket === 'high_skip';
    return true;
  });
}

function updateStats(){
  let boxed = 0, ok = 0;
  for(const k in S.boxes){
    const r = S.boxes[k];
    if(hasMask(r)) boxed++;
    else if(r && r.status === 'ok') ok++;
  }
  $('stTot').textContent = S.items.length;
  $('stBoxed').textContent = boxed;
  $('stOk').textContent = ok;
}

function fitCanvas(){
  const wrap = $('canvasWrap');
  const cw = wrap.clientWidth, ch = wrap.clientHeight;
  cv.width = cw; cv.height = ch;
  maskCv.width = cw; maskCv.height = ch;
  if(!S.img || !S.img.naturalWidth){ ctx.clearRect(0,0,cw,ch); return; }
  const iw = S.img.naturalWidth, ih = S.img.naturalHeight;
  const scale = Math.min(cw / iw, ch / ih);
  const dw = Math.round(iw * scale), dh = Math.round(ih * scale);
  const dx = Math.round((cw - dw) / 2), dy = Math.round((ch - dh) / 2);
  S.imgRect = { x: dx, y: dy, w: dw, h: dh };
  redraw();
}

function brushRadiusPx(){
  const r = S.imgRect;
  return Math.max(4, S.brushNorm * Math.min(r.w, r.h));
}

function drawStrokeOn(c, st, r){
  if(!st.pts || st.pts.length === 0) return;
  const rad = Math.max(2, st.r * Math.min(r.w, r.h));
  c.lineCap = 'round';
  c.lineJoin = 'round';
  c.lineWidth = rad * 2;
  c.strokeStyle = '#3fb950';
  c.fillStyle = '#3fb950';
  if(st.pts.length === 1){
    c.beginPath();
    c.arc(r.x + st.pts[0][0] * r.w, r.y + st.pts[0][1] * r.h, rad, 0, Math.PI * 2);
    c.fill();
  } else {
    c.beginPath();
    c.moveTo(r.x + st.pts[0][0] * r.w, r.y + st.pts[0][1] * r.h);
    for(let i = 1; i < st.pts.length; i++){
      c.lineTo(r.x + st.pts[i][0] * r.w, r.y + st.pts[i][1] * r.h);
    }
    c.stroke();
  }
}

function redraw(){
  ctx.clearRect(0, 0, cv.width, cv.height);
  if(!S.img || !S.img.naturalWidth) return;
  const r = S.imgRect;
  ctx.drawImage(S.img, r.x, r.y, r.w, r.h);

  // Composite all strokes + legacy boxes cleanly at uniform alpha (no dark overlap blobs!)
  maskCtx.clearRect(0, 0, maskCv.width, maskCv.height);
  maskCtx.save();
  maskCtx.beginPath();
  maskCtx.rect(r.x, r.y, r.w, r.h);
  maskCtx.clip();
  for(const b of S.curBoxes){
    maskCtx.fillStyle = '#3fb950';
    maskCtx.fillRect(r.x + b[0]*r.w, r.y + b[1]*r.h, (b[2]-b[0])*r.w, (b[3]-b[1])*r.h);
  }
  for(const st of S.curStrokes){
    drawStrokeOn(maskCtx, st, r);
  }
  if(S.activeStroke){
    drawStrokeOn(maskCtx, S.activeStroke, r);
  }
  maskCtx.restore();

  ctx.save();
  ctx.globalAlpha = 0.42;
  ctx.drawImage(maskCv, 0, 0);
  ctx.restore();

  // Draw brush cursor circle
  if(S.mouseX >= 0 && S.mouseY >= 0){
    const rad = brushRadiusPx();
    ctx.save();
    ctx.beginPath();
    ctx.arc(S.mouseX, S.mouseY, rad, 0, Math.PI * 2);
    ctx.strokeStyle = '#7ee787';
    ctx.lineWidth = 1.8;
    ctx.stroke();
    ctx.restore();
  }

  const totalCount = S.curStrokes.length + S.curBoxes.length;
  $('boxInfo').textContent = `笔刷: ${Math.round(brushRadiusPx()*2)}px · ${totalCount} 笔`;
}

function loadCurrent(){
  updateStats();
  const arr = listFiltered();
  if(arr.length === 0){
    $('stIdx').textContent = '0/0';
    $('metaInfo').textContent = '当前筛选已全部标完！';
    $('hmImg').src = '';
    S.img = null; S.curBoxes = []; S.curStrokes = []; redraw();
    return;
  }
  if(S.idx >= arr.length) S.idx = arr.length - 1;
  if(S.idx < 0) S.idx = 0;
  const it = arr[S.idx];
  $('stIdx').textContent = `${S.idx + 1}/${arr.length}`;
  const bcls = it.bucket.startsWith('high') ? 'high' : it.bucket;
  const saved = S.boxes[it.stem];
  const relTag = saved && saved.relabel ? ` · <span class="badge FP">已改判→${saved.relabel}</span>` : '';
  $('metaInfo').innerHTML = `<span class="badge ${bcls}">${it.bucket}</span> true=<b>${it.true_label}</b> · P(collect)=<b>${it.score.toFixed(4)}</b> · ${it.stem}${relTag}`;

  S.curBoxes = saved && saved.boxes ? saved.boxes.map(b => [...b]) : [];
  S.curStrokes = saved && saved.strokes ? saved.strokes.map(st => ({r: st.r, pts: st.pts.map(p => [...p])})) : [];

  $('hmImg').src = `/heatmap?stem=${encodeURIComponent(it.stem)}`;
  const img = new Image();
  img.onload = () => { S.img = img; fitCanvas(); };
  img.src = `/image?stem=${encodeURIComponent(it.stem)}`;
}

async function saveCurrent(status, advance, relabel){
  const arr = listFiltered();
  if(arr.length === 0) return;
  const it = arr[S.idx];
  const prevRel = (S.boxes[it.stem] && S.boxes[it.stem].relabel) || '';
  const payload = {
    stem: it.stem,
    path: it.path,
    true_label: it.true_label,
    status: status,
    relabel: relabel !== undefined ? relabel : prevRel,
    boxes: status === 'ok' ? [] : S.curBoxes,
    strokes: status === 'ok' ? [] : S.curStrokes,
  };
  const resp = await fetch('/api/save', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  if(resp.ok){
    S.boxes[it.stem] = payload;
    const msg = status === 'relabel' ? `已改判标签 → ${payload.relabel}` : (status === 'ok' ? '已标记注意力 OK' : `已保存 (${payload.strokes.length + payload.boxes.length} 笔)`);
    toast(msg);
    if(advance){
      if(S.filter !== 'todo') S.idx++;
      loadCurrent();
    } else {
      updateStats();
    }
  }
}

function toNormPt(clientX, clientY){
  const rect = cv.getBoundingClientRect();
  const mx = clientX - rect.left, my = clientY - rect.top;
  S.mouseX = mx; S.mouseY = my;
  const r = S.imgRect;
  const nx = Math.max(0, Math.min(1, (mx - r.x) / r.w));
  const ny = Math.max(0, Math.min(1, (my - r.y) / r.h));
  return [+nx.toFixed(4), +ny.toFixed(4)];
}

cv.addEventListener('mousedown', e => {
  if(e.button !== 0 || !S.img) return;
  S.drawing = true;
  const pt = toNormPt(e.clientX, e.clientY);
  S.activeStroke = { r: +S.brushNorm.toFixed(4), pts: [pt] };
  redraw();
});
cv.addEventListener('mousemove', e => {
  const pt = toNormPt(e.clientX, e.clientY);
  if(S.drawing && S.activeStroke){
    const prev = S.activeStroke.pts[S.activeStroke.pts.length - 1];
    const dist = Math.hypot(pt[0] - prev[0], pt[1] - prev[1]);
    if(dist >= 0.008){
      S.activeStroke.pts.push(pt);
    }
  }
  redraw();
});
cv.addEventListener('mouseleave', () => { S.mouseX = -999; S.mouseY = -999; redraw(); });
window.addEventListener('mouseup', () => {
  if(!S.drawing) return;
  S.drawing = false;
  if(S.activeStroke && S.activeStroke.pts.length > 0){
    S.curStrokes.push(S.activeStroke);
  }
  S.activeStroke = null;
  redraw();
});
cv.addEventListener('wheel', e => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.15 : 0.87;
  S.brushNorm = Math.max(0.015, Math.min(0.25, S.brushNorm * factor));
  redraw();
}, { passive: false });

function undoOne(){
  if(S.curStrokes.length > 0) S.curStrokes.pop();
  else if(S.curBoxes.length > 0) S.curBoxes.pop();
  redraw();
}

$('btnUndo').onclick = undoOne;
$('btnClear').onclick = () => { S.curStrokes = []; S.curBoxes = []; redraw(); };
$('btnSmaller').onclick = () => { S.brushNorm = Math.max(0.015, S.brushNorm * 0.82); redraw(); };
$('btnLarger').onclick = () => { S.brushNorm = Math.min(0.25, S.brushNorm * 1.22); redraw(); };
$('btnPrev').onclick = () => { S.idx = Math.max(0, S.idx - 1); loadCurrent(); };
$('btnOk').onclick = () => saveCurrent('ok', true);
$('btnRelCol').onclick = () => saveCurrent('relabel', true, 'collect');
$('btnRelSkip').onclick = () => saveCurrent('relabel', true, 'skip');
$('btnRelSusp').onclick = () => saveCurrent('relabel', true, 'suspicious');
$('btnSaveNext').onclick = () => {
  if(S.curStrokes.length === 0 && S.curBoxes.length === 0){ toast('请先用绿画笔涂抹区域，或按 K 标记没问题'); return; }
  saveCurrent('boxed', true);
};

document.querySelectorAll('.filters .btn').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('.filters .btn').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    S.filter = b.dataset.f;
    S.idx = 0;
    loadCurrent();
  };
});

window.addEventListener('keydown', e => {
  if(e.key === 'z' || e.key === 'Z'){ undoOne(); }
  else if(e.key === 'c' || e.key === 'C'){ S.curStrokes = []; S.curBoxes = []; redraw(); }
  else if(e.key === '['){ S.brushNorm = Math.max(0.015, S.brushNorm * 0.82); redraw(); }
  else if(e.key === ']'){ S.brushNorm = Math.min(0.25, S.brushNorm * 1.22); redraw(); }
  else if(e.key === 'k' || e.key === 'K'){ saveCurrent('ok', true); }
  else if(e.key === ' ' || e.key === 'ArrowRight' || e.key === 's' || e.key === 'S'){
    e.preventDefault();
    if(S.curStrokes.length > 0 || S.curBoxes.length > 0) saveCurrent('boxed', true);
    else if(e.key === 'ArrowRight'){ S.idx++; loadCurrent(); }
    else toast('请先用绿画笔涂抹区域，或按 K 跳过');
  }
  else if(e.key === 'ArrowLeft'){ S.idx = Math.max(0, S.idx - 1); loadCurrent(); }
});
window.addEventListener('resize', fitCanvas);

(async () => {
  const resp = await fetch('/api/init');
  const data = await resp.json();
  S.items = data.items || [];
  S.boxes = data.boxes || {};
  loadCurrent();
})();
</script>
</body>
</html>
"""


def build_train_queue(
    run_dir: Path,
    bench_dir: Path,
    model: FlexibleClassifier,
    threshold: float,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    *,
    boundary_n: int = 80,
    high_each_n: int = 40,
) -> list[dict[str, Any]]:
    """Score dataset_bench/train ONLY and build priority queue: FP/FN -> boundary -> high-conf samples."""
    lb = LetterboxResize(224)
    samples = load_split_samples(bench_dir, "train", ("skip", "collect"))
    records: list[dict[str, Any]] = []

    with torch.no_grad():
        for i in range(0, len(samples), 64):
            batch = samples[i : i + 64]
            xs = []
            for p, _ in batch:
                with Image.open(p) as im:
                    arr = np.asarray(lb(im.convert("RGB")), dtype=np.float32).transpose(2, 0, 1) / 255.0
                    arr = (arr - mean) / std
                    xs.append(torch.from_numpy(arr[None, ...]))
            x = torch.cat(xs, dim=0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                probs = torch.softmax(model(x).float(), dim=-1)[:, 1].cpu().numpy()
            for (p, y), prob in zip(batch, probs.tolist()):
                pred = 1 if prob >= threshold else 0
                records.append(
                    {
                        "stem": p.stem,
                        "path": str(p),
                        "true_label": "collect" if y == 1 else "skip",
                        "pred_label": "collect" if pred == 1 else "skip",
                        "score": round(float(prob), 4),
                        "dist": abs(float(prob) - threshold),
                    }
                )

    used: set[str] = set()
    queue: list[dict[str, Any]] = []

    # 1. All train FP & FN mistakes
    fps = sorted([r for r in records if r["true_label"] == "skip" and r["pred_label"] == "collect"], key=lambda r: -r["score"])
    fns = sorted([r for r in records if r["true_label"] == "collect" and r["pred_label"] == "skip"], key=lambda r: r["score"])
    for r in fps:
        r["bucket"] = "FP"
        queue.append(r)
        used.add(r["stem"])
    for r in fns:
        r["bucket"] = "FN"
        queue.append(r)
        used.add(r["stem"])

    # 2. Boundary low-confidence items closest to threshold
    boundary = sorted([r for r in records if r["stem"] not in used], key=lambda r: r["dist"])[:boundary_n]
    for r in boundary:
        r["bucket"] = "boundary"
        queue.append(r)
        used.add(r["stem"])

    # 3. Sampled high-confidence collect & skip
    rng = random.Random(42)
    hi_col = [r for r in records if r["stem"] not in used and r["true_label"] == "collect" and r["score"] >= 0.90]
    hi_skp = [r for r in records if r["stem"] not in used and r["true_label"] == "skip" and r["score"] <= 0.10]
    rng.shuffle(hi_col)
    rng.shuffle(hi_skp)
    for r in hi_col[:high_each_n]:
        r["bucket"] = "high_collect"
        queue.append(r)
        used.add(r["stem"])
    for r in hi_skp[:high_each_n]:
        r["bucket"] = "high_skip"
        queue.append(r)
        used.add(r["stem"])

    print(
        f"[queue] train total={len(records)} -> FP={len(fps)}, FN={len(fns)}, "
        f"boundary={len(boundary)}, high_collect={min(len(hi_col), high_each_n)}, "
        f"high_skip={min(len(hi_skp), high_each_n)} | queue={len(queue)}",
        flush=True,
    )
    return queue


def main() -> int:
    parser = argparse.ArgumentParser(description="Focus bounding-box annotator WebUI for SigLIP attention steering")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--bench-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--boxes-path", type=Path, default=DEFAULT_BOXES_PATH)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--rebuild-queue", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.run_dir / "ckpt" / "best.pt", map_location="cpu", weights_only=False)
    mcfg = json.loads((args.run_dir / "model_config.json").read_text(encoding="utf-8"))
    ecfg = ckpt["exp"]
    threshold = float(mcfg["threshold"])
    fill_rgb = tuple(int(c) for c in mcfg.get("letterbox_fill", [124, 116, 104]))

    model = FlexibleClassifier(
        ecfg["backbone"],
        num_classes=ecfg["num_classes"],
        img_size=ecfg["image_size"],
        pool_mode=ecfg.get("pool_mode", "default"),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    lb = LetterboxResize(ecfg["image_size"], fill=fill_rgb)
    mean = np.array(mcfg["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.array(mcfg["std"], dtype=np.float32).reshape(3, 1, 1)

    queue_path = args.run_dir / "attn_box_queue.json"
    if queue_path.is_file() and not args.rebuild_queue:
        queue_items = json.loads(queue_path.read_text(encoding="utf-8"))
        print(f"[queue] Loaded cached queue ({len(queue_items)} items) from {queue_path}", flush=True)
    else:
        queue_items = build_train_queue(args.run_dir, args.bench_dir, model, threshold, mean, std, device)
        queue_path.write_text(json.dumps(queue_items, ensure_ascii=False, indent=2), encoding="utf-8")

    by_stem = {it["stem"]: it for it in queue_items}
    boxes_lock = threading.Lock()
    hm_lock = threading.Lock()
    hm_cache: dict[str, bytes] = {}

    if args.boxes_path.is_file():
        boxes_data: dict[str, Any] = json.loads(args.boxes_path.read_text(encoding="utf-8"))
    else:
        boxes_data = {}

    def render_heatmap_jpeg(stem: str) -> bytes | None:
        if stem in hm_cache:
            return hm_cache[stem]
        it = by_stem.get(stem)
        if not it:
            return None
        with Image.open(it["path"]) as im:
            pil_lb = lb(ImageOps.exif_transpose(im).convert("RGB"))
        arr = np.asarray(pil_lb, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - mean) / std
        tensor = torch.from_numpy(arr[None, ...])
        with hm_lock:
            pool_cam, _ = extract_siglip_maps(model, tensor, device)
        view = pil_lb.resize((448, 448), Image.Resampling.BICUBIC)
        ov = overlay_heatmap(view, pool_cam, alpha=0.48)
        buf = io.BytesIO()
        ov.save(buf, format="JPEG", quality=90)
        data = buf.getvalue()
        hm_cache[stem] = data
        return data

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/":
                self._send(HTTPStatus.OK, HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/init":
                with boxes_lock:
                    payload = json.dumps({"items": queue_items, "boxes": boxes_data}, ensure_ascii=False).encode("utf-8")
                self._send(HTTPStatus.OK, payload, "application/json; charset=utf-8")
                return
            if parsed.path == "/image":
                stem = (qs.get("stem") or [""])[0]
                it = by_stem.get(stem)
                if not it or not Path(it["path"]).is_file():
                    self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                    return
                self._send(HTTPStatus.OK, Path(it["path"]).read_bytes(), "image/jpeg")
                return
            if parsed.path == "/heatmap":
                stem = (qs.get("stem") or [""])[0]
                jpg = render_heatmap_jpeg(stem)
                if jpg is None:
                    self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                    return
                self._send(HTTPStatus.OK, jpg, "image/jpeg")
                return
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/save":
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            stem = str(body.get("stem", "")).strip()
            if not stem or stem not in by_stem:
                self._send(HTTPStatus.BAD_REQUEST, b'{"ok":false}', "application/json")
                return
            with boxes_lock:
                boxes_data[stem] = {
                    "stem": stem,
                    "path": by_stem[stem]["path"],
                    "true_label": by_stem[stem]["true_label"],
                    "status": str(body.get("status", "boxed")),
                    "relabel": str(body.get("relabel", "") or ""),
                    "boxes": body.get("boxes") or [],
                    "strokes": body.get("strokes") or [],
                }
                args.boxes_path.parent.mkdir(parents=True, exist_ok=True)
                args.boxes_path.write_text(
                    json.dumps(boxes_data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            self._send(HTTPStatus.OK, b'{"ok":true}', "application/json")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"\n[READY] Focus Box Annotator WebUI running at http://{args.host}:{args.port}/", flush=True)
    print(f"[DATA]  Boxes saved to: {args.boxes_path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
