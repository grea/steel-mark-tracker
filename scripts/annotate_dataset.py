#!/usr/bin/env python3
"""Zero-extra-dependency local Web YOLO Annotator (FastAPI + HTML5 Canvas).

Designed for ultra-fast field labeling of 40~80 extracted frames (e.g. closed laptops on carts):
  - Left-drag to draw a box; drag inside a box to move it; drag corners to resize
  - Right-click (or select + Delete/Backspace) to delete a box
  - Keyboard shortcuts: A/Left (Prev), D/Right (Next), C (Copy boxes from previous frame),
    X (Mark empty hard-negative frame), Z (Undo), 1..9 (Switch class)
  - Optional --prelabel-model (.onnx or .pt) for one-click semi-auto pre-labeling
  - One-click Train/Val 85/15 split & dataset.yaml generation

Usage:
  python scripts/annotate_dataset.py --dataset datasets/closed_laptop --port 8090
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from scripts.train_finetune import IMAGE_EXTS, load_classes, prepare_yolo_dataset


class YoloBox(BaseModel):
    cls: int = 0
    cx: float
    cy: float
    w: float
    h: float


class SaveLabelsRequest(BaseModel):
    boxes: list[YoloBox]
    mark_negative: bool = False


class SplitRequest(BaseModel):
    val_ratio: float = 0.15


def _read_yolo_txt(lbl_path: Path) -> list[dict[str, float | int]]:
    if not lbl_path.exists():
        return []
    boxes: list[dict[str, float | int]] = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            boxes.append(
                {
                    "cls": int(float(parts[0])),
                    "cx": float(parts[1]),
                    "cy": float(parts[2]),
                    "w": float(parts[3]),
                    "h": float(parts[4]),
                }
            )
        except ValueError:
            continue
    return boxes


def _write_yolo_txt(lbl_path: Path, boxes: list[YoloBox], mark_negative: bool = False) -> None:
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    if not boxes and not mark_negative:
        if lbl_path.exists():
            lbl_path.unlink()
        return
    lines = [
        f"{int(b.cls)} {min(max(b.cx, 0.0), 1.0):.6f} {min(max(b.cy, 0.0), 1.0):.6f} "
        f"{min(max(b.w, 0.001), 1.0):.6f} {min(max(b.h, 0.001), 1.0):.6f}"
        for b in boxes
    ]
    lbl_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def _load_prelabel_detector(model_path: str | Path | None, conf: float = 0.25):
    if not model_path:
        return None
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Prelabel model not found: {p}")
    from src.detection.detector import OnnxYoloDetector, UltralyticsYoloDetector

    if p.suffix.lower() == ".onnx":
        return OnnxYoloDetector(p, target_classes=[], conf_threshold=conf, iou_threshold=0.55)
    return UltralyticsYoloDetector(p, target_classes=[], conf_threshold=conf, iou_threshold=0.55)


ANNOTATOR_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>极轻量本地 YOLO 标注台（合盖笔记本微调）</title>
  <style>
    :root { --bg:#0b1120; --panel:#111827; --panel2:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --blue:#38bdf8; --green:#34d399; --amber:#fbbf24; --red:#f87171; }
    * { box-sizing: border-box; }
    body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); font-size:13px; height:100vh; display:flex; flex-direction:column; }
    header { background:#0f172a; border-bottom:1px solid var(--border); padding:10px 16px; display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }
    .title { font-weight:800; font-size:15px; display:flex; align-items:center; gap:10px; }
    .chip { background:var(--panel2); border:1px solid var(--border); border-radius:999px; padding:3px 10px; font-size:12px; color:#cbd5e1; }
    .chip strong { color:var(--green); }
    .bar { background:var(--panel); border-bottom:1px solid var(--border); padding:8px 16px; display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; }
    .grp { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
    button, select { font-family:inherit; font-size:12.5px; border-radius:6px; border:1px solid var(--border); background:var(--panel2); color:var(--text); padding:6px 10px; cursor:pointer; font-weight:600; }
    button:hover { border-color:var(--blue); }
    .btn-primary { background:#0284c7; border-color:#0284c7; color:#fff; }
    .btn-success { background:#047857; border-color:#059669; color:#fff; }
    .btn-warn { background:#b45309; border-color:#d97706; color:#fff; }
    .btn-danger { background:#991b1b; border-color:#dc2626; color:#fff; }
    .workspace { flex:1; display:grid; grid-template-columns:230px 1fr 250px; min-height:0; }
    .sidebar { background:var(--panel); border-right:1px solid var(--border); overflow:auto; padding:8px; }
    .sidebar-right { background:var(--panel); border-left:1px solid var(--border); overflow:auto; padding:12px; display:flex; flex-direction:column; gap:12px; }
    .img-item { padding:6px 8px; border-radius:6px; cursor:pointer; display:flex; align-items:center; justify-content:space-between; gap:6px; font-size:12px; border:1px solid transparent; margin-bottom:3px; }
    .img-item:hover { background:var(--panel2); }
    .img-item.active { background:#0c4a6e; border-color:var(--blue); }
    .badge { padding:1px 6px; border-radius:999px; font-size:10.5px; font-weight:700; }
    .b-ok { background:rgba(5,150,105,0.22); color:var(--green); }
    .b-neg { background:rgba(217,119,6,0.22); color:var(--amber); }
    .b-todo { background:rgba(148,163,184,0.15); color:var(--muted); }
    .stage { background:#020617; display:flex; align-items:center; justify-content:center; overflow:auto; padding:12px; position:relative; }
    canvas { max-width:100%; max-height:100%; border:1px solid var(--border); border-radius:6px; cursor:crosshair; display:block; }
    .box-row { background:var(--panel2); border:1px solid var(--border); border-radius:6px; padding:6px 8px; display:flex; align-items:center; justify-content:space-between; margin-bottom:5px; font-size:12px; }
    .box-row.sel { border-color:var(--amber); }
    .kbd { background:#0f172a; border:1px solid var(--border); border-radius:4px; padding:1px 5px; font-size:11px; color:var(--blue); font-family:monospace; }
    .help { font-size:11.5px; color:var(--muted); line-height:1.7; }
    .toast { position:fixed; bottom:18px; right:18px; background:#0f172a; border:1px solid var(--green); color:var(--green); padding:8px 14px; border-radius:8px; font-size:12.5px; display:none; box-shadow:0 8px 24px rgba(0,0,0,0.5); }
  </style>
</head>
<body>
  <header>
    <div class="title">
      <span>🎯 极轻量本地 YOLO 标注台</span>
      <span class="chip" id="dsName">dataset</span>
    </div>
    <div class="grp">
      <span class="chip">进度: <strong id="progressChip">0 / 0</strong></span>
      <span class="chip">总框数: <strong id="totalBoxChip">0</strong></span>
      <button class="btn-success" id="btnSplit" type="button">📦 划分 Train/Val (85/15)</button>
    </div>
  </header>

  <section class="bar">
    <div class="grp">
      <button id="btnPrev" type="button">← 上一张 (A)</button>
      <button id="btnNext" type="button">下一张 (D) →</button>
      <select id="clsSelect"></select>
      <button class="btn-primary" id="btnCopyPrev" type="button" title="复制上一张图的框，再微调位置">📋 复制上一帧框 (C)</button>
      <button class="btn-warn" id="btnNegative" type="button" title="无目标负样本（空走廊/无笔记本）">⊘ 标为空背景负样本 (X)</button>
      <button id="btnPrelabel" type="button" style="display:none">⚡ 模型预标当前帧</button>
      <button class="btn-danger" id="btnClear" type="button">清空本帧</button>
    </div>
    <div class="grp">
      <span id="curFileLabel" style="color:var(--muted);font-size:12px">--</span>
    </div>
  </section>

  <div class="workspace">
    <aside class="sidebar" id="imgList"></aside>
    <main class="stage">
      <canvas id="canvas"></canvas>
    </main>
    <aside class="sidebar-right">
      <div>
        <div style="font-weight:700;margin-bottom:8px;">当前帧标注框 (<span id="curBoxCount">0</span>)</div>
        <div id="boxList"></div>
      </div>
      <div class="help">
        <div style="font-weight:700;color:var(--text);margin-bottom:4px;">快捷操作</div>
        <div>• <strong>左键拖拽</strong>：框选单台合盖笔记本（别框推车扶手！）</div>
        <div>• <strong>拖框内部</strong>：平移已有框（配合 <span class="kbd">C</span> 极速连标）</div>
        <div>• <strong>右键点框</strong> 或 <span class="kbd">Del</span>：删除选中框</div>
        <div>• <span class="kbd">A</span> / <span class="kbd">D</span>：切换上/下一张（自动保存）</div>
        <div>• <span class="kbd">C</span>：复制上一张框 &nbsp; <span class="kbd">Z</span>：撤销</div>
        <div>• <span class="kbd">X</span>：标为空背景负样本（抑制玻璃/茶几误检）</div>
      </div>
      <div id="splitResult" style="font-size:12px;color:var(--green);word-break:break-all;"></div>
    </aside>
  </div>
  <div class="toast" id="toast"></div>

  <script>
    const COLORS = ['#34d399', '#38bdf8', '#fbbf24', '#c084fc', '#f87171', '#2dd4bf'];
    let dataset = { classes: ['closed_laptop'], images: [], has_prelabel: false, dataset_dir: '' };
    let curIdx = 0;
    let boxes = []; // [{cls, cx, cy, w, h}]
    let undoStack = [];
    let selectedIdx = -1;
    let img = new Image();
    let dragMode = null; // 'draw' | 'move'
    let dragStart = null;
    let moveOrig = null;
    let mousePos = null;

    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');

    function showToast(msg) {
      const t = document.getElementById('toast');
      t.textContent = msg;
      t.style.display = 'block';
      clearTimeout(t._tm);
      t._tm = setTimeout(() => { t.style.display = 'none'; }, 2400);
    }

    async function fetchJSON(url, opts = {}) {
      const r = await fetch(url, opts);
      if (!r.ok) throw new Error(await r.text());
      return r.json();
    }

    async function refreshDataset(keepIdx = true) {
      dataset = await fetchJSON('/api/dataset');
      document.getElementById('dsName').textContent = dataset.dataset_dir;
      document.getElementById('btnPrelabel').style.display = dataset.has_prelabel ? '' : 'none';
      const sel = document.getElementById('clsSelect');
      const prevCls = sel.value || '0';
      sel.innerHTML = dataset.classes.map((c, i) => `<option value="${i}">[${i}] ${c}</option>`).join('');
      sel.value = prevCls;

      const labeled = dataset.images.filter(x => x.labeled).length;
      const totalBoxes = dataset.images.reduce((s, x) => s + x.box_count, 0);
      document.getElementById('progressChip').textContent = `${labeled} / ${dataset.images.length}`;
      document.getElementById('totalBoxChip').textContent = `${totalBoxes}`;

      renderImgList();
      if (!keepIdx && dataset.images.length > 0) {
        const firstTodo = dataset.images.findIndex(x => !x.labeled);
        await loadImage(firstTodo >= 0 ? firstTodo : 0);
      }
    }

    function renderImgList() {
      const list = document.getElementById('imgList');
      list.innerHTML = dataset.images.map((item, i) => {
        const cls = item.labeled ? (item.box_count > 0 ? 'b-ok' : 'b-neg') : 'b-todo';
        const txt = item.labeled ? (item.box_count > 0 ? `${item.box_count}框` : '负样本') : '待标';
        return `<div class="img-item ${i === curIdx ? 'active' : ''}" onclick="loadImage(${i})">
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${i+1}. ${item.name}</span>
          <span class="badge ${cls}">${txt}</span>
        </div>`;
      }).join('');
    }

    window.loadImage = async (idx) => {
      if (idx < 0 || idx >= dataset.images.length) return;
      curIdx = idx;
      selectedIdx = -1;
      undoStack = [];
      const item = dataset.images[curIdx];
      document.getElementById('curFileLabel').textContent = `${curIdx + 1}/${dataset.images.length} · ${item.name}`;
      renderImgList();

      const lbl = await fetchJSON(`/api/labels/${encodeURIComponent(item.name)}`);
      boxes = lbl.boxes || [];
      renderBoxList();

      img = new Image();
      img.onload = () => {
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        draw();
      };
      img.src = `/api/image/${encodeURIComponent(item.name)}`;
    };

    function pushUndo() {
      undoStack.push(JSON.parse(JSON.stringify(boxes)));
      if (undoStack.length > 30) undoStack.shift();
    }

    async function saveCurrent(markNegative = false) {
      if (!dataset.images.length) return;
      const item = dataset.images[curIdx];
      await fetchJSON(`/api/labels/${encodeURIComponent(item.name)}`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ boxes, mark_negative: markNegative })
      });
      await refreshDataset(true);
    }

    function renderBoxList() {
      document.getElementById('curBoxCount').textContent = boxes.length;
      const el = document.getElementById('boxList');
      if (!boxes.length) {
        el.innerHTML = '<div style="color:var(--muted);font-size:12px;">暂无框（左键拖画，或按 C 复制上一帧）</div>';
        return;
      }
      el.innerHTML = boxes.map((b, i) => {
        const cname = dataset.classes[b.cls] || `cls_${b.cls}`;
        return `<div class="box-row ${i === selectedIdx ? 'sel' : ''}" onclick="selectBox(${i})">
          <span><strong>#${i+1}</strong> ${cname} (${(b.w*100).toFixed(0)}%×${(b.h*100).toFixed(0)}%)</span>
          <button style="padding:2px 6px;font-size:11px;" onclick="event.stopPropagation();deleteBox(${i})">✕</button>
        </div>`;
      }).join('');
    }

    window.selectBox = (i) => { selectedIdx = i; renderBoxList(); draw(); };
    window.deleteBox = async (i) => {
      pushUndo();
      boxes.splice(i, 1);
      selectedIdx = -1;
      renderBoxList();
      draw();
      await saveCurrent(false);
    };

    function canvasPt(e) {
      const r = canvas.getBoundingClientRect();
      return {
        x: (e.clientX - r.left) * (canvas.width / r.width),
        y: (e.clientY - r.top) * (canvas.height / r.height)
      };
    }

    function hitBox(px, py) {
      const W = canvas.width, H = canvas.height;
      for (let i = boxes.length - 1; i >= 0; i--) {
        const b = boxes[i];
        const x1 = (b.cx - b.w/2) * W, x2 = (b.cx + b.w/2) * W;
        const y1 = (b.cy - b.h/2) * H, y2 = (b.cy + b.h/2) * H;
        if (px >= x1 && px <= x2 && py >= y1 && py <= y2) return i;
      }
      return -1;
    }

    function draw() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (img.complete && img.naturalWidth > 0) ctx.drawImage(img, 0, 0);
      const W = canvas.width, H = canvas.height;

      // Crosshair guide
      if (mousePos && dragMode !== 'move') {
        ctx.save();
        ctx.strokeStyle = 'rgba(56,189,248,0.35)';
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(mousePos.x, 0); ctx.lineTo(mousePos.x, H);
        ctx.moveTo(0, mousePos.y); ctx.lineTo(W, mousePos.y);
        ctx.stroke();
        ctx.restore();
      }

      boxes.forEach((b, i) => {
        const col = i === selectedIdx ? '#fbbf24' : COLORS[b.cls % COLORS.length];
        const x = (b.cx - b.w/2) * W, y = (b.cy - b.h/2) * H;
        const bw = b.w * W, bh = b.h * H;
        ctx.strokeStyle = col;
        ctx.lineWidth = i === selectedIdx ? 3 : 2;
        ctx.strokeRect(x, y, bw, bh);
        ctx.fillStyle = col + '28';
        ctx.fillRect(x, y, bw, bh);
        const label = `#${i+1} ${dataset.classes[b.cls] || b.cls}`;
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(x, Math.max(0, y - 18), label.length * 7.5 + 8, 18);
        ctx.fillStyle = col;
        ctx.font = 'bold 12px sans-serif';
        ctx.fillText(label, x + 4, Math.max(13, y - 4));
      });

      if (dragMode === 'draw' && dragStart && mousePos) {
        const x = Math.min(dragStart.x, mousePos.x), y = Math.min(dragStart.y, mousePos.y);
        const bw = Math.abs(mousePos.x - dragStart.x), bh = Math.abs(mousePos.y - dragStart.y);
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, bw, bh);
      }
    }

    canvas.addEventListener('contextmenu', async (e) => {
      e.preventDefault();
      const pt = canvasPt(e);
      const hit = hitBox(pt.x, pt.y);
      if (hit >= 0) await deleteBox(hit);
    });

    canvas.addEventListener('mousedown', (e) => {
      if (e.button !== 0) return;
      const pt = canvasPt(e);
      const hit = hitBox(pt.x, pt.y);
      if (hit >= 0 && !e.shiftKey) {
        selectedIdx = hit;
        dragMode = 'move';
        dragStart = pt;
        moveOrig = { ...boxes[hit] };
        pushUndo();
        renderBoxList();
        draw();
      } else {
        selectedIdx = -1;
        dragMode = 'draw';
        dragStart = pt;
        mousePos = pt;
        draw();
      }
    });

    canvas.addEventListener('mousemove', (e) => {
      mousePos = canvasPt(e);
      if (dragMode === 'move' && selectedIdx >= 0 && moveOrig) {
        const dx = (mousePos.x - dragStart.x) / canvas.width;
        const dy = (mousePos.y - dragStart.y) / canvas.height;
        boxes[selectedIdx].cx = Math.min(Math.max(moveOrig.cx + dx, boxes[selectedIdx].w/2), 1 - boxes[selectedIdx].w/2);
        boxes[selectedIdx].cy = Math.min(Math.max(moveOrig.cy + dy, boxes[selectedIdx].h/2), 1 - boxes[selectedIdx].h/2);
      }
      draw();
    });

    window.addEventListener('mouseup', async () => {
      if (!dragMode) return;
      if (dragMode === 'draw' && dragStart && mousePos) {
        const bw = Math.abs(mousePos.x - dragStart.x);
        const bh = Math.abs(mousePos.y - dragStart.y);
        if (bw >= 6 && bh >= 6) {
          pushUndo();
          const x1 = Math.min(dragStart.x, mousePos.x), y1 = Math.min(dragStart.y, mousePos.y);
          boxes.push({
            cls: parseInt(document.getElementById('clsSelect').value || '0', 10),
            cx: (x1 + bw / 2) / canvas.width,
            cy: (y1 + bh / 2) / canvas.height,
            w: bw / canvas.width,
            h: bh / canvas.height
          });
          selectedIdx = boxes.length - 1;
          renderBoxList();
          await saveCurrent(false);
        }
      } else if (dragMode === 'move') {
        renderBoxList();
        await saveCurrent(false);
      }
      dragMode = null;
      dragStart = null;
      moveOrig = null;
      draw();
    });

    document.getElementById('btnPrev').onclick = () => loadImage(curIdx - 1);
    document.getElementById('btnNext').onclick = () => loadImage(curIdx + 1);
    document.getElementById('btnClear').onclick = async () => {
      pushUndo(); boxes = []; selectedIdx = -1; renderBoxList(); draw(); await saveCurrent(false);
    };
    document.getElementById('btnNegative').onclick = async () => {
      pushUndo(); boxes = []; selectedIdx = -1; renderBoxList(); draw(); await saveCurrent(true);
      showToast('已标记为空背景负样本');
      if (curIdx + 1 < dataset.images.length) loadImage(curIdx + 1);
    };
    document.getElementById('btnCopyPrev').onclick = async () => {
      if (curIdx <= 0) return;
      const prev = await fetchJSON(`/api/labels/${encodeURIComponent(dataset.images[curIdx - 1].name)}`);
      if (!prev.boxes || !prev.boxes.length) { showToast('上一帧没有标注框'); return; }
      pushUndo();
      boxes = prev.boxes.map(b => ({ ...b }));
      selectedIdx = -1;
      renderBoxList(); draw();
      await saveCurrent(false);
      showToast(`已复制上一帧 ${boxes.length} 个框，直接拖动微调即可`);
    };
    document.getElementById('btnPrelabel').onclick = async () => {
      const item = dataset.images[curIdx];
      const res = await fetchJSON(`/api/prelabel/${encodeURIComponent(item.name)}`, { method: 'POST' });
      pushUndo();
      boxes = res.boxes || [];
      renderBoxList(); draw();
      await saveCurrent(false);
      showToast(`模型预标完成：${boxes.length} 个框`);
    };
    document.getElementById('btnSplit').onclick = async () => {
      try {
        const res = await fetchJSON('/api/split', {
          method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ val_ratio: 0.15 })
        });
        document.getElementById('splitResult').innerHTML =
          `✅ 划分完成！Train: ${res.train_frames} 张 / Val: ${res.val_frames} 张（总框数 ${res.total_boxes}，负样本 ${res.negative_frames}）<br/>` +
          `配置已保存：${res.dataset_yaml}<br/>接下来运行：<br/><code>.venv/bin/python scripts/train_finetune.py --dataset ${dataset.dataset_dir}</code>`;
        showToast('Train/Val 划分与 dataset.yaml 已生成！');
      } catch (err) {
        showToast('划分失败: ' + err.message);
      }
    };

    window.addEventListener('keydown', async (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
      const k = e.key.toLowerCase();
      if (k === 'a' || e.key === 'ArrowLeft') loadImage(curIdx - 1);
      else if (k === 'd' || e.key === 'ArrowRight') loadImage(curIdx + 1);
      else if (k === 'c') document.getElementById('btnCopyPrev').click();
      else if (k === 'x') document.getElementById('btnNegative').click();
      else if (k === 'z' && undoStack.length) {
        boxes = undoStack.pop(); selectedIdx = -1; renderBoxList(); draw(); await saveCurrent(false);
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && selectedIdx >= 0) {
        await deleteBox(selectedIdx);
      } else if (k >= '1' && k <= '9') {
        const ci = parseInt(k, 10) - 1;
        if (ci < dataset.classes.length) document.getElementById('clsSelect').value = String(ci);
      }
    });

    refreshDataset(false);
  </script>
</body>
</html>
"""


def create_annotator_app(dataset_dir: str | Path, prelabel_model: str | Path | None = None, conf: float = 0.25) -> FastAPI:
    ds_root = Path(dataset_dir).resolve()
    raw_img_dir = ds_root / "images" / "raw"
    raw_lbl_dir = ds_root / "labels" / "raw"
    raw_img_dir.mkdir(parents=True, exist_ok=True)
    raw_lbl_dir.mkdir(parents=True, exist_ok=True)

    detector = _load_prelabel_detector(prelabel_model, conf=conf)
    app = FastAPI(title="Local YOLO Annotator")

    def _safe_img_path(filename: str) -> Path:
        p = (raw_img_dir / Path(filename).name).resolve()
        if p.parent != raw_img_dir or not p.exists():
            raise HTTPException(status_code=404, detail=f"Image not found: {filename}")
        return p

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(ANNOTATOR_HTML)

    @app.get("/api/dataset")
    def api_dataset() -> dict[str, Any]:
        classes = load_classes(ds_root)
        images = []
        for p in sorted(raw_img_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl_p = raw_lbl_dir / f"{p.stem}.txt"
            labeled = lbl_p.exists()
            boxes = _read_yolo_txt(lbl_p) if labeled else []
            images.append(
                {
                    "name": p.name,
                    "labeled": labeled,
                    "box_count": len(boxes),
                    "is_negative": labeled and len(boxes) == 0,
                }
            )
        return {
            "dataset_dir": str(ds_root),
            "classes": classes,
            "images": images,
            "has_prelabel": detector is not None,
        }

    @app.get("/api/image/{filename}")
    def api_image(filename: str) -> FileResponse:
        return FileResponse(_safe_img_path(filename))

    @app.get("/api/labels/{filename}")
    def api_get_labels(filename: str) -> dict[str, Any]:
        img_p = _safe_img_path(filename)
        lbl_p = raw_lbl_dir / f"{img_p.stem}.txt"
        return {"filename": img_p.name, "labeled": lbl_p.exists(), "boxes": _read_yolo_txt(lbl_p)}

    @app.post("/api/labels/{filename}")
    def api_save_labels(filename: str, req: SaveLabelsRequest) -> dict[str, Any]:
        img_p = _safe_img_path(filename)
        lbl_p = raw_lbl_dir / f"{img_p.stem}.txt"
        _write_yolo_txt(lbl_p, req.boxes, mark_negative=req.mark_negative)
        return {"ok": True, "filename": img_p.name, "box_count": len(req.boxes)}

    @app.post("/api/prelabel/{filename}")
    def api_prelabel(filename: str) -> dict[str, Any]:
        if detector is None:
            raise HTTPException(status_code=400, detail="No --prelabel-model configured")
        img_p = _safe_img_path(filename)
        frame = cv2.imread(str(img_p))
        if frame is None:
            raise HTTPException(status_code=500, detail="Failed to decode image")
        h, w = frame.shape[:2]
        dets = detector.detect(frame)
        boxes = []
        for d in dets:
            x1, y1, x2, y2 = d.bbox_xyxy
            boxes.append(
                {
                    "cls": 0,
                    "cx": float(0.5 * (x1 + x2) / max(w, 1)),
                    "cy": float(0.5 * (y1 + y2) / max(h, 1)),
                    "w": float((x2 - x1) / max(w, 1)),
                    "h": float((y2 - y1) / max(h, 1)),
                }
            )
        return {"filename": img_p.name, "boxes": boxes}

    @app.post("/api/split")
    def api_split(req: SplitRequest) -> dict[str, Any]:
        try:
            return prepare_yolo_dataset(ds_root, val_ratio=req.val_ratio)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch local Web YOLO Annotator")
    parser.add_argument("--dataset", default="datasets/closed_laptop", help="Dataset root containing images/raw")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--prelabel-model", default=None, help="Optional .onnx or .pt model for semi-auto prelabeling")
    parser.add_argument("--conf", type=float, default=0.25, help="Prelabel confidence threshold")
    args = parser.parse_args()

    app = create_annotator_app(args.dataset, prelabel_model=args.prelabel_model, conf=args.conf)
    print(f"Open Local YOLO Annotator in your browser: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
