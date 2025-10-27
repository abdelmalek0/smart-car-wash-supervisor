
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, BaseLoader, select_autoescape
from pathlib import Path
from typing import List, Dict, Any
import json
import shutil
import uvicorn
import random
import zipfile
import io

app = FastAPI()

BASE = Path(__file__).parent
UPLOADS = BASE / "uploads"
ANN_FILE = BASE / "annotations.json"
LABELS_FILE = BASE / "labels.json"

UPLOADS.mkdir(exist_ok=True, parents=True)

# persistent stores
if ANN_FILE.exists():
    annotations: Dict[str, List[Dict[str, Any]]] = json.loads(ANN_FILE.read_text())
else:
    annotations = {}

if LABELS_FILE.exists():
    labels: Dict[str, str] = json.loads(LABELS_FILE.read_text())
else:
    labels = {}

app.mount("/uploads", StaticFiles(directory=str(UPLOADS)), name="uploads")

env = Environment(loader=BaseLoader(), autoescape=select_autoescape(["html", "xml"]))


def save_state():
    ANN_FILE.write_text(json.dumps(annotations, indent=2))
    LABELS_FILE.write_text(json.dumps(labels, indent=2))


def gen_color() -> str:
    h = random.random()
    s = 0.55 + random.random() * 0.35
    v = 0.7 + random.random() * 0.25
    i = int(h * 6)
    f = h * 6 - i
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)
    i = i % 6
    if i == 0:
        r, g, b = v, t, p
    elif i == 1:
        r, g, b = q, v, p
    elif i == 2:
        r, g, b = p, v, t
    elif i == 3:
        r, g, b = p, q, v
    elif i == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q
    return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))


def parse_yolo_text_for_image(yolo_text: str, image_path: Path) -> List[Dict[str, Any]]:
    try:
        from PIL import Image as PILImage
    except Exception:
        return []
    try:
        img = PILImage.open(image_path)
        W, H = img.size
    except Exception:
        W, H = 0, 0
    boxes: List[Dict[str, Any]] = []
    for line in yolo_text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_i = int(float(parts[0]))
            xc = float(parts[1]); yc = float(parts[2]); bw = float(parts[3]); bh = float(parts[4])
        except Exception:
            continue
        x = int((xc - bw / 2) * W)
        y = int((yc - bh / 2) * H)
        w = max(1, int(bw * W))
        h = max(1, int(bh * H))
        label_name = f"class_{cls_i}"
        if label_name not in labels:
            labels[label_name] = gen_color()
        boxes.append({"x": x, "y": y, "w": w, "h": h, "label": label_name})
    return boxes


PAGE = r"""
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Annotation tool</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  html,body{height:100%;margin:0;font-family:system-ui,Arial,sans-serif}
  .layout{display:grid;grid-template-columns:320px 1fr 300px;height:100vh;gap:10px;padding:12px;box-sizing:border-box}
  .panel{background:#fff;border:1px solid #e6e6e6;border-radius:8px;padding:10px;overflow:auto}
  h3{margin:6px 0 10px 0;font-size:15px}
  .row{display:flex;gap:8px;align-items:center;margin-bottom:8px}
  .col{display:flex;flex-direction:column;gap:8px}
  input[type="file"]{display:block}
  button{padding:8px 10px;border-radius:6px;border:1px solid #cfcfcf;background:#f7f7f7;cursor:pointer}
  button.primary{background:#2563eb;color:#fff;border-color:#2563eb}
  button.small{padding:6px 8px;font-size:13px}
  .hint{font-size:13px;color:#666}
  #thumbs{display:grid;grid-auto-rows:64px;gap:6px}
  .thumb{display:flex;gap:8px;align-items:center;padding:6px;border-radius:6px;cursor:pointer;position:relative}
  .thumb.active{background:#eef6ff}
  .thumb img{max-width:56px;max-height:56px;border-radius:4px;object-fit:cover}
  .thumb .delThumb{position:absolute;right:6px;top:6px;border:0;background:transparent;cursor:pointer;color:#b91c1c}
  #viewer{display:flex;justify-content:center;align-items:center;background:#fafafa;border-radius:6px;min-height:60vh;padding:10px;box-sizing:border-box}
  #imgContainer{position:relative;display:inline-block}
  #img{display:block;max-width:100%;height:auto;user-select:none}
  #canvas{position:absolute;left:0;top:0;pointer-events:auto}
  .label-row{display:flex;align-items:center;gap:8px;padding:6px;border-radius:6px;border:1px solid #f0f0f0;background:#fff}
  .swatch{width:18px;height:18px;border-radius:4px;border:1px solid #999}
  .preview-table{width:100%;border-collapse:collapse}
  .preview-table td,.preview-table th{border:1px solid #eee;padding:6px;font-size:13px}
  .preview-table th{background:#fafafa;text-align:left}
  .notice{padding:8px;border-radius:6px;background:#fffbeb;border:1px solid #fcefc7;color:#7a5c00}
  .progress{height:8px;background:#eee;border-radius:6px;overflow:hidden;margin-top:6px}
  .progress > div{height:100%;background:#2563eb;width:0%}
  .viewer-controls{display:flex;gap:8px;align-items:center;margin-top:8px}
  .viewer-controls button.danger{background:#ef4444;color:#fff;border-color:#ef4444}
</style>
</head>
<body>
<div class="layout">
  <div class="panel">
    <h3>Upload</h3>
    <div class="col">
      <div>
        <div class="hint">Single or multiple images</div>
        <input id="singleFiles" type="file" accept="image/*" multiple>
        <div class="row">
          <button id="singleUploadBtn" class="small">Upload</button>
        </div>
      </div>

      <hr>

      <div>
        <div class="hint">Batch images plus many yolo files</div>
        <input id="batchImages" type="file" accept="image/*" multiple>
        <input id="batchYolos" type="file" accept=".txt" multiple style="margin-top:6px">
        <div class="row">
          <button id="previewPairBtn" class="small">Preview pairs</button>
          <button id="batchUploadBtn" class="primary small">Upload batch</button>
        </div>
        <div id="previewArea"></div>
        <div class="progress" id="batchProgress" style="display:none"><div></div></div>
      </div>

      <hr>

      <div>
        <div class="hint">Upload zip with images and txt</div>
        <input id="zipFile" type="file" accept=".zip">
        <div class="row">
          <button id="zipUploadBtn" class="small">Upload zip</button>
        </div>
      </div>

      <hr>

      <div>
        <div class="hint">Quick actions</div>
        <div class="row">
          <button id="saveBtn" class="primary">Save now</button>
          <button id="exportBtn">Export JSON</button>
          <button id="exportCocoBtn">Export COCO</button>
        </div>
      </div>
    </div>

    <hr>

    <h3>Images</h3>
    <div id="thumbs"></div>
  </div>

  <div class="panel">
    <div id="viewer">
      <div id="imgContainer">
        <img id="img" src="">
        <canvas id="canvas"></canvas>
      </div>
    </div>

    <div class="viewer-controls">
      <div style="flex:1">
        <div style="display:flex;gap:8px;align-items:center">
          <select id="labelSelect"></select>
          <input id="labelInput" placeholder="or type new label">
          <input id="labelColor" type="color" value="#ff0000">
          <button id="addLabelBtn" class="small">Add label</button>
          <button id="assignLabelBtn" class="small">Assign to selected</button>
        </div>
      </div>

      <div>
        <div style="display:flex;gap:8px">
          <button id="toolDrawBtn" class="small">Draw</button>
          <button id="toolMoveBtn" class="small">Move</button>
          <button id="toolNoneBtn" class="small">None</button>
          <button id="deleteCurrentBtn" class="small danger">Delete image</button>
        </div>
      </div>
    </div>

    <div id="bottomNotice" style="margin-top:8px"></div>
  </div>

  <div class="panel">
    <h3>Labels</h3>
    <div id="labelsList"></div>

    <hr>

    <h3>Pair preview</h3>
    <div id="pairPreview"></div>

    <hr>

    <h3>Keyboard</h3>
    <div class="hint">
      click box to select<br>
      drag to draw<br>
      backspace to delete selected box<br>
      esc to cancel current action
    </div>
  </div>
</div>

<script>
const API = "";
const singleFiles = document.getElementById("singleFiles");
const singleUploadBtn = document.getElementById("singleUploadBtn");
const batchImages = document.getElementById("batchImages");
const batchYolos = document.getElementById("batchYolos");
const previewPairBtn = document.getElementById("previewPairBtn");
const batchUploadBtn = document.getElementById("batchUploadBtn");
const previewArea = document.getElementById("previewArea");
const zipFile = document.getElementById("zipFile");
const zipUploadBtn = document.getElementById("zipUploadBtn");
const thumbs = document.getElementById("thumbs");
const imgEl = document.getElementById("img");
const canvas = document.getElementById("canvas");
const imgContainer = document.getElementById("imgContainer");
const labelSelect = document.getElementById("labelSelect");
const labelInput = document.getElementById("labelInput");
const labelColor = document.getElementById("labelColor");
const addLabelBtn = document.getElementById("addLabelBtn");
const labelsList = document.getElementById("labelsList");
const assignLabelBtn = document.getElementById("assignLabelBtn");
const saveBtn = document.getElementById("saveBtn");
const exportBtn = document.getElementById("exportBtn");
const exportCocoBtn = document.getElementById("exportCocoBtn");
const previewPanel = document.getElementById("pairPreview");
const bottomNotice = document.getElementById("bottomNotice");
const toolDrawBtn = document.getElementById("toolDrawBtn");
const toolMoveBtn = document.getElementById("toolMoveBtn");
const toolNoneBtn = document.getElementById("toolNoneBtn");
const batchProgress = document.getElementById("batchProgress");
const batchProgressBar = batchProgress.querySelector("div");
const deleteCurrentBtn = document.getElementById("deleteCurrentBtn");

let files = [];
let current = null;
let boxes = [];
let selectedIndex = -1;
let labelMap = {};
let tool = "draw";

function setNotice(t){ bottomNotice.textContent = t; }

function apiFetch(path, opts){
  return fetch(API + path, opts).then(async res=>{
    if (!res.ok){
      const txt = await res.text();
      throw new Error(txt || "server error");
    }
    return res;
  });
}

async function loadList(){
  const res = await apiFetch("/list", {});
  const data = await res.json();
  files = data.files;
  renderThumbs();
}

function renderThumbs(){
  thumbs.innerHTML = "";
  files.forEach(name=>{
    const div = document.createElement("div");
    div.className = "thumb";
    const img = document.createElement("img");
    img.src = "/uploads/" + encodeURIComponent(name) + "?t=" + Date.now();
    const span = document.createElement("div");
    span.textContent = name;
    const delBtn = document.createElement("button");
    delBtn.className = "delThumb";
    delBtn.innerText = "🗑";
    delBtn.title = "Delete image";
    delBtn.onclick = async (ev)=>{
      ev.stopPropagation();
      await deleteImageByName(name);
    };
    div.onclick = ()=>loadImage(name);
    div.appendChild(img);
    div.appendChild(span);
    div.appendChild(delBtn);
    if (name === current) div.classList.add("active");
    thumbs.appendChild(div);
  });
}

async function loadLabels(){
  const res = await apiFetch("/labels", {});
  const l = await res.json();
  labelMap = l || {};
  populateLabelUI();
}

function populateLabelUI(){
  labelSelect.innerHTML = "";
  const empty = document.createElement("option");
  empty.value = "";
  empty.textContent = "pick label";
  labelSelect.appendChild(empty);
  Object.keys(labelMap).forEach(name=>{
    const o = document.createElement("option");
    o.value = name; o.textContent = name;
    labelSelect.appendChild(o);
  });
  labelsList.innerHTML = "";
  Object.entries(labelMap).forEach(([name,color])=>{
    const row = document.createElement("div");
    row.className = "label-row";
    const sw = document.createElement("div");
    sw.className = "swatch";
    sw.style.background = color;
    sw.onclick = ()=>{ labelSelect.value = name; labelInput.value = ""; };
    const nm = document.createElement("div");
    nm.textContent = name;
    nm.style.flex = "1";
    const edit = document.createElement("button");
    edit.textContent = "edit";
    edit.className = "small";
    edit.onclick = ()=>editLabel(name);
    const del = document.createElement("button");
    del.textContent = "delete";
    del.className = "small";
    del.onclick = ()=>deleteLabel(name);
    row.appendChild(sw); row.appendChild(nm); row.appendChild(edit); row.appendChild(del);
    labelsList.appendChild(row);
  });
}

async function editLabel(oldName){
  const newName = prompt("label name", oldName);
  if (newName === null) return;
  const color = prompt("hex color", labelMap[oldName] || "#ff0000");
  if (color === null) return;
  await apiFetch("/labels", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({name: newName, color: color, old: oldName})
  });
  await loadLabels();
  drawAll();
}

async function deleteLabel(name){
  if (!confirm("delete label " + name + " ? boxes with this label will be cleared")) return;
  await apiFetch("/labels/" + encodeURIComponent(name), {method: "DELETE"});
  await loadLabels();
  drawAll();
}

addLabelBtn.onclick = async ()=>{
  const name = labelInput.value.trim();
  if (!name) return alert("enter a label");
  const color = labelColor.value;
  await apiFetch("/labels", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({name, color})
  });
  labelInput.value = "";
  await loadLabels();
  setNotice("label added");
};

async function loadImage(name){
  current = name;
  imgEl.src = "/uploads/" + encodeURIComponent(name) + "?t=" + Date.now();
  await new Promise(res => imgEl.onload = res);
  adjustCanvasToImage();
  const res = await apiFetch("/annotations/" + encodeURIComponent(name), {});
  const data = await res.json();
  boxes = data.boxes || [];
  selectedIndex = -1;
  drawAll();
  Array.from(thumbs.children).forEach(d => d.classList.toggle("active", d.textContent.trim() === name));
  setNotice("Loaded " + name);
}

function adjustCanvasToImage(){
  if (!imgEl.src || imgEl.naturalWidth === 0) return;
  const dispW = imgEl.clientWidth;
  const dispH = imgEl.clientHeight;
  imgContainer.style.width = dispW + "px";
  imgContainer.style.height = dispH + "px";
  const dpr = window.devicePixelRatio || 1;
  canvas.style.width = dispW + "px";
  canvas.style.height = dispH + "px";
  canvas.width = Math.round(dispW * dpr);
  canvas.height = Math.round(dispH * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawAll();
}

function drawAll(){
  if (!imgEl.src) return;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0,0,canvas.width,canvas.height);
  const natW = imgEl.naturalWidth || 1;
  const natH = imgEl.naturalHeight || 1;
  const dispW = parseFloat(getComputedStyle(canvas).width) || 1;
  const dispH = parseFloat(getComputedStyle(canvas).height) || 1;
  const rx = dispW / natW;
  const ry = dispH / natH;
  boxes.forEach((b, idx)=>{
    const x = b.x * rx;
    const y = b.y * ry;
    const w = b.w * rx;
    const h = b.h * ry;
    const color = labelMap[b.label] || "#ef4444";
    ctx.lineWidth = 2;
    ctx.strokeStyle = idx === selectedIndex ? "#10b981" : color;
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = rgbaFromHex(color, 0.12);
    if (idx === selectedIndex) ctx.fillStyle = rgbaFromHex("#10b981", 0.12);
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#000";
    ctx.font = "12px sans-serif";
    const label = b.label || ("box " + (idx + 1));
    ctx.fillText(label, x + 6, y + 14);
    if (idx === selectedIndex) drawHandles(x, y, w, h, ctx);
  });
}

function rgbaFromHex(hex, alpha){
  if (!hex) hex = "#ef4444";
  const h = hex.replace("#","");
  const r = parseInt(h.substring(0,2),16);
  const g = parseInt(h.substring(2,4),16);
  const b = parseInt(h.substring(4,6),16);
  return `rgba(${r},${g},${b},${alpha})`;
}

function drawHandles(x,y,w,h, ctx){
  const r = 6;
  const pts = [
    [x,y,"tl"], [x + w/2, y, "t"], [x + w, y, "tr"],
    [x, y + h/2, "l"], [x + w, y + h/2, "r"],
    [x, y + h, "bl"], [x + w/2, y + h, "b"], [x + w, y + h, "br"]
  ];
  ctx.fillStyle = "#fff";
  ctx.strokeStyle = "#111";
  pts.forEach(p=>{
    ctx.beginPath();
    ctx.rect(p[0]-r, p[1]-r, r*2, r*2);
    ctx.fill();
    ctx.stroke();
  });
}

function pointerToNatural(e){
  const rect = canvas.getBoundingClientRect();
  const px = e.clientX - rect.left;
  const py = e.clientY - rect.top;
  const natW = imgEl.naturalWidth || 1;
  const natH = imgEl.naturalHeight || 1;
  const dispW = parseFloat(getComputedStyle(canvas).width) || 1;
  const dispH = parseFloat(getComputedStyle(canvas).height) || 1;
  const sx = natW / dispW;
  const sy = natH / dispH;
  return {px_css: px, py_css: py, sx, sy};
}

function pickBoxAt(px_css, py_css){
  const natW = imgEl.naturalWidth || 1;
  const dispW = parseFloat(getComputedStyle(canvas).width) || 1;
  const rx = dispW / natW;
  const dispH = parseFloat(getComputedStyle(canvas).height) || 1;
  const natH = imgEl.naturalHeight || 1;
  const ry = dispH / natH;
  for (let i = boxes.length - 1; i >= 0; i--){
    const b = boxes[i];
    const x = b.x * rx, y = b.y * ry, w = b.w * rx, h = b.h * ry;
    if (px_css >= x && px_css <= x + w && py_css >= y && py_css <= y + h) return i;
  }
  return -1;
}

function hitHandleAt(px_css, py_css, b){
  const natW = imgEl.naturalWidth || 1;
  const dispW = parseFloat(getComputedStyle(canvas).width) || 1;
  const rx = dispW / natW;
  const dispH = parseFloat(getComputedStyle(canvas).height) || 1;
  const ry = dispH / (imgEl.naturalHeight || 1);
  const x = b.x * rx, y = b.y * ry, w = b.w * rx, h = b.h * ry;
  const r = 8;
  const handles = {
    tl: [x,y], t: [x + w/2, y], tr: [x + w, y],
    l: [x, y + h/2], r: [x + w, y + h/2],
    bl: [x, y + h], b: [x + w/2, y + h], br: [x + w, y + h]
  };
  for (const k in handles){
    const [hx, hy] = handles[k];
    if (Math.abs(px_css - hx) <= r && Math.abs(py_css - hy) <= r) return k;
  }
  return null;
}

let isDrawing = false;
let isMoving = false;
let isResizing = false;
let startState = null;
let resizeMode = null;
let startBox = null;

canvas.addEventListener("mousedown", (e)=>{
  if (!current) return;
  const p = pointerToNatural(e);
  const i = pickBoxAt(p.px_css, p.py_css);
  if (i >= 0){
    selectedIndex = i;
    const h = hitHandleAt(p.px_css, p.py_css, boxes[i]);
    if (h){
      isResizing = true;
      resizeMode = h;
      startState = {px_css: p.px_css, py_css: p.py_css};
      startBox = {...boxes[i]};
    } else {
      isMoving = true;
      startState = {px_css: p.px_css, py_css: p.py_css};
      startBox = {...boxes[i]};
    }
    drawAll();
    return;
  }
  isDrawing = true;
  startState = {px_css: p.px_css, py_css: p.py_css, sx: p.sx, sy: p.sy};
  boxes.push({x: Math.round(p.px_css * p.sx), y: Math.round(p.py_css * p.sy), w: 0, h: 0, label: labelSelect.value || labelInput.value.trim() || ""});
  selectedIndex = boxes.length - 1;
});

canvas.addEventListener("mousemove", (e)=>{
  if (!current) return;
  const p = pointerToNatural(e);
  const px_css = p.px_css, py_css = p.py_css;
  const sx = p.sx, sy = p.sy;
  if (isDrawing){
    const b = boxes[selectedIndex];
    b.w = Math.round((px_css - startState.px_css) * sx);
    b.h = Math.round((py_css - startState.py_css) * sy);
    if (b.w < 0){ b.x = Math.round(px_css * sx); b.w = Math.abs(b.w); }
    if (b.h < 0){ b.y = Math.round(py_css * sy); b.h = Math.abs(b.h); }
    drawAll();
    return;
  }
  if (isMoving && selectedIndex >= 0){
    const b0 = startBox;
    boxes[selectedIndex].x = Math.round(b0.x + (px_css - startState.px_css) * sx);
    boxes[selectedIndex].y = Math.round(b0.y + (py_css - startState.py_css) * sy);
    drawAll();
    return;
  }
  if (isResizing && selectedIndex >= 0){
    const b0 = startBox;
    let x = b0.x, y = b0.y, w = b0.w, h = b0.h;
    const dx = Math.round((px_css - startState.px_css) * sx);
    const dy = Math.round((py_css - startState.py_css) * sy);
    if (resizeMode.includes("l")){ x = b0.x + dx; w = b0.w - dx; }
    if (resizeMode.includes("r")){ w = b0.w + dx; }
    if (resizeMode.includes("t")){ y = b0.y + dy; h = b0.h - dy; }
    if (resizeMode.includes("b")){ h = b0.h + dy; }
    w = Math.max(1, w); h = Math.max(1, h);
    boxes[selectedIndex].x = x; boxes[selectedIndex].y = y; boxes[selectedIndex].w = w; boxes[selectedIndex].h = h;
    drawAll();
    return;
  }
});

window.addEventListener("mouseup", async ()=>{
  const needSave = isDrawing || isMoving || isResizing;
  isDrawing = false; isMoving = false; isResizing = false; startState = null; startBox = null; resizeMode = null;
  if (needSave) await saveNow();
});

window.addEventListener("keydown", (e)=>{
  if (e.key === "Escape"){ isDrawing = false; isMoving = false; isResizing = false; selectedIndex = -1; drawAll(); }
  if (e.key === "Backspace" || e.key === "Delete"){
    if (selectedIndex >= 0){ boxes.splice(selectedIndex, 1); selectedIndex = -1; drawAll(); saveNow(); e.preventDefault(); }
  }
});

assignLabelBtn.onclick = async ()=>{
  if (selectedIndex < 0) return alert("select a box first");
  const label = labelSelect.value || labelInput.value.trim();
  if (!label) return alert("pick or type a label");
  try {
    await apiFetch("/labels", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({name: label, color: labelColor.value})
    });
    await loadLabels();
  } catch (err){
    console.warn("label create failed", err);
  }
  boxes[selectedIndex].label = label;
  drawAll();
  await saveNow();
};

async function saveNow(){
  if (!current) return;
  // ensure labels exist
  const used = new Set();
  boxes.forEach(b => { if (b.label) used.add(b.label); });
  const missing = Array.from(used).filter(l => !(l in labelMap));
  if (missing.length){
    for (const lab of missing){
      try {
        await apiFetch("/labels", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({name: lab, color: labelColor.value})
        });
      } catch (err){
        console.warn("label save error", err);
      }
    }
    await loadLabels();
  }
  try {
    await apiFetch("/annotations/" + encodeURIComponent(current), {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({boxes})
    });
    setNotice("Saved " + current);
    await loadList();
  } catch (err){
    setNotice("Save failed: " + (err.message || err));
  }
}

saveBtn.onclick = async ()=>{ await saveNow(); };

singleUploadBtn.onclick = async ()=>{
  const fl = singleFiles.files;
  if (!fl || fl.length === 0) return alert("select files");
  const fd = new FormData();
  for (let i=0;i<fl.length;i++) fd.append("files", fl[i]);
  singleUploadBtn.disabled = true;
  try {
    await apiFetch("/upload", {method: "POST", body: fd});
    await loadList();
    singleFiles.value = "";
    setNotice("uploaded");
  } catch (err){
    alert("upload failed " + err.message);
  } finally { singleUploadBtn.disabled = false; }
};

previewPairBtn.onclick = ()=>{
  const imgs = Array.from(batchImages.files || []);
  const yolos = Array.from(batchYolos.files || []);
  if (imgs.length === 0) return alert("select images");
  const ymap = {};
  yolos.forEach(f => { ymap[f.name.replace(/\.[^.]+$/, "")] = f.name; });
  let html = "<table class='preview-table'><tr><th>image</th><th>matched yolo</th></tr>";
  imgs.forEach(f=>{
    const stem = f.name.replace(/\.[^.]+$/, "");
    html += `<tr><td>${f.name}</td><td>${ymap[stem] || ""}</td></tr>`;
  });
  html += "</table>";
  previewArea.innerHTML = html;
};

batchUploadBtn.onclick = async ()=>{
  const imgs = Array.from(batchImages.files || []);
  if (!imgs || imgs.length === 0) return alert("select images");
  const yolos = Array.from(batchYolos.files || []);
  const ymap = {};
  yolos.forEach(f => { ymap[f.name.replace(/\.[^.]+$/, "")] = f; });

  const MAX_TOTAL = 2000;
  const CHUNK_SIZE = 500;
  if (imgs.length > MAX_TOTAL){
    if (!confirm(`You selected ${imgs.length} images. Continue?`)) return;
  }
  batchProgress.style.display = "block";
  let uploaded = 0;
  const chunks = [];
  for (let i=0;i<imgs.length;i+=CHUNK_SIZE) chunks.push(imgs.slice(i, i+CHUNK_SIZE));
  for (let ci=0; ci<chunks.length; ci++){
    const chunk = chunks[ci];
    const fd = new FormData();
    chunk.forEach(f => fd.append("images", f));
    chunk.forEach(f => {
      const stem = f.name.replace(/\.[^.]+$/, "");
      if (ymap[stem]) fd.append("yolo_files", ymap[stem]);
    });
    try {
      const res = await apiFetch("/upload_batch", {method: "POST", body: fd});
      const data = await res.json();
      uploaded += data.saved.length || chunk.length;
      const pct = Math.round((ci + 1) / chunks.length * 100);
      batchProgressBar.style.width = pct + "%";
      setNotice(`Uploaded chunk ${ci+1} of ${chunks.length}. total ${uploaded}`);
    } catch (err){
      alert("batch upload failed at chunk " + (ci+1) + " : " + err.message);
      break;
    }
  }
  batchProgress.style.display = "none";
  batchProgressBar.style.width = "0%";
  await loadList();
  await loadLabels();
  batchImages.value = ""; batchYolos.value = ""; previewArea.innerHTML = "";
  setNotice("Batch upload complete");
};

zipUploadBtn.onclick = async ()=>{
  const f = zipFile.files[0];
  if (!f) return alert("select a zip file");
  const fd = new FormData();
  fd.append("zipfile", f);
  zipUploadBtn.disabled = true;
  try {
    const res = await apiFetch("/upload_zip", {method: "POST", body: fd});
    const data = await res.json();
    setNotice(`zip uploaded ${data.saved.length} images, matched ${data.yolo_matched}`);
    await loadList();
    await loadLabels();
    zipFile.value = "";
  } catch (err){
    alert("zip upload failed " + err.message);
  } finally { zipUploadBtn.disabled = false; }
};

exportBtn.onclick = ()=>{ window.location = "/export"; };
exportCocoBtn.onclick = ()=>{ window.location = "/export_coco"; };

toolDrawBtn.onclick = ()=>{ tool = "draw"; canvas.style.cursor = "crosshair"; };
toolMoveBtn.onclick = ()=>{ tool = "move"; canvas.style.cursor = "default"; };
toolNoneBtn.onclick = ()=>{ tool = "none"; canvas.style.cursor = "default"; };

// delete logic
async function deleteImageByName(name){
  if (!name) return;
  if (!confirm("Delete image " + name + " from collection? This will remove the file and its annotations")) return;
  try {
    await apiFetch("/delete/" + encodeURIComponent(name), { method: "DELETE" });
  } catch (err){
    // some servers accept POST for delete endpoint. try fallback.
    try {
      await apiFetch("/delete/" + encodeURIComponent(name), { method: "POST" });
    } catch (err2){
      alert("Delete failed: " + (err.message || err2.message));
      return;
    }
  }
  // update local state and UI
  await loadList();
  await loadLabels();
  // if the deleted image was current, pick next one if any
  if (current === name){
    if (files.length){
      // try to load image at same index or first
      const idx = files.indexOf(name);
      const pick = files[Math.max(0, Math.min(idx, files.length - 1))] || files[0];
      await loadImage(pick);
    } else {
      // no images left
      current = null;
      imgEl.src = "";
      boxes = [];
      selectedIndex = -1;
      drawAll();
      setNotice("Collection is empty");
    }
  } else {
    drawAll();
  }
  setNotice("Deleted " + name);
}

deleteCurrentBtn.onclick = async ()=>{
  if (!current) return alert("No image selected");
  await deleteImageByName(current);
};

// init
(async ()=>{
  await loadList();
  await loadLabels();
  if (files && files.length) await loadImage(files[0]);
})();

window.addEventListener("resize", () => {
  if (imgEl.complete && imgEl.naturalWidth) adjustCanvasToImage();
});
imgEl.addEventListener("load", () => { adjustCanvasToImage(); });

</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(env.from_string(PAGE).render())


# ---------------- server endpoints ----------------

@app.post("/upload")
async def upload(files: List[UploadFile] = File(...)):
    saved = []
    for f in files:
        name = Path(f.filename).name
        dest = UPLOADS / name
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        annotations.setdefault(name, annotations.get(name, []))
        saved.append(name)
    save_state()
    return {"saved": saved}


@app.post("/upload_with_yolo")
async def upload_with_yolo(image: UploadFile = File(...), yolo: UploadFile = File(None)):
    name = Path(image.filename).name
    dest = UPLOADS / name
    with dest.open("wb") as out:
        shutil.copyfileobj(image.file, out)
    anns: List[Dict[str, Any]] = []
    if yolo is not None:
        txt = (await yolo.read()).decode(errors="ignore")
        anns = parse_yolo_text_for_image(txt, dest)
    annotations[name] = anns
    save_state()
    return {"saved": name, "boxes": anns}


@app.post("/upload_batch")
async def upload_batch(request: Request):
    form = await request.form()
    image_keys = ["images", "files", "batch_images", "image_files"]
    yolo_keys = ["yolo_files", "yolos", "yolo_files[]", "yolo"]
    images_upload: List[UploadFile] = []
    yolo_uploads: List[UploadFile] = []
    for k in image_keys:
        try:
            vals = form.getlist(k)
        except Exception:
            vals = []
        for v in vals:
            if hasattr(v, "filename"):
                images_upload.append(v)
    if not images_upload:
        for k, v in form.items():
            if hasattr(v, "filename"):
                images_upload.append(v)
    for k in yolo_keys:
        try:
            vals = form.getlist(k)
        except Exception:
            vals = []
        for v in vals:
            if hasattr(v, "filename"):
                yolo_uploads.append(v)
    if not yolo_uploads:
        for k, v in form.items():
            if hasattr(v, "filename") and str(v.filename).lower().endswith(".txt"):
                yolo_uploads.append(v)
    if not images_upload:
        return JSONResponse({"error": "no images found in upload"}, status_code=400)
    ymap: Dict[str, str] = {}
    for y in yolo_uploads:
        try:
            text = (await y.read()).decode(errors="ignore")
        except Exception:
            text = ""
        key = Path(y.filename).stem
        ymap[key] = text
    saved = []
    matched = 0
    for im in images_upload:
        name = Path(im.filename).name
        dest = UPLOADS / name
        with dest.open("wb") as out:
            shutil.copyfileobj(im.file, out)
        stem = Path(name).stem
        if stem in ymap:
            anns = parse_yolo_text_for_image(ymap[stem], dest)
            annotations[name] = anns
            matched += 1
        else:
            annotations.setdefault(name, annotations.get(name, []))
        saved.append(name)
    save_state()
    return {"saved": saved, "yolo_matched": matched}


@app.post("/upload_zip")
async def upload_zip(zipfile_u: UploadFile = File(...)):
    try:
        content = await zipfile_u.read()
        z = zipfile.ZipFile(io.BytesIO(content))
    except Exception:
        return JSONResponse({"error": "invalid zip"}, status_code=400)
    ymap: Dict[str, str] = {}
    saved_images: List[str] = []
    for member in z.namelist():
        if member.endswith("/"):
            continue
        safe_name = Path(member).name
        if not safe_name:
            continue
        ext = Path(safe_name).suffix.lower()
        try:
            data = z.read(member)
        except Exception:
            continue
        if ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            dest = UPLOADS / safe_name
            with dest.open("wb") as f:
                f.write(data)
            saved_images.append(safe_name)
        elif ext == ".txt":
            try:
                txt = data.decode(errors="ignore")
            except Exception:
                txt = ""
            ymap[Path(safe_name).stem] = txt
    matched = 0
    for name in saved_images:
        path = UPLOADS / name
        stem = Path(name).stem
        if stem in ymap:
            anns = parse_yolo_text_for_image(ymap[stem], path)
            annotations[name] = anns
            matched += 1
        else:
            annotations.setdefault(name, annotations.get(name, []))
    save_state()
    return {"saved": saved_images, "yolo_matched": matched}


@app.post("/import_yolo_for_current")
async def import_yolo_for_current(image_name: str = Form(...), yolo: UploadFile = File(...)):
    name = Path(image_name).name
    img_path = UPLOADS / name
    if not img_path.exists():
        return JSONResponse({"error": "image not found"}, status_code=404)
    txt = (await yolo.read()).decode(errors="ignore")
    anns = parse_yolo_text_for_image(txt, img_path)
    existing = annotations.get(name, []).copy()
    existing.extend(anns)
    annotations[name] = existing
    save_state()
    return {"ok": True, "count": len(annotations[name])}


@app.get("/list")
def list_images():
    files = sorted(p.name for p in UPLOADS.iterdir() if p.is_file())
    return {"files": files}


@app.get("/labels")
def get_labels():
    return labels


@app.post("/labels")
async def add_or_update_label(request: Request):
    data = await request.json()
    name = data.get("name")
    color = data.get("color")
    old = data.get("old")
    if not name:
        return JSONResponse({"error": "name required"}, status_code=400)
    if color:
        color = str(color).strip()
        if not color.startswith("#"):
            color = "#" + color
    if old and old in labels:
        labels[name] = color or labels.get(old, gen_color())
        if old != name:
            # rename in annotations
            for fname, boxes in annotations.items():
                for b in boxes:
                    if b.get("label") == old:
                        b["label"] = name
            labels.pop(old, None)
    else:
        labels[name] = color or labels.get(name) or gen_color()
    save_state()
    return {"ok": True, "labels": labels}


@app.delete("/delete/{name}")
@app.post("/delete/{name}")
def delete_image(name: str):
    # remove physical file and its annotation entry
    path = UPLOADS / name
    if path.exists():
        try:
            path.unlink()
        except Exception:
            pass
    # remove annotation record
    annotations.pop(name, None)
    save_state()
    return {"ok": True}


@app.delete("/labels/{name}")
def delete_label(name: str):
    if name in labels:
        labels.pop(name, None)
        for fname, boxes in annotations.items():
            for b in boxes:
                if b.get("label") == name:
                    b["label"] = ""
        save_state()
        return {"ok": True}
    return {"ok": False, "msg": "label not found"}


@app.get("/annotations/{name}")
def get_annotations(name: str):
    return {"boxes": annotations.get(name, [])}


@app.post("/annotations/{name}")
async def save_annotations(name: str, request: Request):
    data = await request.json()
    boxes_in = data.get("boxes", [])
    clean: List[Dict[str, Any]] = []
    for b in boxes_in:
        try:
            x = int(b.get("x", 0)); y = int(b.get("y", 0))
            w = int(b.get("w", 0)); h = int(b.get("h", 0))
            label = str(b.get("label", "")).strip()
            if w <= 0 or h <= 0:
                continue
            clean.append({"x": x, "y": y, "w": w, "h": h, "label": label})
            if label and label not in labels:
                labels[label] = gen_color()
        except Exception:
            continue
    annotations[name] = clean
    save_state()
    return {"ok": True, "count": len(clean)}


@app.get("/export")
def export_all():
    payload = {"images": sorted(list(annotations.keys())), "annotations": annotations}
    data = json.dumps(payload, indent=2).encode("utf-8")
    return Response(
        content=data,
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=annotations.json"}
    )


@app.get("/export_coco")
def export_coco():
    try:
        from PIL import Image as PILImage
    except Exception:
        PILImage = None
    cat_map: Dict[str, int] = {}
    coco = {"images": [], "annotations": [], "categories": []}
    ann_id = 1
    img_id = 1
    # ensure labels cover used labels
    for fname, boxes in annotations.items():
        for b in boxes:
            lab = b.get("label", "")
            if lab and lab not in labels:
                labels[lab] = gen_color()
    sorted_labels = list(labels.keys())
    for idx, name in enumerate(sorted_labels, start=1):
        cat_map[name] = idx
        coco["categories"].append({"id": idx, "name": name})
    for fname in sorted(annotations.keys()):
        path = UPLOADS / fname
        try:
            if PILImage:
                im = PILImage.open(path)
                width, height = im.size
            else:
                width, height = 0, 0
        except Exception:
            width, height = 0, 0
        coco["images"].append({"id": img_id, "file_name": fname, "width": width, "height": height})
        for b in annotations[fname]:
            label = b.get("label", "")
            cat_id = cat_map.get(label, 0)
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": [int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"])],
                "area": int(b["w"]) * int(b["h"]),
                "iscrowd": 0
            })
            ann_id += 1
        img_id += 1
    save_state()
    data = json.dumps(coco, indent=2).encode("utf-8")
    return Response(
        content=data,
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=coco.json"}
    )


# if __name__ == "__main__":
#     uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
