// QuantumVision ComfyStudio — Interactive Node Graph Frontend

const SOCKET_COLORS = {
  DATASET: "#3b82f6",
  IMAGE: "#ec4899",
  QUANTUM_CONFIG: "#8b5cf6",
  MODEL: "#14b8a6",
  METRICS: "#f59e0b",
  CHECKPOINT: "#10b981",
};

let NODE_DEFS = {};
let TEMPLATES = {};
let UPLOADS = [];
let CHECKPOINTS = [];
let graph = { nodes: [], edges: [] };
let ws = null;
let remoteBaseUrl = ""; // "" means same-origin local server
let pan = { x: 0, y: 0, scale: 1 };
let draggingNode = null;
let draggingPan = null;
let linkingFrom = null; // { nodeId, outputName, x, y }
let lossHistory = [];

const canvasContainer = document.getElementById("canvas-container");
const canvasWorld = document.getElementById("canvas-world");
const nodesLayer = document.getElementById("nodes-layer");
const edgesSvg = document.getElementById("edges-svg");
const templateSelect = document.getElementById("template-select");
const statusToast = document.getElementById("status-toast");
const btnQueue = document.getElementById("btn-queue");
const btnStop = document.getElementById("btn-stop");
const computeModeSelect = document.getElementById("compute-mode");
const colabUrlWrap = document.getElementById("colab-url-wrap");
const colabUrlInput = document.getElementById("colab-url-input");
const btnConnectColab = document.getElementById("btn-connect-colab");

function apiUrl(path) {
  return remoteBaseUrl ? `${remoteBaseUrl.replace(/\/+$/, "")}${path}` : path;
}

async function init() {
  bindComputeControls();
  await fetchBackendInfo();
  buildPalette();
  populateTemplates();
  loadTemplate("seg_train");
  connectWebSocket();
  bindCanvasEvents();
}

function bindComputeControls() {
  // Restore saved remote server URL if user previously connected to an always-on GPU PC
  const savedMode = localStorage.getItem("qv_compute_mode") || "local";
  const savedUrl = localStorage.getItem("qv_remote_url") || "";
  if (savedMode === "colab" && savedUrl) {
    computeModeSelect.value = "colab";
    colabUrlWrap.style.display = "flex";
    colabUrlInput.value = savedUrl;
    remoteBaseUrl = savedUrl;
  }

  computeModeSelect.onchange = async () => {
    localStorage.setItem("qv_compute_mode", computeModeSelect.value);
    if (computeModeSelect.value === "colab") {
      colabUrlWrap.style.display = "flex";
      setToast("Paste your Remote GPU PC / Colab URL and click Connect.");
    } else {
      colabUrlWrap.style.display = "none";
      remoteBaseUrl = "";
      localStorage.removeItem("qv_remote_url");
      await fetchBackendInfo();
      connectWebSocket();
    }
  };

  btnConnectColab.onclick = async () => {
    const raw = colabUrlInput.value.trim().replace(/\/+$/, "");
    if (!raw || (!raw.startsWith("http://") && !raw.startsWith("https://"))) {
      setToast("Enter a valid URL starting with http:// or https://");
      return;
    }
    remoteBaseUrl = raw;
    localStorage.setItem("qv_compute_mode", "colab");
    localStorage.setItem("qv_remote_url", remoteBaseUrl);
    setToast(`Connecting to Remote GPU: ${remoteBaseUrl}...`);
    const ok = await fetchBackendInfo();
    if (ok) {
      connectWebSocket();
      setToast(`Connected to Remote GPU Server!`);
    }
  };
}

async function fetchBackendInfo() {
  const badge = document.getElementById("backend-badge");
  const devBadge = document.getElementById("device-badge");
  try {
    const res = await fetch(apiUrl("/api/info"));
    const data = await res.json();
    NODE_DEFS = data.nodes;
    TEMPLATES = data.templates;
    UPLOADS = data.uploads || [];
    CHECKPOINTS = data.checkpoints || [];

    badge.textContent = data.pennylane_available ? "PennyLane + PyTorch" : "Torch Statevector Sim";
    devBadge.textContent = data.device === "cuda" ? `GPU: ${data.gpu_name || "CUDA"}` : "CPU";
    return true;
  } catch (err) {
    badge.textContent = "Offline";
    devBadge.textContent = "No Backend";
    setToast(`Failed to reach backend: ${err.message}`);
    return false;
  }
}

function buildPalette() {
  const palette = document.getElementById("node-palette");
  palette.innerHTML = "";
  const categories = {};
  for (const def of Object.values(NODE_DEFS)) {
    if (!categories[def.category]) categories[def.category] = [];
    categories[def.category].push(def);
  }
  for (const [cat, defs] of Object.entries(categories)) {
    const catEl = document.createElement("div");
    catEl.className = "palette-cat";
    catEl.textContent = cat;
    palette.appendChild(catEl);

    for (const def of defs) {
      const item = document.createElement("div");
      item.className = "palette-item";
      item.style.borderLeftColor = def.color;
      item.textContent = def.title;
      item.onclick = () => addNode(def.type, 160 + Math.random() * 120, 120 + Math.random() * 120);
      palette.appendChild(item);
    }
  }
}

function populateTemplates() {
  templateSelect.innerHTML = "";
  for (const [key, tpl] of Object.entries(TEMPLATES)) {
    const opt = document.createElement("option");
    opt.value = key;
    opt.textContent = tpl.name;
    templateSelect.appendChild(opt);
  }
  templateSelect.onchange = () => loadTemplate(templateSelect.value);
}

function loadTemplate(key) {
  const tpl = TEMPLATES[key];
  if (!tpl) return;
  graph = JSON.parse(JSON.stringify({ nodes: tpl.nodes, edges: tpl.edges }));
  renderAll();
  setToast(`Loaded template: ${tpl.name}`);
}

function addNode(type, x, y) {
  const def = NODE_DEFS[type];
  if (!def) return;
  const id = "n" + Date.now().toString(36).slice(-4) + Math.floor(Math.random() * 90 + 10);
  const params = {};
  for (const [k, p] of Object.entries(def.params || {})) {
    params[k] = p.default;
  }
  graph.nodes.push({ id, type, x, y, params });
  renderAll();
}

function renderAll() {
  renderNodes();
  renderEdges();
}

function renderNodes() {
  nodesLayer.innerHTML = "";
  for (const node of graph.nodes) {
    const def = NODE_DEFS[node.type];
    if (!def) continue;

    const card = document.createElement("div");
    card.className = "node-card";
    card.id = `node-${node.id}`;
    card.style.left = `${node.x}px`;
    card.style.top = `${node.y}px`;

    // Header
    const header = document.createElement("div");
    header.className = "node-header";
    header.style.background = def.color;
    header.innerHTML = `<span>${def.title}</span>`;
    const closeBtn = document.createElement("button");
    closeBtn.className = "node-close";
    closeBtn.textContent = "×";
    closeBtn.onclick = (e) => {
      e.stopPropagation();
      graph.nodes = graph.nodes.filter((n) => n.id !== node.id);
      graph.edges = graph.edges.filter((ed) => ed.from_node !== node.id && ed.to_node !== node.id);
      renderAll();
    };
    header.appendChild(closeBtn);
    header.onmousedown = (e) => {
      if (e.target === closeBtn) return;
      e.stopPropagation();
      draggingNode = {
        node,
        startX: e.clientX,
        startY: e.clientY,
        origX: node.x,
        origY: node.y,
      };
    };
    card.appendChild(header);

    // Body
    const body = document.createElement("div");
    body.className = "node-body";

    // Sockets row
    const socketsRow = document.createElement("div");
    socketsRow.className = "sockets-row";

    const inCol = document.createElement("div");
    inCol.className = "sockets-col";
    for (const inp of def.inputs || []) {
      const item = document.createElement("div");
      item.className = "socket-item";
      const dot = document.createElement("div");
      dot.className = "socket-dot";
      dot.style.background = SOCKET_COLORS[inp.type] || "#9ca3af";
      dot.dataset.nodeId = node.id;
      dot.dataset.socketType = "input";
      dot.dataset.socketName = inp.name;
      dot.onmouseup = (e) => {
        e.stopPropagation();
        if (linkingFrom && linkingFrom.nodeId !== node.id) {
          graph.edges = graph.edges.filter((ed) => !(ed.to_node === node.id && ed.to_input === inp.name));
          graph.edges.push({
            id: "e" + Date.now() + Math.random(),
            from_node: linkingFrom.nodeId,
            from_output: linkingFrom.outputName,
            to_node: node.id,
            to_input: inp.name,
          });
          linkingFrom = null;
          renderEdges();
        }
      };
      item.appendChild(dot);
      item.appendChild(document.createTextNode(inp.name));
      inCol.appendChild(item);
    }

    const outCol = document.createElement("div");
    outCol.className = "sockets-col";
    for (const out of def.outputs || []) {
      const item = document.createElement("div");
      item.className = "socket-item out";
      item.appendChild(document.createTextNode(out.name));
      const dot = document.createElement("div");
      dot.className = "socket-dot";
      dot.style.background = SOCKET_COLORS[out.type] || "#9ca3af";
      dot.dataset.nodeId = node.id;
      dot.dataset.socketType = "output";
      dot.dataset.socketName = out.name;
      dot.onmousedown = (e) => {
        e.stopPropagation();
        const pos = getSocketWorldPos(dot);
        linkingFrom = { nodeId: node.id, outputName: out.name, x: pos.x, y: pos.y };
      };
      item.appendChild(dot);
      outCol.appendChild(item);
    }

    socketsRow.appendChild(inCol);
    socketsRow.appendChild(outCol);
    body.appendChild(socketsRow);

    // Parameter Widgets
    for (const [key, spec] of Object.entries(def.params || {})) {
      const row = document.createElement("div");
      row.className = "widget-row";
      const lbl = document.createElement("label");
      lbl.className = "widget-label";
      lbl.textContent = key.replace(/_/g, " ");
      row.appendChild(lbl);

      if (spec.type === "select") {
        const sel = document.createElement("select");
        sel.className = "widget-input";
        for (const optVal of spec.options) {
          const opt = document.createElement("option");
          opt.value = optVal;
          opt.textContent = optVal;
          if (String(node.params[key]) === String(optVal)) opt.selected = true;
          sel.appendChild(opt);
        }
        sel.onchange = () => (node.params[key] = sel.value);
        row.appendChild(sel);
      } else if (spec.type === "checkpoint_select") {
        const sel = document.createElement("select");
        sel.className = "widget-input";
        const curVal = node.params[key] || spec.default;
        const choices = Array.from(new Set([curVal, ...CHECKPOINTS])).filter(Boolean);
        for (const c of choices) {
          const opt = document.createElement("option");
          opt.value = c;
          opt.textContent = c;
          if (curVal === c) opt.selected = true;
          sel.appendChild(opt);
        }
        sel.onchange = () => (node.params[key] = sel.value);
        row.appendChild(sel);
      } else if (spec.type === "boolean") {
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = Boolean(node.params[key]);
        chk.onchange = () => (node.params[key] = chk.checked);
        row.appendChild(chk);
      } else if (spec.type === "image_upload") {
        const wrap = document.createElement("div");
        wrap.style.display = "flex";
        wrap.style.gap = "4px";
        const sel = document.createElement("select");
        sel.className = "widget-input";
        const choices = ["synthetic_sample", ...UPLOADS];
        for (const c of choices) {
          const opt = document.createElement("option");
          opt.value = c;
          opt.textContent = c;
          if (node.params[key] === c) opt.selected = true;
          sel.appendChild(opt);
        }
        sel.onchange = () => (node.params[key] = sel.value);

        const upBtn = document.createElement("button");
        upBtn.className = "btn btn-secondary";
        upBtn.style.padding = "4px 8px";
        upBtn.textContent = "↑";
        upBtn.title = "Upload image";
        const fileIn = document.createElement("input");
        fileIn.type = "file";
        fileIn.accept = "image/*";
        fileIn.hidden = true;
        upBtn.onclick = () => fileIn.click();
        fileIn.onchange = async () => {
          if (!fileIn.files.length) return;
          const fd = new FormData();
          fd.append("file", fileIn.files[0]);
          const r = await fetch(apiUrl("/api/upload"), { method: "POST", body: fd });
          const d = await r.json();
          if (!UPLOADS.includes(d.filename)) UPLOADS.push(d.filename);
          node.params[key] = d.filename;
          renderNodes();
          renderEdges();
        };
        wrap.appendChild(sel);
        wrap.appendChild(upBtn);
        wrap.appendChild(fileIn);
        row.appendChild(wrap);
      } else {
        const inp = document.createElement("input");
        inp.className = "widget-input";
        inp.type = spec.type === "text" ? "text" : "number";
        if (spec.min !== undefined) inp.min = spec.min;
        if (spec.max !== undefined) inp.max = spec.max;
        if (spec.step !== undefined) inp.step = spec.step;
        inp.value = node.params[key] ?? spec.default;
        inp.onchange = () => {
          node.params[key] = spec.type === "text" ? inp.value : Number(inp.value);
        };
        row.appendChild(inp);
      }
      body.appendChild(row);
    }

    // Dynamic preview container inside node
    const previewContainer = document.createElement("div");
    previewContainer.id = `preview-${node.id}`;
    body.appendChild(previewContainer);

    card.appendChild(body);
    nodesLayer.appendChild(card);
  }
}

function getSocketWorldPos(dotEl) {
  const rect = dotEl.getBoundingClientRect();
  const worldRect = canvasWorld.getBoundingClientRect();
  return {
    x: (rect.left + rect.width / 2 - worldRect.left) / pan.scale,
    y: (rect.top + rect.height / 2 - worldRect.top) / pan.scale,
  };
}

function bezierPath(x1, y1, x2, y2) {
  const dx = Math.max(40, Math.abs(x2 - x1) * 0.55);
  return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
}

function renderEdges(tempEnd = null) {
  edgesSvg.innerHTML = "";
  for (const edge of graph.edges) {
    const outDot = document.querySelector(
      `.socket-dot[data-node-id="${edge.from_node}"][data-socket-type="output"][data-socket-name="${edge.from_output}"]`
    );
    const inDot = document.querySelector(
      `.socket-dot[data-node-id="${edge.to_node}"][data-socket-type="input"][data-socket-name="${edge.to_input}"]`
    );
    if (!outDot || !inDot) continue;

    const p1 = getSocketWorldPos(outDot);
    const p2 = getSocketWorldPos(inDot);
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", bezierPath(p1.x, p1.y, p2.x, p2.y));
    path.setAttribute("class", "edge-path");
    path.title = "Click to disconnect";
    path.onclick = () => {
      graph.edges = graph.edges.filter((e) => e.id !== edge.id);
      renderEdges();
    };
    edgesSvg.appendChild(path);
  }

  if (linkingFrom && tempEnd) {
    const temp = document.createElementNS("http://www.w3.org/2000/svg", "path");
    temp.setAttribute("d", bezierPath(linkingFrom.x, linkingFrom.y, tempEnd.x, tempEnd.y));
    temp.setAttribute("class", "edge-temp");
    edgesSvg.appendChild(temp);
  }
}

function bindCanvasEvents() {
  canvasContainer.onmousedown = (e) => {
    if (e.target === canvasContainer || e.target === canvasWorld || e.target === edgesSvg) {
      draggingPan = { startX: e.clientX - pan.x, startY: e.clientY - pan.y };
    }
  };

  window.onmousemove = (e) => {
    if (draggingNode) {
      const dx = (e.clientX - draggingNode.startX) / pan.scale;
      const dy = (e.clientY - draggingNode.startY) / pan.scale;
      draggingNode.node.x = Math.round(draggingNode.origX + dx);
      draggingNode.node.y = Math.round(draggingNode.origY + dy);
      const card = document.getElementById(`node-${draggingNode.node.id}`);
      if (card) {
        card.style.left = `${draggingNode.node.x}px`;
        card.style.top = `${draggingNode.node.y}px`;
      }
      renderEdges();
    } else if (draggingPan) {
      pan.x = e.clientX - draggingPan.startX;
      pan.y = e.clientY - draggingPan.startY;
      applyTransform();
    } else if (linkingFrom) {
      const worldRect = canvasWorld.getBoundingClientRect();
      const tx = (e.clientX - worldRect.left) / pan.scale;
      const ty = (e.clientY - worldRect.top) / pan.scale;
      renderEdges({ x: tx, y: ty });
    }
  };

  window.onmouseup = () => {
    draggingNode = null;
    draggingPan = null;
    if (linkingFrom) {
      linkingFrom = null;
      renderEdges();
    }
  };

  canvasContainer.onwheel = (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.08 : 0.92;
    pan.scale = Math.min(1.8, Math.max(0.45, pan.scale * factor));
    applyTransform();
  };

  document.getElementById("btn-zoom-in").onclick = () => {
    pan.scale = Math.min(1.8, pan.scale * 1.15);
    applyTransform();
  };
  document.getElementById("btn-zoom-out").onclick = () => {
    pan.scale = Math.max(0.45, pan.scale * 0.85);
    applyTransform();
  };
  document.getElementById("btn-zoom-reset").onclick = () => {
    pan = { x: 0, y: 0, scale: 1 };
    applyTransform();
  };

  document.getElementById("btn-save-json").onclick = () => {
    const blob = new Blob([JSON.stringify(graph, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "quantum_workflow.json";
    a.click();
  };

  const fileLoad = document.getElementById("file-load-json");
  document.getElementById("btn-load-json").onclick = () => fileLoad.click();
  fileLoad.onchange = async () => {
    if (!fileLoad.files.length) return;
    const text = await fileLoad.files[0].text();
    graph = JSON.parse(text);
    renderAll();
    setToast("Workflow JSON loaded.");
  };

  btnQueue.onclick = () => {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      setToast("WebSocket disconnected. Reconnecting...");
      return;
    }
    clearNodeStates();
    lossHistory = [];
    drawChart();
    ws.send(JSON.stringify({ action: "run_workflow", graph }));
    btnQueue.disabled = true;
    btnStop.disabled = false;
  };

  btnStop.onclick = () => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: "stop_workflow" }));
    }
  };
}

function applyTransform() {
  canvasWorld.style.transform = `translate(${pan.x}px, ${pan.y}px) scale(${pan.scale})`;
}

function clearNodeStates() {
  document.querySelectorAll(".node-card").forEach((el) => {
    el.classList.remove("running", "completed", "error");
  });
}

function setToast(msg) {
  statusToast.textContent = msg;
}

function connectWebSocket() {
  if (ws) {
    ws.onclose = null;
    ws.close();
  }
  let wsUrl;
  if (remoteBaseUrl) {
    const clean = remoteBaseUrl.replace(/\/+$/, "");
    wsUrl = clean.replace(/^http/, "ws") + "/ws";
  } else {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    wsUrl = `${proto}//${location.host}/ws`;
  }
  ws = new WebSocket(wsUrl);

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    handleServerEvent(msg);
  };

  ws.onclose = () => {
    setToast("Disconnected — retrying in 3s...");
    setTimeout(connectWebSocket, 3000);
  };
}

function handleServerEvent(msg) {
  const execStatus = document.getElementById("exec-status");
  const execProgress = document.getElementById("exec-progress");

  if (msg.type === "workflow_started") {
    execStatus.textContent = `Running (${msg.total_nodes} nodes) on ${msg.device}...`;
    execProgress.style.width = "5%";
  } else if (msg.type === "node_running") {
    document.getElementById(`node-${msg.node_id}`)?.classList.add("running");
    execStatus.textContent = `Executing ${msg.node_type} (step ${msg.step})...`;
  } else if (msg.type === "node_completed") {
    const card = document.getElementById(`node-${msg.node_id}`);
    card?.classList.remove("running");
    card?.classList.add("completed");
  } else if (msg.type === "node_error") {
    const card = document.getElementById(`node-${msg.node_id}`);
    card?.classList.remove("running");
    card?.classList.add("error");
    execStatus.textContent = `Error: ${msg.error}`;
    setToast(`Error: ${msg.error}`);
    btnQueue.disabled = false;
    btnStop.disabled = true;
  } else if (msg.type === "node_preview") {
    const box = document.getElementById(`preview-${msg.node_id}`);
    if (box) {
      box.innerHTML = "";
      if (msg.info) {
        const b = document.createElement("div");
        b.className = "node-info-badge";
        b.textContent = msg.info;
        box.appendChild(b);
      }
      if (msg.image) {
        const img = document.createElement("img");
        img.className = "node-preview-img";
        img.src = msg.image;
        box.appendChild(img);
      }
    }
  } else if (msg.type === "training_progress") {
    const p = msg.progress;
    const pct = Math.round((p.epoch / p.epochs) * 100);
    execProgress.style.width = `${pct}%`;
    execStatus.textContent = `Training Epoch ${p.epoch}/${p.epochs} | Loss: ${p.val_loss} | ${p.metric_name}: ${p.val_score}`;
    lossHistory.push(p);
    drawChart();
    document.getElementById("metrics-readout").textContent =
      `Epoch ${p.epoch}/${p.epochs} — Train Loss: ${p.train_loss} | Val Loss: ${p.val_loss} | ${p.metric_name}: ${p.val_score}`;

    if (msg.preview_image) {
      document.getElementById("output-preview-box").innerHTML = `<img src="${msg.preview_image}" />`;
    }
  } else if (msg.type === "final_output") {
    if (msg.image) {
      document.getElementById("output-preview-box").innerHTML = `<img src="${msg.image}" />`;
    }
    if (msg.metrics) {
      document.getElementById("output-json").textContent = JSON.stringify(msg.metrics, null, 2);
    }
  } else if (msg.type === "workflow_finished") {
    execProgress.style.width = "100%";
    execStatus.textContent = "Completed successfully!";
    setToast("Workflow completed!");
    btnQueue.disabled = false;
    btnStop.disabled = true;
  } else if (msg.type === "workflow_cancelled") {
    execStatus.textContent = "Workflow stopped.";
    btnQueue.disabled = false;
    btnStop.disabled = true;
  } else if (msg.type === "error") {
    setToast(msg.message);
    execStatus.textContent = `Error: ${msg.message}`;
    btnQueue.disabled = false;
    btnStop.disabled = true;
  }
}

function drawChart() {
  const canvas = document.getElementById("metrics-chart");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (lossHistory.length === 0) return;

  const pad = 20;
  const losses = lossHistory.map((d) => d.val_loss);
  const scores = lossHistory.map((d) => d.val_score);
  const maxLoss = Math.max(1.0, ...losses);

  // Grid line
  ctx.strokeStyle = "#262936";
  ctx.lineWidth = 1;
  for (let i = 1; i <= 3; i++) {
    const y = pad + ((h - 2 * pad) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad, y);
    ctx.lineTo(w - pad, y);
    ctx.stroke();
  }

  const plotLine = (vals, maxV, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    vals.forEach((v, i) => {
      const x = pad + (vals.length === 1 ? 0 : (i / (vals.length - 1)) * (w - 2 * pad));
      const y = h - pad - (Math.min(v, maxV) / maxV) * (h - 2 * pad);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };

  plotLine(losses, maxLoss, "#f59e0b"); // Val Loss (amber)
  plotLine(scores, 1.0, "#22c55e");     // Val Score (green)

  ctx.font = "10px sans-serif";
  ctx.fillStyle = "#f59e0b";
  ctx.fillText("Val Loss", 8, 12);
  ctx.fillStyle = "#22c55e";
  ctx.fillText("Metric (IoU/Acc)", 68, 12);
}

init();
