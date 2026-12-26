/* 实时调色+智能锐化：高级微调折叠 + 免执行实时预览
 * 1) 后端把 9 个高级控件的 options.advanced 设为 True（默认收起，原生生效）；
 *    本脚本通过 LiteGraph widget 的 advanced/hidden 属性随「高级微调」切换显示/隐藏。
 * 2) 调色参数一改，防抖后直接把当前参数 POST 到后端预览接口：
 *    后端用最近一次进入调色节点的原图 + 同一套调色代码直接算好存临时 PNG 返回，
 *    前端把下游 PreviewImage 节点的预览图换掉。完全不提交队列、不跑工作流、不碰上游。
 *    只有在后端还没有底图缓存（ComfyUI 重启后没跑过）时，才回退成普通运行一次建立缓存。 */
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const NODE_CLASS = "ColorGrade";
const DISPLAY_TITLE = "实时调色+智能锐化";
const isTargetType = (t) => t === NODE_CLASS;
const TOGGLE_NAME = "高级微调";
const ADVANCED_WIDGETS = new Set([
  "曝光", "对比度", "饱和度", "色温", "高光", "阴影", "颗粒", "暗角", "LUT 文件",
]);
const PARAM_NAMES = [
  "滤镜风格", "风格强度", "智能锐化", "细节保护", "运行设备",
  ...ADVANCED_WIDGETS,
];
const AUTO_KEY = "ColorGrade.AutoPreview";
const DEBOUNCE_MS = 60;
const PREVIEW_PATH = "/color_grade_preview/preview";

function getWidget(node, name) {
  return (node.widgets || []).find((w) => w && w.name === name) || null;
}

function syncNode(node) {
  if (!node || !isTargetType(node.type)) return;
  // 标题强制显示中文名：旧工作流里存下来的英文/带前缀标题会被就地改写
  if (node.title !== DISPLAY_TITLE) {
    try { node.title = DISPLAY_TITLE; } catch (e) {}
  }
  const toggle = getWidget(node, TOGGLE_NAME);
  const open = !!(toggle && String(toggle.value) === "展开");
  const styleW = getWidget(node, "滤镜风格");
  const customLut = !!(styleW && String(styleW.value).startsWith("自定义"));
  for (const w of (node.widgets || [])) {
    if (!w || !ADVANCED_WIDGETS.has(w.name)) continue;
    // 选「自定义 LUT」时，LUT 文件选择框即使高级微调收起也强制露出来
    const wantHidden = !open && !(customLut && w.name === "LUT 文件");
    if (w.hidden !== wantHidden) {
      try { w.hidden = wantHidden; } catch (e) {}
    }
    if (w.advanced !== wantHidden) {
      try { w.advanced = wantHidden; } catch (e) {}
    }
  }
}

/* ==================== 免执行实时调色预览 ==================== */
function autoEnabled() {
  try { return localStorage.getItem(AUTO_KEY) !== "0"; } catch (e) { return true; }
}

function setAutoEnabled(v) {
  try { localStorage.setItem(AUTO_KEY, v ? "1" : "0"); } catch (e) {}
}

function gradeNode() {
  return ((app.graph && app.graph._nodes) || []).find((n) => n && isTargetType(n.type)) || null;
}

function collectParams(node) {
  const out = {};
  for (const name of PARAM_NAMES) {
    const w = getWidget(node, name);
    if (w && w.value !== undefined) out[name] = w.value;
  }
  return out;
}

function getLink(graph, lid) {
  const ls = graph.links || graph._links;
  if (!ls) return null;
  if (typeof ls.get === "function") return ls.get(lid) || null;
  return ls[lid] || null;
}

function linkTarget(graph, lid) {
  const l = getLink(graph, lid);
  if (!l) return null;
  const tid = l.target_id !== undefined ? l.target_id : (Array.isArray(l) ? l[3] : null);
  if (tid === null || tid === undefined) return null;
  if (typeof graph.getNodeById === "function") {
    const n = graph.getNodeById(tid);
    if (n) return n;
  }
  return (graph._nodes || []).find((x) => String(x.id) === String(tid)) || null;
}

/* 顺着调色节点输出找下游的预览节点（PreviewImage） */
function findDownstreamPreview(node) {
  const g = app.graph;
  if (!g || !node) return null;
  const seen = new Set();
  const walk = (n, depth) => {
    if (!n || depth > 8 || seen.has(n)) return null;
    seen.add(n);
    if (n.type === "PreviewImage") return n;
    for (const o of (n.outputs || [])) {
      for (const lid of (o && o.links) || []) {
        const t = linkTarget(g, lid);
        const r = t && walk(t, depth + 1);
        if (r) return r;
      }
    }
    return null;
  };
  for (const o of (node.outputs || [])) {
    for (const lid of (o && o.links) || []) {
      const t = linkTarget(g, lid);
      const r = t && walk(t, 0);
      if (r) return r;
    }
  }
  return null;
}

function repaint(pnode) {
  try { app.canvas && app.canvas.setDirty && app.canvas.setDirty(true, true); } catch (e) {}
  try { pnode.graph && pnode.graph.setDirtyCanvas && pnode.graph.setDirtyCanvas(true, true); } catch (e) {}
  try { app.canvas && app.canvas.draw && app.canvas.draw(true, true); } catch (e) {}
}

/* 把后端刚生成的预览图直接贴到 PreviewImage 节点上 */
function showOnNode(pnode, info) {
  if (!pnode) return;
  const rec = {
    filename: info.filename,
    subfolder: info.subfolder || "",
    type: info.type || "temp",
  };
  pnode.images = [rec];
  const url = `/view?filename=${encodeURIComponent(rec.filename)}&type=${encodeURIComponent(rec.type)}`
    + `&subfolder=${encodeURIComponent(rec.subfolder)}&rand=${Date.now()}`;
  const img = new Image();
  img.onload = () => {
    pnode.imgs = [img];
    pnode.imageIndex = 0;
    repaint(pnode);
  };
  img.src = url;
}

let fallbackLast = 0;
function fallbackRun() {
  // 仅首次：后端还没底图（重启后没跑过）时，普通运行一次把底图交给后端
  const now = Date.now();
  if (now - fallbackLast < 4000) return;
  fallbackLast = now;
  try {
    if (app.queue && app.queue.processingQueue) return;
    const p = app.queuePrompt(0, 1);
    if (p && typeof p.catch === "function") p.catch(() => {});
  } catch (e) {
    console.warn("[实时调色] 首次建立底图失败", e);
  }
}

let seq = 0;
let inflight = false;
let pending = false;

async function requestPreview() {
  if (!autoEnabled()) return;
  if (inflight) { pending = true; return; }
  const node = gradeNode();
  if (!node) return;
  const mySeq = ++seq;
  inflight = true;
  try {
    const res = await api.fetchApi(PREVIEW_PATH, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectParams(node)),
    });
    let data = {};
    try { data = await res.json(); } catch (e) {}
    if (mySeq !== seq) return; // 期间又有新参数，丢弃这次结果
    if (res.ok && data && data.filename) {
      showOnNode(findDownstreamPreview(node), data);
    } else if (data && data.error === "NO_BASE") {
      fallbackRun();
    } else {
      console.warn("[实时调色] 预览失败", res.status, data);
    }
  } catch (e) {
    console.warn("[实时调色] 预览请求异常", e);
  } finally {
    inflight = false;
    if (pending) {
      pending = false;
      requestPreview();
    }
  }
}

let timer = null;
function scheduleAutoPreview() {
  if (!autoEnabled()) return;
  if (timer) clearTimeout(timer);
  timer = setTimeout(() => {
    timer = null;
    requestPreview();
  }, DEBOUNCE_MS);
}

function wrapNodeWidgets(node) {
  if (!node || node._jcgAutoWrapped) return;
  node._jcgAutoWrapped = true;
  for (const w of (node.widgets || [])) {
    if (!w || !(PARAM_NAMES.includes(w.name) || w.name === TOGGLE_NAME)) continue;
    const prev = w.callback;
    w.callback = function () {
      const r = prev && prev.apply(this, arguments);
      // 高级微调只是展开/收起；选风格（含自定义 LUT）时先同步显隐再刷新预览
      if (w.name === TOGGLE_NAME || w.name === "滤镜风格") syncNode(node);
      scheduleAutoPreview();
      return r;
    };
  }
}

let running = false;
function syncAll() {
  try {
    const nodes = (app.graph && app.graph._nodes) || [];
    for (const n of nodes) {
      syncNode(n);
      if (n && isTargetType(n.type)) wrapNodeWidgets(n);
    }
  } catch (e) {}
  if (running) requestAnimationFrame(syncAll);
}

function start() {
  if (running) return;
  running = true;
  requestAnimationFrame(syncAll);
}

app.registerExtension({
  name: "ColorGrade.UI",
  async setup() { start(); },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!nodeData || !isTargetType(nodeData.name)) return;
    start();
    for (const hook of ["onNodeCreated", "onConfigure"]) {
      const prev = nodeType.prototype[hook];
      nodeType.prototype[hook] = function () {
        const r = prev && prev.apply(this, arguments);
        syncNode(this);
        wrapNodeWidgets(this);
        return r;
      };
    }
    const prevMenu = nodeType.prototype.getMenuOptions;
    nodeType.prototype.getMenuOptions = function () {
      const opts = (prevMenu && prevMenu.apply(this, arguments)) || [];
      opts.push(null, {
        content: `调色自动预览：${autoEnabled() ? "开" : "关"}`,
        callback: () => { setAutoEnabled(!autoEnabled()); },
      });
      return opts;
    };
  },
});
