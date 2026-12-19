/**
 * 完整版 Pose Studio 挂载器
 *
 * 原版 vnccs_pose_studio.js 本来是 ComfyUI 节点里的 widget。它的 createUI()
 * 不依赖 node（只用到 this.node 的地方都在 widget 读写节点属性的分支里），
 * 所以这里用一个假 node 实例化，再把 this.container 塞进全屏遮罩即可。
 *
 * 人偶默认用 dummy_white（灰色白模），避免把参考图的人物特征带进姿势槽。
 */

const MASK_ID = 'arkv-pose-full';

// 面板关掉再开要接上次的活儿：姿势 / 机位 / 页签全存 localStorage。
// 之前每次关闭都 dispose 掉 widget，重开是全新一具人偶，摆好的姿势全丢。
const SESSION_KEY = 'arkv.poseStudio.session.v1';
const SESSION_MAX_CHARS = 4 * 1024 * 1024;

// 中文层：用动态 import 带时间戳，避免 ESM 复用旧模块实例
let i18n = null;

let widget = null;
let autosaveTimer = null;
let detachImageImport = null;

function captureSession(w) {
  try {
    if (!w || !w.viewer || typeof w.viewer.getPose !== 'function') return null;
    const poses = (Array.isArray(w.poses) && w.poses.length ? w.poses : [{}])
      .map((p) => ({ ...(p || {}) }));
    const idx = Math.max(0, Math.min(w.activeTab | 0, poses.length - 1));
    const cur = w.viewer.getPose() || {};
    if (!cur.cameraParams && typeof w.currentCameraParams === 'function') {
      cur.cameraParams = w.currentCameraParams();
    }
    cur.prompt = poses[idx] && poses[idx].prompt ? poses[idx].prompt : '';
    poses[idx] = cur;

    // 整份设置：exportParams 全量（背景图单独处理，base64 太大会顶爆 5MB 配额）
    const ep = {};
    Object.keys(w.exportParams || {}).forEach((k) => {
      if (k !== 'background_url') ep[k] = w.exportParams[k];
    });
    let bg = w.exportParams && w.exportParams.background_url
      ? String(w.exportParams.background_url) : null;
    if (bg && bg.length > 300000) bg = null;

    return {
      v: 2,
      at: Date.now(),
      activeTab: idx,
      poses,
      prompts: poses.map((p) => String((p && p.prompt) || '')),
      // 体型/性别/年龄/体重/肌肉/骨长… 全在 meshParams
      mesh: w.meshParams ? { ...w.meshParams } : null,
      export: ep,
      lights: Array.isArray(w.lightParams) ? JSON.parse(JSON.stringify(w.lightParams)) : null,
      lighting_prompts: Array.isArray(w.lightingPrompts) ? w.lightingPrompts.slice() : null,
      background_url: bg,
    };
  } catch (err) {
    console.warn('[ARKV] 3D 姿势会话快照失败', err);
    return null;
  }
}

function saveSession(w) {
  const data = captureSession(w);
  if (!data) return false;
  try {
    const txt = JSON.stringify(data);
    if (txt.length > SESSION_MAX_CHARS) {
      // 姿势太多存不下时只留当前页签，别把整个缓存顶爆
      data.poses = [data.poses[data.activeTab]];
      data.prompts = [data.prompts[data.activeTab]];
      data.activeTab = 0;
      localStorage.setItem(SESSION_KEY, JSON.stringify(data));
    } else {
      localStorage.setItem(SESSION_KEY, txt);
    }
    return true;
  } catch (err) {
    console.warn('[ARKV] 3D 姿势会话写入失败', err);
    return false;
  }
}

function loadSession() {
  try {
    const raw = localStorage.getItem(SESSION_KEY);
    if (!raw) return null;
    const data = JSON.parse(raw);
    if (!data || !Array.isArray(data.poses) || !data.poses.length) return null;
    if (data.v !== 1 && data.v !== 2) return null;
    return data;
  } catch (err) {
    return null;
  }
}

/** v1 老快照（只有姿势+少量导出参数）：保持兼容，别让升级丢掉上次的姿势。 */
function restoreSessionV1(w, data) {
  w.poses = data.poses.map((p) => ({ ...(p || {}) }));
  w.posePrompts = (Array.isArray(data.prompts) && data.prompts.length === w.poses.length)
    ? data.prompts.slice()
    : w.poses.map((p) => String((p && p.prompt) || ''));
  w.activeTab = Math.max(0, Math.min(data.activeTab | 0, w.poses.length - 1));
  const ep = data.exportParams || {};
  ["view_width", "view_height", "bg_color", "keepOriginalLighting", "output_mode"].forEach((k) => {
    if (ep[k] !== undefined && ep[k] !== null && w.exportParams) w.exportParams[k] = ep[k];
  });
  const pose = w.poses[w.activeTab] || {};
  if (w.viewer && typeof w.viewer.setPose === 'function') w.viewer.setPose(pose, true);
  const cp = pose.cameraParams;
  if (cp && w.exportParams) {
    w.exportParams.cam_offset_x = cp.offset_x || 0;
    w.exportParams.cam_offset_y = cp.offset_y || 0;
    w.exportParams.cam_zoom = cp.zoom || 1.0;
    w.exportParams.cam_yaw_deg = cp.yaw_deg || 0;
    w.exportParams.cam_pitch_deg = cp.pitch_deg || 0;
  }
  if (typeof w.syncCameraWidgets === 'function') w.syncCameraWidgets();
  if (typeof w.updateRotationSliders === 'function') w.updateRotationSliders();
  if (typeof w.updateCaptureCameraPreview === 'function') w.updateCaptureCameraPreview();
  if (typeof w.updateTabs === 'function') w.updateTabs();
  if (typeof w.syncPromptFieldToActiveTab === 'function') w.syncPromptFieldToActiveTab();
}

/**
 * v2：整份设置回填。
 * 把快照拼成 Pose Studio 自己的 `pose_data` 结构，再交给 loadFromNode() 还原——
 * 体型（性别/年龄/体重/肌肉/骨长）、导出参数、灯光、页签、皮肤模式、界面模式、
 * 背景图都由它按上游逻辑恢复，比我们逐项 set 更不容易漏。
 */
function restoreSession(w, data) {
  if (!data || data.v !== 2) {
    restoreSessionV1(w, data);
    return true;
  }
  const payload = {
    mesh: data.mesh || undefined,
    export: data.export || undefined,
    poses: data.poses,
    lights: data.lights || undefined,
    activeTab: data.activeTab,
    lighting_prompts: data.lighting_prompts || undefined,
    background_url: data.background_url || null,
  };
  const node = w.node || (w.node = { widgets: [] });
  if (!Array.isArray(node.widgets)) node.widgets = [];
  let pw = node.widgets.find((x) => x && x.name === 'pose_data');
  if (!pw) { pw = { name: 'pose_data', value: '' }; node.widgets.push(pw); }
  pw.value = JSON.stringify(payload);

  if (typeof w.loadFromNode === 'function') {
    w.loadFromNode();          // 内部已含 updateTabs / 皮肤 / 界面模式 / loadModel
  } else {
    restoreSessionV1(w, data);
  }
  if (typeof w.syncCameraWidgets === 'function') w.syncCameraWidgets();
  console.log('[ARKV] 已恢复上次的 3D 会话：页签', (w.activeTab | 0) + 1, '/', (w.poses || []).length);
  return true;
}

/** 从 DataTransfer / 剪贴板里挑出第一张图片文件。 */
function pickImageFile(dt) {
  if (!dt) return null;
  try {
    if (dt.files && dt.files.length) {
      const direct = [...dt.files].find((f) => /^image\//.test(f.type || ''));
      if (direct) return direct;
    }
    if (dt.items && dt.items.length) {
      for (const it of [...dt.items]) {
        if (it && it.kind === 'file' && /^image\//.test(it.type || '')) {
          const f = it.getAsFile();
          if (f) return f;
        }
      }
    }
  } catch (err) {
    console.warn('[ARKV] 读取拖入/粘贴的图片失败', err);
  }
  return null;
}

/**
 * 拖入 / Ctrl+V 粘贴图片 → 直接当姿势参考解析。
 * 面板里的「导入」按钮原本只能点开文件选择框，截图和右键图片都得先存盘，太绕。
 * 返回一个解绑函数，关面板时调用，避免监听挂在 document 上不走。
 */
function attachImageImport(w, mask) {
  // 幂等：面板可能被重复打开，先把上一轮遗留的 UI 清干净，避免叠出两份
  document.querySelectorAll('.arkv-pose-drop-ui').forEach((n) => n.remove());

  const toast = document.createElement('div');
  toast.className = 'arkv-pose-drop-ui';
  toast.style.cssText = [
    'position:fixed', 'left:50%', 'top:16px', 'transform:translateX(-50%)', 'z-index:100001',
    'padding:8px 16px', 'border-radius:9px', 'background:rgba(20,16,30,.94)',
    'border:1px solid #e06a95', 'color:#ffe8f0', 'font-size:13px', 'font-weight:600',
    'box-shadow:0 8px 22px rgba(0,0,0,.35)', 'display:none', 'pointer-events:none',
  ].join(';');
  document.body.appendChild(toast);
  let hideTimer = null;
  const say = (text, ms = 2400) => {
    toast.textContent = text;
    toast.style.display = 'block';
    if (hideTimer) clearTimeout(hideTimer);
    hideTimer = setTimeout(() => { toast.style.display = 'none'; }, ms);
  };

  const overlay = document.createElement('div');
  overlay.className = 'arkv-pose-drop-ui';
  overlay.style.cssText = [
    'position:fixed', 'inset:0', 'z-index:99999', 'display:none',
    'align-items:center', 'justify-content:center', 'pointer-events:none',
    'background:rgba(11,14,19,.55)', 'border:2px dashed #e06a95',
    'color:#fff', 'font-size:19px', 'font-weight:700', 'letter-spacing:.5px',
  ].join(';');
  overlay.textContent = '松开鼠标：用这张图摆姿势';
  document.body.appendChild(overlay);

  const tip = document.createElement('div');
  tip.className = 'arkv-pose-drop-ui';
  tip.style.cssText = [
    'position:fixed', 'left:12px', 'bottom:12px', 'z-index:100000', 'pointer-events:none',
    'padding:5px 10px', 'border-radius:7px', 'background:rgba(20,16,30,.72)',
    'border:1px solid rgba(224,106,149,.35)', 'color:#d9cfe8', 'font-size:11px',
  ].join(';');
  tip.textContent = '拖入图片 或 Ctrl+V 粘贴 → 自动摆姿势';
  document.body.appendChild(tip);

  const run = async (file) => {
    if (!file) return;
    overlay.style.display = 'none';
    if (!w.viewer || typeof w.viewer.isInitialized !== 'function' || !w.viewer.isInitialized()) {
      say('3D 视图还没准备好，稍等一下', 3000);
      return;
    }
    say('正在用这张图解析姿势…', 8000);
    try {
      await w.importImageAsPose(file);
      say('✓ 已按图片摆好姿势');
      saveSession(w);
    } catch (err) {
      console.error('[ARKV] 拖入/粘贴图片解析失败', err);
      say('导入失败：' + (err && err.message ? err.message : err), 4200);
    }
  };

  const isFileDrag = (e) => {
    const types = e && e.dataTransfer ? [...(e.dataTransfer.types || [])] : [];
    return types.includes('Files');
  };

  const onDragOver = (e) => {
    if (!isFileDrag(e)) return;          // 姿势库里拖条目不算，交给上游
    e.preventDefault();
    e.stopPropagation();
    if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    overlay.style.display = 'flex';
  };
  const onDragLeave = () => { overlay.style.display = 'none'; };
  const onDrop = async (e) => {
    if (!isFileDrag(e)) return;
    const file = pickImageFile(e.dataTransfer);
    if (!file) { overlay.style.display = 'none'; return; }
    e.preventDefault();
    e.stopPropagation();
    await run(file);
  };
  const onPaste = async (e) => {
    const file = pickImageFile(e.clipboardData);
    if (!file) return;
    e.preventDefault();
    await run(file);
  };

  mask.addEventListener('dragover', onDragOver, true);
  mask.addEventListener('dragleave', onDragLeave, true);
  mask.addEventListener('drop', onDrop, true);
  // paste 必须挂 document：焦点在面板里任意位置（含 canvas）都能收到
  document.addEventListener('paste', onPaste, true);

  return () => {
    mask.removeEventListener('dragover', onDragOver, true);
    mask.removeEventListener('dragleave', onDragLeave, true);
    mask.removeEventListener('drop', onDrop, true);
    document.removeEventListener('paste', onPaste, true);
    if (hideTimer) clearTimeout(hideTimer);
    document.querySelectorAll('.arkv-pose-drop-ui').forEach((n) => n.remove());
  };
}

window.arkvPoseStudioReset = function () {  try {
    localStorage.removeItem(SESSION_KEY);
    console.log('[ARKV] 3D 姿势会话已清空，下次打开是新人偶');
  } catch (err) {
    console.warn('[ARKV] 清空会话失败', err);
  }
};

async function build() {
  if (widget && widget._disposed) widget = null;   // 上次关面板已经销毁，这里重建
  if (widget) return widget;
  const mod = await import(new URL('./vnccs_pose_studio.js', import.meta.url).href + '?t=' + Date.now());
  const Widget = window.__ArkPoseStudioWidget || mod.PoseStudioWidget;
  if (!Widget) throw new Error('没拿到 PoseStudioWidget');

  const fakeNode = {
    widgets: [],
    addWidget(w) {
      this.widgets.push(w);
      return w;
    },
    setDirtyCanvas() {},
    onWidgetChanged() {},
  };

  widget = new Widget(fakeNode);
  if (widget.exportParams) widget.exportParams.skin_type = 'dummy_white';
  return widget;
}

async function pushToPoseSlots(dataUrl) {
  const blob = await (await fetch(dataUrl)).blob();

  const pickInputs = () =>
    [...document.querySelectorAll('#arkv_pose_image')]
      .map((host) => host.querySelector('input[type="file"]'))
      .filter(Boolean);

  let inputs = pickInputs();

  // 配方面板折叠时 gradio 不渲染槽位内部节点，先展开再取一次
  if (!inputs.length) {
    const wrap = [...document.querySelectorAll('.label-wrap, button.label-wrap')].find(
      (el) => el.textContent.includes('Anima 参考三槽')
    );
    if (wrap && !wrap.closest('.accordion')?.classList.contains('open')) {
      wrap.click();
      await new Promise((r) => setTimeout(r, 1500));
      inputs = pickInputs();
    }
  }

  let pushed = 0;
  for (const input of inputs) {
    try {
      const dt = new DataTransfer();
      dt.items.add(new File([blob], 'pose_studio.png', { type: 'image/png' }));
      input.files = dt.files;
      input.dispatchEvent(new Event('change', { bubbles: true }));
      pushed += 1;
    } catch (err) {
      console.warn('[ARKV] 姿势槽回填失败', err);
    }
  }
  return pushed;
}

async function waitViewerReady(w, timeoutMs = 20000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    if (w.viewer && typeof w.viewer.isInitialized === 'function' && w.viewer.isInitialized()) return true;
    await new Promise((r) => setTimeout(r, 250));
  }
  return false;
}

/** 把姿势槽里那张图取下来，当成「导入」交给 Pose Studio 解析。 */
async function autoImportImage(w, src) {
  if (!(await waitViewerReady(w))) throw new Error('3D 视图还没准备好');
  const resp = await fetch(src);
  if (!resp.ok) throw new Error('取图失败 HTTP ' + resp.status);
  const blob = await resp.blob();
  const type = blob.type || 'image/png';
  const ext = /jpe?g/i.test(type) ? 'jpg' : /webp/i.test(type) ? 'webp' : 'png';
  const file = new File([blob], 'pose_source.' + ext, { type });
  return await w.importImageAsPose(file);
}

export async function openPoseStudio(opts = {}) {
  // 上一次面板可能是被直接移除的（没走关闭），定时器要一并收掉
  if (autosaveTimer) { clearInterval(autosaveTimer); autosaveTimer = null; }
  document.querySelectorAll('#' + MASK_ID).forEach((n) => n.remove());

  const w = await build();

  try {
    i18n = await import(new URL('./pose_i18n.js', import.meta.url).href + '?t=' + Date.now());
  } catch (err) {
    console.warn('[ARKV] 中文层加载失败', err);
    i18n = null;
  }

  const mask = document.createElement('div');
  mask.id = MASK_ID;
  mask.style.cssText = 'position:fixed;inset:0;z-index:99998;background:#0b0e13;overflow:auto';

  const close = document.createElement('button');
  close.textContent = '✕';
  close.title = '关闭';
  close.style.cssText = [
    'position:fixed', 'right:3px', 'top:3px', 'z-index:100000',
    'width:26px', 'height:26px', 'border-radius:50%',
    'border:1px solid #4a4a5a', 'background:rgba(27,26,36,.92)', 'color:#e8e2f5',
    'font-size:13px', 'line-height:1', 'cursor:pointer', 'opacity:.85',
  ].join(';');
  close.onclick = () => {
    if (i18n) i18n.destroyPoseI18n();
    // 关面板前先记住姿势，下次打开接着摆（localStorage 那个坑专门治这个）
    if (autosaveTimer) { clearInterval(autosaveTimer); autosaveTimer = null; }
    if (widget) saveSession(widget);
    if (detachImageImport) { try { detachImageImport(); } catch (err) { /* ignore */ } detachImageImport = null; }
    // 彻底销毁：监听 / 定时器 / 观察器 / WebGL / morph worker 全断掉，下次开面板重新 build
    try { if (widget && typeof widget.dispose === 'function') widget.dispose(); } catch (err) { console.warn('[ARKV] Pose Studio 清理失败', err); }
    widget = null;
    if (window.__arkvPoseWidget === w) window.__arkvPoseWidget = null;
    mask.remove();
  };

  const applyBtn = document.createElement('button');
  applyBtn.type = 'button';
  applyBtn.textContent = '↪ 填入姿势槽';
  applyBtn.style.cssText = [
    'position:fixed', 'right:18px', 'bottom:112px', 'z-index:100000',
    'padding:9px 18px', 'border-radius:9px', 'font-size:13px', 'font-weight:600',
    'border:1px solid #e06a95', 'background:#f06a95', 'color:#fff', 'cursor:pointer',
    'box-shadow:0 8px 22px rgba(240,106,149,.35)',
  ].join(';');
  applyBtn.onclick = async () => {
    if (applyBtn.disabled) return;
    applyBtn.disabled = true;
    applyBtn.textContent = '导出中…';
    try {
      const ep = w.exportParams || {};
      // 面板里存的是 view_width / view_height；cam_width 是旧键名，留作兼容
      const width = Math.round(Number(ep.view_width) || Number(ep.cam_width) || 1024);
      const height = Math.round(Number(ep.view_height) || Number(ep.cam_height) || 1024);
      const zoom = Number(ep.cam_zoom) || 1;
      const yaw = Number(ep.cam_yaw_deg) || 0;
      const pitch = Number(ep.cam_pitch_deg) || 0;
      // 画布上那圈黄色取景框＝输出取景范围，导出必须严格按它来：
      //   width/height 决定输出比例，offset/zoom/yaw/pitch 全部照抄面板参数。
      // 之前 offset 被写死成 0，人偶就会整体挪位（缩放到 1.4 时可差 170 px）。
      const offsetX = Number(ep.cam_offset_x) || 0;
      const offsetY = Number(ep.cam_offset_y) || 0;

      if (!w.viewer) throw new Error('3D 视图还没准备好');
      const png = w.viewer.capture(width, height, zoom, [255, 255, 255], offsetX, offsetY, yaw, pitch, 1.0);
      if (!png) throw new Error('渲染结果为空');

      const resp = await fetch('/arkv/pose/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataUrl: png, slot: 'pose', width, height, style: 'dummy_white' }),
      });
      const data = await resp.json();
      if (!data || !data.ok) throw new Error((data && data.error) || '保存失败');

      // 告诉姿势槽提示脚本：接下来这张图是插件生成的，别提示"外部图"
      window.__arkvFromStudioUntil = Date.now() + 15000;

      // 回填：隐藏按钮的 click() 在 Gradio 4 里不触发 handler，
      // 改成把 Blob 塞进图片组件的 file input，走它自己的上传链路。
      const pushed = await pushToPoseSlots(png);
      saveSession(w);

      applyBtn.textContent = pushed ? '✓ 已填入姿势槽' : '没找到槽位，展开配方面板后重试';
      setTimeout(() => {
        applyBtn.textContent = '↪ 填入姿势槽';
        applyBtn.disabled = false;
      }, 2000);
    } catch (err) {
      console.error('[ARKV] 填入姿势槽失败', err);
      applyBtn.textContent = '✗ 失败：' + (err && err.message ? err.message : err);
      setTimeout(() => {
        applyBtn.textContent = '↪ 填入姿势槽';
        applyBtn.disabled = false;
      }, 2600);
    }
  };

  // 3D 画面的宽高比直接推到上面的「宽度/高度」：出图比例 = 取景框比例，构图不跳
  const fitBtn = document.createElement('button');
  fitBtn.type = 'button';
  fitBtn.textContent = '📐 画面比例';
  fitBtn.title = '按当前取景框（输出宽高）的比例，把文生图/图生图的宽度、高度改成一致（面积不变）';
  fitBtn.style.cssText = [
    'position:fixed', 'right:200px', 'bottom:112px', 'z-index:100000',
    'padding:9px 14px', 'border-radius:9px', 'font-size:13px', 'font-weight:600',
    'border:1px solid #4a4a5a', 'background:rgba(27,26,36,.92)', 'color:#e8e2f5', 'cursor:pointer',
  ].join(';');
  fitBtn.onclick = () => {
    const ep = w.exportParams || {};
    const vw = Math.round(Number(ep.view_width) || Number(ep.cam_width) || 1024);
    const vh = Math.round(Number(ep.view_height) || Number(ep.cam_height) || 1024);
    const fit = window.arkvFitToSize ? window.arkvFitToSize(vw, vh) : null;
    if (!fit) {
      fitBtn.textContent = window.arkvFitToSize ? '✗ 读不到宽度/高度' : '✗ 刷新页面再试';
    } else {
      fitBtn.textContent = '✓ ' + fit.w + '×' + fit.h;
    }
    setTimeout(() => { fitBtn.textContent = '📐 画面比例'; }, 2000);
  };

  const container = w.container;
  container.style.width = '100%';
  container.style.height = '100%';

  mask.appendChild(container);
  mask.appendChild(applyBtn);
  mask.appendChild(fitBtn);
  mask.appendChild(close);
  document.body.appendChild(mask);

  // 拖入 / Ctrl+V：把图片直接交给 Pose Studio 解析成姿势
  if (detachImageImport) { try { detachImageImport(); } catch (err) { /* ignore */ } }
  detachImageImport = attachImageImport(w, mask);

  if (i18n) i18n.initPoseI18n(mask);

  const ready = w.viewer && Array.isArray(w.viewer.bones) && w.viewer.bones.length > 0;
  if (!ready) {
    try {
      await w.loadModel();
    } catch (err) {
      console.error('[ARKV] Pose Studio 载入人偶失败', err);
    }
  }

  // 接上次的姿势：人偶和模型都就绪之后再 setPose，否则 viewer 还没初始化，摆了也白摆
  const savedSession = loadSession();
  if (savedSession) {
    const ok = await waitViewerReady(w, 8000);
    if (ok) {
      restoreSession(w, savedSession);
    } else {
      console.warn('[ARKV] 3D 视图 8s 内没就绪，跳过姿势恢复');
    }
  }

  // 边摆边存：4s 一次，避免"摆了半天忘了保存就关掉"
  if (autosaveTimer) clearInterval(autosaveTimer);
  autosaveTimer = setInterval(() => saveSession(w), 4000);

  // 方便调试：页面里取到当前实例
  window.__arkvPoseWidget = w;

  // 姿势槽自动送图：等视图就绪后直接把这张图解析成人偶姿势
  if (opts && opts.image && opts.autoImport !== false) {
    autoImportImage(w, opts.image).catch((err) => {
      console.error('[ARKV] 自动导入姿势图片失败', err);
      if (w.showMessage) {
        w.showMessage(
          '自动导入失败：' + (err && err.message ? err.message : err) + '。可以点底部的「导入」手动选图。',
          true
        );
      }
    });
  }

  return w;
}

window.arkvOpenPoseStudio = openPoseStudio;