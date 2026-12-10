/**
 * Anima Role-Ref-KV · Pose Studio
 *
 * 把 VNCCS 的 PoseViewerCore（纯 Three.js，MIT / MiuProject）接进 Forge Neo：
 * 摆姿势 → 切「灰色黏土」白模 → capture 出 PNG → 回填姿势槽。
 *
 * 内核完全复用，本文件只负责外壳与导出；不改内核任何一行。
 */

const CORE_FILE = 'vnccs_pose_studio_core.js';

const RENDER_STYLES = [
  ['clay', '灰色黏土（白模）'],
  ['original', '原有材质'],
  ['lineart', '线稿'],
];

const VIEWS = [
  ['默认', 0, 0],
  ['正面', 0, 0],
  ['左侧', 90, 0],
  ['右侧', -90, 0],
  ['三分面', 45, -10],
  ['俯视', 0, -25],
  ['仰视', 0, 20],
];

const SIZES = [
  [768, 1024],
  [896, 1152],
  [1024, 1365],
];

// 人偶网格（MakeHuman 求解结果，离线预生成）与内置姿势库
const POSE_ROOT = new URL('.', import.meta.url).href;   // .../arkv/pose3d/
const CHAR_URL = POSE_ROOT + 'character.json';
const POSES_URL = POSE_ROOT + 'poses/';

let charCache = null;
let poseIndexCache = null;

async function loadCharacter(viewer) {
  if (!charCache) {
    const resp = await fetch(CHAR_URL);
    if (!resp.ok) throw new Error('人偶数据 ' + resp.status);
    charCache = await resp.json();
  }
  viewer.loadData(charCache);
  return charCache;
}

async function loadPoseIndex() {
  if (!poseIndexCache) {
    const resp = await fetch(POSES_URL + 'index.json');
    if (!resp.ok) throw new Error('姿势索引 ' + resp.status);
    poseIndexCache = await resp.json();
  }
  return poseIndexCache;
}

async function applyPose(viewer, item) {
  const resp = await fetch(POSE_ROOT + item.json);
  if (!resp.ok) throw new Error('姿势 ' + item.json + ' ' + resp.status);
  const data = await resp.json();
  viewer.setPose(data, true);
}

let coreMod = null;
let ui = null;

async function loadCore() {
  if (!coreMod) {
    coreMod = await import(new URL(CORE_FILE, import.meta.url).href);
  }
  return coreMod;
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

function injectStyle() {
  if (document.getElementById('arkv-pose-style')) return;
  const css = [
    '#arkv-pose-mask{position:fixed;inset:0;z-index:99999;background:rgba(0,0,0,.78);',
    'display:flex;align-items:center;justify-content:center;backdrop-filter:blur(2px)}',
    '#arkv-pose-mask.arkv-pose-off{display:none}',
    '#arkv-pose-panel{width:min(1180px,94vw);height:min(880px,92vh);display:flex;flex-direction:column;',
    'background:#14181f;border:1px solid #2b323d;border-radius:14px;overflow:hidden;',
    'box-shadow:0 24px 80px rgba(0,0,0,.6);color:#dfe4ec;font-size:13px}',
    '.arkv-pose-head{display:flex;align-items:center;gap:10px;padding:12px 16px;',
    'border-bottom:1px solid #242b35;background:#181d25}',
    '.arkv-pose-head b{font-size:14px;color:#f0f3f8}',
    '.arkv-pose-head .arkv-pose-sp{flex:1}',
    '.arkv-pose-body{flex:1;display:flex;min-height:0}',
    '.arkv-pose-side{width:248px;padding:12px;border-right:1px solid #242b35;overflow-y:auto}',
    '.arkv-pose-side.right{border-right:0;border-left:1px solid #242b35}',
    '.arkv-pose-stage{flex:1;display:flex;align-items:center;justify-content:center;',
    'background:#0d1015;min-width:0;padding:10px}',
    '.arkv-pose-stage canvas{max-width:100%;max-height:100%;border-radius:8px;',
    'box-shadow:0 8px 28px rgba(0,0,0,.5);cursor:grab}',
    '.arkv-pose-stage canvas:active{cursor:grabbing}',
    '.arkv-pose-lab{font-size:11px;letter-spacing:.06em;color:#8b95a6;margin:14px 0 6px}',
    '.arkv-pose-lab:first-child{margin-top:0}',
    '.arkv-pose-btn{display:block;width:100%;margin:0 0 6px;padding:7px 10px;border-radius:7px;',
    'border:1px solid #2e3541;background:#1b212a;color:#cfd6e2;cursor:pointer;text-align:left}',
    '.arkv-pose-btn:hover{background:#232b36;border-color:#3b4553}',
    '.arkv-pose-btn.on{background:#1f3a5c;border-color:#3f6fa8;color:#cfe4ff}',
    '.arkv-pose-foot{display:flex;gap:10px;justify-content:flex-end;padding:12px 16px;',
    'border-top:1px solid #242b35;background:#181d25}',
    '.arkv-pose-act{padding:8px 20px;border-radius:8px;border:1px solid #2e3541;',
    'background:#1b212a;color:#cfd6e2;cursor:pointer}',
    '.arkv-pose-act.primary{background:#2f6fd0;border-color:#3f83e8;color:#fff;font-weight:600}',
    '.arkv-pose-act:disabled{opacity:.5;cursor:not-allowed}',
    '.arkv-pose-tip{font-size:11px;line-height:1.7;color:#8b95a6;padding:10px;',
    'background:rgba(120,170,255,.07);border:1px solid rgba(120,170,255,.2);border-radius:8px}',
    '.arkv-pose-msg{font-size:12px;color:#9fb4cc;min-height:18px}',
    '.arkv-pose-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:4px}',
    '.arkv-pose-card{padding:0;border:1px solid #2e3541;border-radius:7px;overflow:hidden;',
    'background:#1b212a;cursor:pointer;display:block;width:100%;line-height:0}',
    '.arkv-pose-card:hover{border-color:#3b4553}',
    '.arkv-pose-card.on{border-color:#3f83e8;box-shadow:0 0 0 1px #3f83e8 inset}',
    '.arkv-pose-card img{width:100%;aspect-ratio:3/4;object-fit:cover;display:block}',
    '.arkv-pose-card em{display:block;font-size:10px;font-style:normal;line-height:1.5;',
    'padding:3px 2px;text-align:center;color:#9aa5b6;font-family:inherit}',
  ].join('');
  const style = el('style');
  style.id = 'arkv-pose-style';
  style.textContent = css;
  document.head.appendChild(style);
}

function buildShell() {
  injectStyle();

  const mask = el('div');
  mask.id = 'arkv-pose-mask';
  mask.className = 'arkv-pose-off';

  const panel = el('div');
  panel.id = 'arkv-pose-panel';

  // head
  const head = el('div', 'arkv-pose-head');
  head.appendChild(el('b', null, 'Pose Studio · 3D 白模'));
  head.appendChild(el('div', 'arkv-pose-sp'));
  const closeBtn = el('button', 'arkv-pose-act', '关闭');
  head.appendChild(closeBtn);

  // body
  const body = el('div', 'arkv-pose-body');

  const left = el('div', 'arkv-pose-side');
  left.appendChild(el('div', 'arkv-pose-lab', '渲染样式'));
  const styleWrap = el('div');
  const styleButtons = [];
  RENDER_STYLES.forEach(([key, label], index) => {
    const btn = el('button', 'arkv-pose-btn' + (index === 0 ? ' on' : ''), label);
    btn.dataset.style = key;
    styleWrap.appendChild(btn);
    styleButtons.push(btn);
  });
  left.appendChild(styleWrap);

  left.appendChild(el('div', 'arkv-pose-lab', '视角'));
  const viewWrap = el('div');
  const viewButtons = [];
  VIEWS.forEach(([label], index) => {
    const btn = el('button', 'arkv-pose-btn' + (index === 0 ? ' on' : ''), label);
    btn.dataset.view = String(index);
    viewWrap.appendChild(btn);
    viewButtons.push(btn);
  });
  left.appendChild(viewWrap);

  const stage = el('div', 'arkv-pose-stage');
  const canvas = el('canvas');
  canvas.width = 768;
  canvas.height = 1024;
  stage.appendChild(canvas);

  const right = el('div', 'arkv-pose-side right');
  right.appendChild(el('div', 'arkv-pose-lab', '内置姿势'));
  const poseWrap = el('div', 'arkv-pose-grid');
  right.appendChild(poseWrap);

  right.appendChild(el('div', 'arkv-pose-lab', '导出尺寸'));
  const sizeWrap = el('div');
  const sizeButtons = [];
  SIZES.forEach(([w, h], index) => {
    const btn = el('button', 'arkv-pose-btn' + (index === 0 ? ' on' : ''), w + ' × ' + h);
    btn.dataset.w = String(w);
    btn.dataset.h = String(h);
    sizeWrap.appendChild(btn);
    sizeButtons.push(btn);
  });
  right.appendChild(sizeWrap);

  right.appendChild(el('div', 'arkv-pose-lab', '提示'));
  right.appendChild(el('div', 'arkv-pose-tip',
    '左键拖关节摆姿势 · 右键拖旋转视角 · 滚轮缩放。白模不含发型、发色和服装，' +
    '送进姿势槽不会把参考图的人物特征带进画面。'));

  body.appendChild(left);
  body.appendChild(stage);
  body.appendChild(right);

  // foot
  const foot = el('div', 'arkv-pose-foot');
  const msg = el('div', 'arkv-pose-msg', '');
  foot.appendChild(msg);
  const cancel = el('button', 'arkv-pose-act', '取消');
  const confirm = el('button', 'arkv-pose-act primary', '确认 → 填入姿势槽');
  foot.appendChild(cancel);
  foot.appendChild(confirm);

  panel.appendChild(head);
  panel.appendChild(body);
  panel.appendChild(foot);
  mask.appendChild(panel);
  document.body.appendChild(mask);

  return { mask, canvas, msg, confirm, styleButtons, viewButtons, sizeButtons, poseWrap, closeBtn, cancel };
}

function setActive(buttons, target) {
  buttons.forEach((b) => b.classList.toggle('on', b === target));
}

function ensureLights(viewer) {
  if (viewer.__arkvLights || !viewer.scene) return;
  const T = viewer.THREE;
  const key = new T.DirectionalLight(0xffffff, 1.55);
  key.position.set(3, 9, 12);
  const fill = new T.DirectionalLight(0xffffff, 0.55);
  fill.position.set(-7, 4, -6);
  const rim = new T.DirectionalLight(0xffffff, 0.35);
  rim.position.set(0, 6, -12);
  viewer.scene.add(key, fill, rim);
  const amb = viewer.scene.children.find((o) => o.isAmbientLight);
  if (amb) amb.intensity = 0.55;
  viewer.__arkvLights = true;
}

function applyClay(viewer) {
  if (!viewer || !viewer.skinnedMesh) return;
  const mat = viewer.skinnedMesh.material;
  if (mat && mat.color) {
    mat.color.setHex(0xbfbfbf);
    mat.needsUpdate = true;
  }
  viewer.setRenderStyle('clay');
}

export async function openPoseStudio() {
  // 同一页面可能因模块被重复 import 而残留旧窗口，先清掉再建
  document.querySelectorAll('#arkv-pose-mask').forEach((node) => node.remove());
  if (!ui || !ui.mask || !ui.mask.isConnected) ui = buildShell();

  ui.mask.classList.remove('arkv-pose-off');
  ui.msg.textContent = '正在加载 3D 引擎…';

  let viewer = ui.viewer;
  const opts = {
    showSkeletonHelper: true,
    showCaptureFrame: false,
    showReferenceImage: false,
    orbitEnabled: true,
    ikEnabled: true,
    skinMode: 'flat_color',
    enableTextureSkinning: false,
    transparentBackground: false,
  };

  if (!viewer) {
    try {
      const mod = await loadCore();
      viewer = new mod.PoseViewerCore(ui.canvas, opts);
      await viewer.init();
      ui.viewer = viewer;
      window.__arkvPoseViewer = viewer;  // 供控制台/自动化排查
      ui.msg.textContent = '正在加载人偶…';
      const charData = await loadCharacter(viewer);
      console.info('[arkv-pose] character loaded', charData.vertices.length / 3, 'verts');
      ensureLights(viewer);
      applyClay(viewer);
      ui.msg.textContent = '';
    } catch (err) {
      console.error('[arkv-pose] init failed', err);
      ui.msg.textContent = '3D 引擎加载失败：' + (err && err.message ? err.message : err);
      return;
    }
  }

  // 内置姿势库（首次打开时构建一次）
  if (!ui.poseCards) {
    ui.poseCards = [];
    try {
      const idx = await loadPoseIndex();
      const items = Array.isArray(idx) ? idx : (idx.items || []);
      items.forEach((item) => {
        const card = el('button', 'arkv-pose-card');
        card.type = 'button';
        const img = el('img');
        img.src = POSE_ROOT + item.thumb;
        img.alt = item.name || item.id;
        img.loading = 'lazy';
        card.appendChild(img);
        card.appendChild(el('em', null, item.name || item.id));
        card.onclick = async () => {
          if (!ui.viewer) return;
          try {
            await applyPose(ui.viewer, item);
            setActive(ui.poseCards, card);
            ui.msg.textContent = '姿势：' + (item.name || item.id);
          } catch (err) {
            console.error('[arkv-pose] pose failed', err);
            ui.msg.textContent = '姿势加载失败：' + (err && err.message ? err.message : err);
          }
        };
        ui.poseCards.push(card);
        ui.poseWrap.appendChild(card);
      });
    } catch (err) {
      console.warn('[arkv-pose] pose index failed', err);
      ui.msg.textContent = '姿势库加载失败：' + (err && err.message ? err.message : err);
    }
  }

  // 记录当前选择
  const current = { style: 'clay', view: 0, w: 768, h: 1024 };

  ui.styleButtons.forEach((btn) => {
    btn.onclick = () => {
      current.style = btn.dataset.style;
      setActive(ui.styleButtons, btn);
      if (ui.viewer) ui.viewer.setRenderStyle(current.style);
    };
  });

  ui.viewButtons.forEach((btn) => {
    btn.onclick = () => {
      current.view = Number(btn.dataset.view);
      setActive(ui.viewButtons, btn);
    };
  });

  ui.sizeButtons.forEach((btn) => {
    btn.onclick = () => {
      current.w = Number(btn.dataset.w);
      current.h = Number(btn.dataset.h);
      setActive(ui.sizeButtons, btn);
    };
  });

  const close = () => {
    ui.mask.classList.add('arkv-pose-off');
  };

  ui.closeBtn.onclick = close;
  ui.cancel.onclick = close;

  ui.confirm.onclick = async () => {
    if (!ui.viewer || ui.confirm.disabled) return;
    ui.confirm.disabled = true;
    ui.msg.textContent = '正在导出白模…';
    try {
      ensureLights(ui.viewer);
      applyClay(ui.viewer);
      const [, yaw, pitch] = VIEWS[current.view];
      // 按包围盒算一个贴合构图，避免人偶只占画面中间一小块
      let fit = null;
      try {
        fit = ui.viewer.computeModelFitZoom(current.w, current.h, 0, 0, yaw, pitch);
      } catch (e) {
        fit = null;
      }
      const zoom = fit && Number.isFinite(fit.zoom) ? Math.max(0.4, Math.min(2.2, fit.zoom)) : 1.0;
      const ox = fit && Number.isFinite(fit.offset_x) ? fit.offset_x : 0;
      const oy = fit && Number.isFinite(fit.offset_y) ? fit.offset_y : 0;
      const dataUrl = ui.viewer.capture(current.w, current.h, zoom, [255, 255, 255], ox, oy, yaw, pitch, 1.0);
      if (!dataUrl) throw new Error('渲染结果为空');
      const resp = await fetch('/arkv/pose/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataUrl, slot: 'pose', width: current.w, height: current.h, style: current.style }),
      });
      const data = await resp.json();
      if (!data || !data.ok) throw new Error((data && data.error) || '保存失败');
      ui.msg.textContent = '已导出：' + data.name;

      // 触发 Gradio 侧的「填入姿势槽」：那是个隐藏 Button，点它才会走 _apply_pose
      const bridge = document.getElementById('arkv_apply_pose');
      const trigger = bridge && (bridge.querySelector('button') || bridge);
      if (trigger) trigger.click();
      else console.warn('[arkv-pose] 没找到 #arkv_apply_pose，图不会自动回填');
      setTimeout(close, 400);
    } catch (err) {
      console.error('[arkv-pose] export failed', err);
      ui.msg.textContent = '导出失败：' + (err && err.message ? err.message : err);
    } finally {
      ui.confirm.disabled = false;
    }
  };
}