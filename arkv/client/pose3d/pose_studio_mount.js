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

// 中文层：用动态 import 带时间戳，避免 ESM 复用旧模块实例
let i18n = null;

let widget = null;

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

  const container = w.container;
  container.style.width = '100%';
  container.style.height = '100%';

  mask.appendChild(container);
  mask.appendChild(applyBtn);
  mask.appendChild(close);
  document.body.appendChild(mask);

  if (i18n) i18n.initPoseI18n(mask);

  const ready = w.viewer && Array.isArray(w.viewer.bones) && w.viewer.bones.length > 0;
  if (!ready) {
    try {
      await w.loadModel();
    } catch (err) {
      console.error('[ARKV] Pose Studio 载入人偶失败', err);
    }
  }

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