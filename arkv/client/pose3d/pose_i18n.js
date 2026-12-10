/**
 * Pose Studio 中文层
 *
 * 不改原版 vnccs_pose_studio.js（保持和上游一致），在渲染出来的 DOM 上做中英替换：
 *   - DICT     英文 → 中文词条表（措辞沿用 SimpAI 官方中文版的译法）
 *   - PATTERNS 带序号的动态文本，如 Pose 1 / Light 2
 *   - WeakMap  记录每个文本节点的英文原文，切回英文时原样还原
 *   - MutationObserver 覆盖懒渲染的弹窗、姿势库、提示条
 *
 * 已确认原版没有用 textContent 反读做状态判断，所以替换文本不会影响功能。
 */

const STORAGE_KEY = 'arkv_pose_lang';

const DICT = {
  // ── 分区标题 ──
  'Mesh Parameters': '网格参数',
  'Mesh Proportions': '网格比例',
  'Gender Settings': '性别设置',
  'Model Rotation': '模型旋转',
  'Camera': '相机',
  'Camera Angle': '相机角度',
  'Export Settings': '导出设置',
  'Hand Control': '手部控制',
  'Lighting': '灯光',
  'Scene Lights': '场景灯光',
  'Prompt': '提示词',
  'Prompt Template': '提示词模板',
  'Prompt Templates': '提示词模板',
  'Interface': '界面',
  'Skin': '皮肤',
  'Debug': '调试',
  'Output Mode': '输出模式',
  'Background': '背景',
  'Pose Library Gallery': '姿势库',
  'Pose Library': '姿势库',

  // ── 角色基础参数 ──
  'Gender': '性别',
  'Male': '男性',
  'Female': '女性',
  'Age': '年龄',
  'Weight': '体重',
  'Muscle': '肌肉',
  'Height': '身高',
  'Head Size': '头部大小',
  'Arm Size': '手臂大小',
  'Hand Size': '手部大小',
  'Spine Length': '脊柱长度',
  'Left Upper Arm Length': '左上臂长度',
  'Right Upper Arm Length': '右上臂长度',
  'Left Forearm Length': '左前臂长度',
  'Right Forearm Length': '右前臂长度',
  'Left Thigh Length': '左大腿长度',
  'Right Thigh Length': '右大腿长度',
  'Left Shin Length': '左小腿长度',
  'Right Shin Length': '右小腿长度',
  'Breast Size': '胸部大小',
  'Firmness': '紧实度',
  'Length': '长度',
  'Girth': '围度',
  'Testicles': '睾丸',

  // ── 相机 ──
  'Width': '宽度',
  'Zoom': '缩放',
  'Re-center': '重新居中',
  'Sync Zoom to All Tabs': '同步缩放到所有标签',
  'Yaw': '偏航',
  'Pitch': '俯仰',
  'Snap viewport camera to output camera': '视口相机对齐输出相机',

  // ── 输出 / 工具栏 ──
  'List': '列表',
  'Grid': '网格',
  'Grid Columns': '网格列数',
  'Undo': '撤销',
  'Redo': '重做',
  'Reset': '重置',
  'Preview': '预览',
  'Copy': '复制',
  'Paste': '粘贴',
  'Export': '导出',
  'Import': '导入',
  'Load or Remove Background Image': '载入或移除背景图',
  'Settings (Debug)': '设置（调试）',
  'Scroll tabs left': '向左滚动标签',
  'Scroll tabs right': '向右滚动标签',

  // ── 手部 ──
  'Spread': '张开',
  'Grasp': '握拳',
  'Thumb': '拇指',
  'Index': '食指',
  'Middle': '中指',
  'Ring': '无名指',
  'Pinky': '小指',
  'Reset Hand Sliders': '重置手部滑块',

  // ── 灯光 ──
  'KEEP ORIGINAL LIGHTING': '保留原有灯光',
  'Ambient': '环境光',
  'Directional': '平行光',
  'Point': '点光',
  'Int': '强度',
  'Y-HGT': 'Y 轴高度',
  '+ Add Light Source': '+ 添加光源',
  'Add Light Source': '添加光源',
  'Remove Light': '移除灯光',

  // ── 导出弹窗 ──
  'Export Pose Data': '导出姿势数据',
  'Current Pose Only': '仅当前姿势',
  'All Poses (Set)': '全部姿势（整套）',
  'Cancel': '取消',
  'Save': '保存',
  'OK': '确定',
  'Confirm': '确认',
  'Close': '关闭',
  'Filename (optional)': '文件名（可选）',

  // ── 姿势库 ──
  'Save Current Pose': '保存当前姿势',
  'Save to Library': '保存到姿势库',
  'Include preview image': '包含预览图',
  'Select a pose to preview and edit it.': '选择一个姿势以预览和编辑。',
  'Search poses and tags...': '搜索姿势和标签…',
  'Pose name...': '姿势名称…',
  'Category...': '分类…',
  'Tags, comma separated...': '标签，用逗号分隔…',
  'Pose prompt...': '姿势提示词…',
  'Pose name is required.': '请填写姿势名称。',
  'No poses': '暂无姿势',
  'Preview size': '预览尺寸',
  'Pose library settings': '姿势库设置',
  'Pose Library settings': '姿势库设置',
  'Repository settings': '仓库设置',
  'Repository id is required': '请填写仓库 ID',
  'Default repositories can be disabled, not deleted': '默认仓库只能禁用，无法删除',
  'Not linked': '未关联',
  'not published yet': '尚未发布',
  'Publishing local poses to Hugging Face...': '正在把本地姿势发布到 Hugging Face…',
  'Delete this saved pose?': '删除这个已保存的姿势？',
  'Delete': '删除',
  // 姿势库分类（姿势名本身保留原文）
  'All': '全部',
  'Fighting': '格斗',
  'Rest': '休息',
  'Standing': '站姿',
  'Add Pose': '添加姿势',
  'Back to Pose Manager': '返回姿势管理器',
  'VNCCS Pose Manager': '姿势管理器',
  'Enable': '启用',
  'Disable': '禁用',

  // ── 提示 / 状态 ──
  'Loading Model...': '正在加载模型…',
  'Working...': '处理中…',
  'Starting...': '启动中…',
  'Preparing image...': '正在准备图片…',
  'Downloading SAM 3D Body Models': '正在下载 SAM 3D Body 模型',
  'Pose viewer is not ready.': '姿势视图尚未就绪。',
  'Failed to save pose:': '保存姿势失败：',
  'Failed to load pose:': '加载姿势失败：',
  'Failed to delete pose:': '删除姿势失败：',
  'Failed to load library:': '加载姿势库失败：',
  'Failed to load pose file. Invalid JSON.': '加载姿势文件失败，JSON 无效。',
  'Error importing Mixamo FBX:': '导入 Mixamo FBX 出错：',
  'Error importing pose:': '导入姿势出错：',
  'Error importing SAM 3D Body image:': '导入 SAM 3D Body 图片出错：',
  'SAM Camera Applied': 'SAM 相机已应用',
  'SAM Camera (paused)': 'SAM 相机（已暂停）',
  'SAM 3D Body Import': 'SAM 3D Body 导入',
  'click to toggle': '点击切换',
  'Describe your scene/character details...': '描述你的场景或角色细节…',
  'Naked': '裸体',
  'Dummy White': '白模',
  'Marked': '带标记',
};

// 原版有 CSS 大写渲染，DOM 里可能是 HEIGHT / LIGHTING 这种全大写，做一层忽略大小写
const DICT_LOWER = Object.create(null);
Object.keys(DICT).forEach((key) => {
  DICT_LOWER[key.toLowerCase()] = DICT[key];
});

// 带序号 / 数值的动态文本，按顺序匹配
const PATTERNS = [
  [/^Open Pose\s+(\d+)$/i, (m) => '打开姿势 ' + m[1]],
  [/^Delete Pose\s+(\d+)$/i, (m) => '删除姿势 ' + m[1]],
  [/^Pose\s+(\d+)$/i, (m) => '姿势 ' + m[1]],
  [/^Light\s+(\d+)$/i, (m) => '灯光 ' + m[1]],
  [/^Reset to\s+(.+)$/i, (m) => '重置为 ' + m[1]],
];

const original = new WeakMap(); // TextNode -> 原始英文
const attrStore = new WeakMap(); // Element -> { placeholder: '...', title: '...' }

let currentLang = 'zh';
let rootEl = null;
let observer = null;
let timer = 0;
let button = null;

function splitPrefix(s) {
  const m = s.match(/^([^\p{L}\p{N}]*)([\s\S]*)$/u);
  return m ? { prefix: m[1], body: m[2] } : { prefix: '', body: s };
}

function lookup(body, el) {
  // Height / Width 在相机尺寸行里是"高度 / 宽度"，在角色参数里是"身高 / 宽度"
  if (el && el.closest && el.closest('.vnccs-ps-camera-dim-row')) {
    if (body === 'Height') return '高度';
    if (body === 'Width') return '宽度';
  }
  if (DICT[body]) return DICT[body];
  const lower = DICT_LOWER[body.toLowerCase()];
  if (lower) return lower;
  for (let i = 0; i < PATTERNS.length; i += 1) {
    const m = body.match(PATTERNS[i][0]);
    if (m) return PATTERNS[i][1](m);
  }
  return null;
}

/** 英文转中文；不需要翻或翻不了时返回 null */
function convert(raw, el) {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed || !/[A-Za-z]/.test(trimmed)) return null;
  const parts = splitPrefix(trimmed);
  if (!parts.body) return null;
  const zh = lookup(parts.body, el);
  return zh ? parts.prefix + zh : null;
}

function applyAttr(el, name, lang) {
  const raw = el.getAttribute(name);
  if (!raw || !raw.trim()) return;
  let store = attrStore.get(el);
  if (!store) {
    store = {};
    attrStore.set(el, store);
  }
  if (lang === 'zh') {
    const zh = convert(raw, el);
    if (!zh) return;
    if (!Object.prototype.hasOwnProperty.call(store, name)) store[name] = raw;
    if (el.getAttribute(name) !== zh) el.setAttribute(name, zh);
  } else if (Object.prototype.hasOwnProperty.call(store, name)) {
    if (el.getAttribute(name) !== store[name]) el.setAttribute(name, store[name]);
    delete store[name];
  }
}

function apply(lang) {
  if (!rootEl) return;

  const walker = document.createTreeWalker(rootEl, NodeFilter.SHOW_TEXT, null);
  const batch = [];
  let node = walker.nextNode();
  while (node) {
    batch.push(node);
    node = walker.nextNode();
  }

  for (let i = 0; i < batch.length; i += 1) {
    const n = batch[i];
    const el = n.parentElement;
    if (!el) continue;
    const tag = el.tagName;
    if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'TEXTAREA') continue;

    const raw = n.nodeValue;
    if (!raw || !raw.trim()) continue;

    if (lang === 'zh') {
      const zh = convert(raw, el);
      if (!zh) continue;
      if (!original.has(n)) original.set(n, raw);
      const lead = raw.match(/^\s*/)[0];
      const tail = raw.match(/\s*$/)[0];
      const next = lead + zh + tail;
      if (n.nodeValue !== next) n.nodeValue = next;
    } else if (original.has(n)) {
      const prev = original.get(n);
      if (n.nodeValue !== prev) n.nodeValue = prev;
      original.delete(n);
    }
  }

  rootEl.querySelectorAll('[placeholder],[title]').forEach((el) => {
    applyAttr(el, 'placeholder', lang);
    applyAttr(el, 'title', lang);
  });
}

function injectStyle() {
  if (document.getElementById('arkv-i18n-style')) return;
  const s = document.createElement('style');
  s.id = 'arkv-i18n-style';
  // 灯光卡里的标签容器原来只够放两三个字母，中文会被挤成竖排
  s.textContent = [
    '#arkv-pose-full .vnccs-ps-light-h-label,',
    '#arkv-pose-full .vnccs-ps-light-pos-label {',
    '  white-space: nowrap;',
    '  overflow: visible;',
    '}',
  ].join('\n');
  document.head.appendChild(s);
}

function schedule() {
  if (timer) return;
  timer = setTimeout(() => {
    timer = 0;
    apply(currentLang);
  }, 24);
}

function syncButton() {
  if (!button) return;
  button.textContent = currentLang === 'zh' ? 'EN' : '中';
  button.title = currentLang === 'zh' ? '切换到英文界面' : '切换到中文界面';
}

export function setPoseLang(lang) {
  currentLang = lang === 'en' ? 'en' : 'zh';
  try {
    localStorage.setItem(STORAGE_KEY, currentLang);
  } catch (err) {
    /* 隐私模式下写不进去，忽略 */
  }
  apply(currentLang);
  syncButton();
  return currentLang;
}

export function getPoseLang() {
  return currentLang;
}

function makeButton() {
  const b = document.createElement('button');
  b.type = 'button';
  b.id = 'arkv-lang-btn';
  b.style.cssText = [
    'position:fixed', 'right:34px', 'top:3px', 'z-index:100000',
    'width:26px', 'height:26px', 'border-radius:50%',
    'border:1px solid #4a4a5a', 'background:rgba(27,26,36,.92)', 'color:#e8e2f5',
    'font-size:11px', 'line-height:1', 'cursor:pointer', 'opacity:.85',
    'padding:0', 'display:flex', 'align-items:center', 'justify-content:center',
  ].join(';');
  b.onclick = () => setPoseLang(currentLang === 'zh' ? 'en' : 'zh');
  return b;
}

export function initPoseI18n(root) {
  // 上一个实例先清掉，避免 observer 和按钮堆积
  if (typeof window.__arkvPoseI18nCleanup === 'function' && window.__arkvPoseI18nCleanup !== destroyPoseI18n) {
    try {
      window.__arkvPoseI18nCleanup();
    } catch (err) {
      /* 旧实例已失效，忽略 */
    }
  }
  window.__arkvPoseI18nCleanup = destroyPoseI18n;

  rootEl = root || document.getElementById('arkv-pose-full');
  if (!rootEl) return null;

  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === 'en' || saved === 'zh') currentLang = saved;
  } catch (err) {
    /* 忽略 */
  }

  document.querySelectorAll('#arkv-lang-btn').forEach((n) => n.remove());
  button = makeButton();
  document.body.appendChild(button);
  syncButton();

  injectStyle();

  apply(currentLang);

  if (observer) observer.disconnect();
  observer = new MutationObserver(schedule);
  observer.observe(rootEl, { childList: true, subtree: true, characterData: true });

  return { setLang: setPoseLang, getLang: getPoseLang, refresh: () => apply(currentLang) };
}

export function destroyPoseI18n() {
  if (observer) {
    observer.disconnect();
    observer = null;
  }
  if (button && button.isConnected) button.remove();
  button = null;
  rootEl = null;
}