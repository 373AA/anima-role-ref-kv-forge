/**
 * Forge Neo 适配层
 *
 * 原版 VNCCS Pose Studio 是 ComfyUI 扩展，顶部要 import scripts/app.js 和 scripts/api.js。
 * 这里提供同名导出，把 ComfyUI 那套薄薄地顶替掉：
 *   app.registerExtension  → 只把配置存下来（节点生命周期钩子在 Forge 里没有对应物）
 *   app.graph              → 空图，节点相关分支会自然走不到
 *   api.fetchApi           → 把 /vnccs/... 转到本插件的 /arkv/... 路由
 *   api.addEventListener   → 空实现（Forge 侧靠轮询/直接调用驱动）
 */

const PREFIX_FROM = '/vnccs/';
const PREFIX_TO = '/arkv/';

export const app = {
  graph: {
    _nodes: [],
    getNodeById() {
      return null;
    },
    beforeChange() {},
    afterChange() {},
  },
  registerExtension(config) {
    window.__arkvPoseStudioExtension = config;
    return config;
  },
  registerNodes() {},
  ui: { settings: { addSetting() {} } },
};

export const api = {
  fetchApi(path, options) {
    let url = String(path || '');
    if (url.startsWith(PREFIX_FROM)) {
      url = PREFIX_TO + url.slice(PREFIX_FROM.length);
    }
    return fetch(url, options);
  },
  addEventListener() {},
  removeEventListener() {},
  apiURL(path) {
    const url = String(path || '');
    return url.startsWith(PREFIX_FROM) ? PREFIX_TO + url.slice(PREFIX_FROM.length) : url;
  },
};

// 原版界面里有大量直接 fetch('/vnccs/...') 的调用，并不经过 api.fetchApi。
// 这里在全局 fetch 上做一次前缀改写，姿势库那一整套接口就都能落到 /arkv/ 路由。
if (typeof window !== 'undefined' && !window.__arkvFetchPatched) {
  window.__arkvFetchPatched = true;
  const originalFetch = window.fetch.bind(window);
  window.fetch = function arkvFetch(input, init) {
    try {
      if (typeof input === 'string' && input.startsWith(PREFIX_FROM)) {
        input = PREFIX_TO + input.slice(PREFIX_FROM.length);
      } else if (input && typeof input.url === 'string' && input.url.indexOf(PREFIX_FROM) !== -1) {
        input = new Request(input.url.replace(PREFIX_FROM, PREFIX_TO), input);
      }
    } catch (err) {
      /* 改写失败就按原样发出去 */
    }
    return originalFetch(input, init);
  };
}

export default { app, api };