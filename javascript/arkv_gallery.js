/* Anima 参考三槽 · 图库选图器 —— 引导层（loader）
 *
 * 这里只做一件事：把真正的实现从后端路由 /arkv/gallery/client.js 拉进来执行。
 *
 * 为什么要这样：
 *   Forge 给 javascript/ 下每个文件拼 `?<mtime>` 版本号，文件一改版本号就变，
 *   但页面不重启就还引用旧 URL，于是必须重启整个 Forge 才能看到改动。
 *   把实现搬到自己的路由（带 no-store），本文件几乎永远不用再动：
 *   改 arkv/client/gallery.js 之后，刷新页面即可生效，不用重启。
 *
 * 只有改这个 loader 本身或 Python 侧路由时，才需要重启 Forge。
 */
(function () {
  if (window.__arkvLoaderRan) return;
  window.__arkvLoaderRan = true;

  function inject() {
    var s = document.createElement("script");
    // 自带时间戳，双保险防缓存（后端也返回 no-store）
    s.src = "/arkv/gallery/client.js?t=" + Date.now();
    s.async = false;
    s.onerror = function () {
      console.warn("[ARKV] 选图器脚本加载失败：/arkv/gallery/client.js");
    };
    (document.head || document.documentElement).appendChild(s);

    // 姿势槽来源提示：外部图 → 建议改用白模
    var h = document.createElement("script");
    h.src = "/arkv/pose3d/pose_hint.js?t=" + Date.now();
    h.async = false;
    h.onerror = function () {
      console.warn("[ARKV] 姿势槽提示脚本加载失败");
    };
    (document.head || document.documentElement).appendChild(h);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", inject, { once: true });
  } else {
    inject();
  }

  /* Pose Studio（3D 白模）入口。
   * 用动态 import 加载 ES module，避免在普通 script 里写 import 语法。
   * 与选图器同理，加时间戳防缓存。
   * opts: { image: 图片地址, autoImport: 是否自动解析 } —— 姿势槽自动送图时用。 */
  window.arkvOpenPoseStudio = function (opts) {
    import("/arkv/pose3d/pose_studio_mount.js?t=" + Date.now())
      .then(function (mod) { return mod.openPoseStudio(opts || {}); })
      .catch(function (err) {
        console.error("[ARKV] Pose Studio 加载失败", err);
        alert("Pose Studio 加载失败：" + (err && err.message ? err.message : err));
      });
  };
})();