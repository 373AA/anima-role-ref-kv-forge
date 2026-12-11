/* Anima 参考三槽 · 姿势槽来源提示 + 自动进 3D
 *
 * 姿势槽里放外部图片（真人照 / 动漫图）时，人物特征会跟着姿势一起被带进画面。
 * 这里有两种行为，由姿势槽下方的「外部图片自动送进 3D 摆姿势」开关决定：
 *
 *   开：图片一进姿势槽，直接把这张图打开到 Pose Studio 并解析成人偶姿势，
 *       摆好后点「填入姿势槽」把白模图带回来。
 *   关：只显示一条提示，给个「改用白模姿势」按钮，点了才开。
 *
 * 判定方式：Pose Studio 导出回填时会先设 window.__arkvFromStudioUntil，
 * 在这段时间内换上的图记为「插件来源」；其余变化一律当外部图处理。
 * 图库选图会设 window.__arkvPoseFromGalleryUntil —— 用户已经选好姿势图了，
 * 不再自动弹窗，只保留提示条。
 */
(function () {
  if (window.__arkvPoseHintRan) return;
  window.__arkvPoseHintRan = true;

  var HOST_ID = "arkv_pose_image";
  var HINT_ID = "arkv_pose_hint";
  var AUTO_ID = "arkv_pose_auto3d";

  var lastSrc = null;
  var studioSrc = null;
  var dismissedSrc = null;
  var autoSrc = null;

  function hintEl() {
    return document.getElementById(HINT_ID);
  }

  function hide() {
    var el = hintEl();
    if (el && el.dataset.arkvShown === "1") {
      el.innerHTML = "";
      el.dataset.arkvShown = "0";
    }
  }

  function show() {
    var el = hintEl();
    if (!el || el.dataset.arkvShown === "1") return;
    el.dataset.arkvShown = "1";
    el.innerHTML =
      '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;' +
      "margin:2px 0 6px;padding:7px 10px;border-radius:8px;" +
      "background:rgba(120,170,255,.10);border:1px solid rgba(120,170,255,.28);" +
      'font-size:12px;line-height:1.5;color:#b9c6d8">' +
      '<span style="flex:1;min-width:180px">' +
      "这张姿势图来自外部：发型、发色、服装会跟着动作一起进画面。" +
      "</span>" +
      '<button type="button" data-arkv-hint-go style="padding:4px 12px;border-radius:6px;' +
      "border:1px solid #3f6fa8;background:#1f3a5c;color:#cfe4ff;cursor:pointer;font-size:12px\">" +
      "改用白模姿势</button>" +
      '<button type="button" data-arkv-hint-x title="这次不用" style="padding:2px 7px;border-radius:6px;' +
      "border:1px solid #3a4350;background:transparent;color:#8b95a6;cursor:pointer;font-size:12px\">" +
      "×</button>" +
      "</div>";

    var go = el.querySelector("[data-arkv-hint-go]");
    if (go) {
      go.onclick = function () {
        if (window.arkvOpenPoseStudio) window.arkvOpenPoseStudio({ image: lastSrc, autoImport: true });
        else alert("Pose Studio 还没加载，刷新页面再试");
      };
    }
    var close = el.querySelector("[data-arkv-hint-x]");
    if (close) {
      close.onclick = function () {
        dismissedSrc = lastSrc;
        hide();
      };
    }
  }

  /* 读开关：Gradio 的 Checkbox 结构在不同版本里不同，两种都认 */
  function autoEnabled() {
    var host = document.getElementById(AUTO_ID);
    if (!host) return true; // 组件还没渲染出来时按启用处理
    var box = host.querySelector('input[type="checkbox"]');
    if (box) return !!box.checked;
    var aria = host.querySelector('[aria-checked]');
    if (aria) return aria.getAttribute("aria-checked") === "true";
    return true;
  }

  function autoOpen(src) {
    if (!window.arkvOpenPoseStudio) {
      show();
      return;
    }
    if (window.__arkvAutoPoseBusy) return; // 防止同一次换图触发两遍
    window.__arkvAutoPoseBusy = true;
    setTimeout(function () {
      window.__arkvAutoPoseBusy = false;
    }, 1600);
    try {
      window.arkvOpenPoseStudio({ image: src, autoImport: true });
    } catch (err) {
      console.warn("[ARKV] 自动打开 Pose Studio 失败", err);
      window.__arkvAutoPoseBusy = false;
      show();
    }
  }

  function tick() {
    var host = document.getElementById(HOST_ID);
    if (!host) return;
    var img = host.querySelector("img");
    var src = img ? img.currentSrc || img.getAttribute("src") || "" : "";
    if (!src) {
      lastSrc = null;
      hide();
      return;
    }
    if (src === lastSrc) return;
    lastSrc = src;

    // 插件导出的图会以 pose_studio.png 这个名字进到 gradio 临时目录，
    // 折叠/展开面板会让 gradio 重建 img 节点，重新触发一次 src 变化，
    // 所以不能只靠时间窗，名字也要认。
    if (/pose_studio/i.test(src)) {
      studioSrc = src;
      hide();
      return;
    }

    if (Date.now() < (window.__arkvFromStudioUntil || 0)) {
      studioSrc = src;
      hide();
      return;
    }
    // 「切深度图 / 回原图」换上的图：既不算外部图，也不该自动送进 3D 解析
    if (Date.now() < (window.__arkvDepthSwapUntil || 0)) {
      studioSrc = src;
      hide();
      return;
    }
    if (src === studioSrc || src === dismissedSrc) {
      hide();
      return;
    }

    // blob: 是 gradio 的本地预览，等它换成真正的 /file= 地址再动，免得抓到已释放的 blob
    if (/^blob:/i.test(src)) {
      hide();
      return;
    }

    // 图库选来的：用户已经挑好姿势，只提示，不自动弹
    if (Date.now() < (window.__arkvPoseFromGalleryUntil || 0)) {
      show();
      return;
    }

    if (autoEnabled()) {
      if (src === autoSrc) {
        hide();
        return;
      }
      autoSrc = src;
      hide();
      autoOpen(src);
      return;
    }

    show();
  }

  /* 「切深度图 / 回原图」按钮：点击时开一个 30 秒静默窗，
   * 让随后换上的图不被当成外部图（不弹提示、不自动进 3D）。 */
  document.addEventListener(
    "click",
    function (e) {
      var t = e.target;
      if (t && t.closest && t.closest("#arkv_pose_depth_btn")) {
        window.__arkvDepthSwapUntil = Date.now() + 30000;
      }
    },
    true
  );

  setInterval(tick, 700);
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", tick, { once: true });
  } else {
    tick();
  }
})();