/* Anima 角色配方 · 姿势槽来源提示
 *
 * 姿势槽里放外部图片（真人照 / 动漫图）时，人物特征会跟着姿势一起被带进画面。
 * 这里在姿势槽下面显示一条提示，给一个「换成白模姿势」的按钮，点了直接开 Pose Studio。
 *
 * 判定方式：Pose Studio 导出回填时会先设 window.__arkvFromStudioUntil，
 * 在这段时间内换上的图记为「插件来源」；其余变化一律当外部图处理。
 */
(function () {
  if (window.__arkvPoseHintRan) return;
  window.__arkvPoseHintRan = true;

  var HOST_ID = "arkv_pose_image";
  var HINT_ID = "arkv_pose_hint";

  var lastSrc = null;
  var studioSrc = null;
  var dismissedSrc = null;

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
        if (window.arkvOpenPoseStudio) window.arkvOpenPoseStudio();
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

  function tick() {
    var host = document.getElementById(HOST_ID);
    if (!host) return;
    var img = host.querySelector("img");
    var src = img ? (img.currentSrc || img.getAttribute("src") || "") : "";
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
    if (src === studioSrc || src === dismissedSrc) {
      hide();
      return;
    }
    show();
  }

  setInterval(tick, 700);
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", tick, { once: true });
  } else {
    tick();
  }
})();