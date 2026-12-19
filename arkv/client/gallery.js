/* Anima 参考三槽 · 图库选图器
 *
 * 对齐 ai-pose-gallery-zh Web Studio 的选图流程：
 *   三库切换（姿势 / 服装 / 人像）→ 白模·深度双视图 → 分类筛选 → 中文搜索 → 点选回填槽位
 *
 * 与 Gradio 的桥接：
 *   选中后 POST /arkv/gallery/select 让后端记住槽位，再点一下隐藏的 apply 按钮，
 *   由 Python 回调把素材读成图片回填到 Image 组件。
 */
(function () {
  // 版本标记：改完刷新页面，可在控制台确认当前跑的是哪一份
  window.__arkvClientBuild = "arkv-gallery@2026-12-10";
  if (window.__arkvGalleryLoaded) return;
  window.__arkvGalleryLoaded = true;

  var API = "/arkv/gallery";
  var KIND_BY_SLOT = { role: "portrait", pose: "pose", costume: "costume" };
  var SLOT_LABEL = { role: "人像槽", pose: "姿势槽", costume: "服装槽" };
  var APPLY_ID = { role: "arkv_apply_role", pose: "arkv_apply_pose", costume: "arkv_apply_costume" };
  var KIND_LABEL = { pose: "姿势", costume: "服装", portrait: "人像" };
  var FACET_LABEL = { series: "体系", cat: "分类", extra: "细分" };

  var S = {
    slot: "pose",
    kind: "pose",
    view: "model",
    series: "",
    cat: "",
    extra: "",
    q: "",
    offset: 0,
    limit: 60,
    total: 0,
    loading: false,
    meta: null,
    root: null,
  };

  var el = {};

  function h(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function injectStyle() {
    if (document.getElementById("arkv-style")) return;
    var css = document.createElement("style");
    css.id = "arkv-style";
    css.textContent = [
      ".arkv-hidden{display:none !important}",
      "#arkv-mask{position:fixed;inset:0;z-index:99999;background:rgba(8,10,16,.82);backdrop-filter:blur(6px);display:flex;align-items:center;justify-content:center;font-family:inherit}",
      "#arkv-mask.arkv-off{display:none}",
      ".arkv-panel{width:min(1400px,94vw);height:min(880px,92vh);display:flex;flex-direction:column;background:#15171d;border:1px solid #2c3040;border-radius:14px;box-shadow:0 24px 80px rgba(0,0,0,.6);overflow:hidden;color:#e6e8ef}",
      ".arkv-head{display:flex;align-items:center;gap:10px;padding:12px 16px;border-bottom:1px solid #262a36;flex-wrap:wrap}",
      ".arkv-title{font-size:15px;font-weight:600;letter-spacing:.3px}",
      ".arkv-tabs{display:flex;gap:6px;margin-left:8px}",
      ".arkv-tab{padding:5px 14px;border-radius:999px;border:1px solid #333a4a;background:#1b1e27;color:#aeb4c4;cursor:pointer;font-size:13px}",
      ".arkv-tab.arkv-on{background:#3b6cf6;border-color:#3b6cf6;color:#fff}",
      ".arkv-view{margin-left:auto;display:flex;align-items:center;gap:6px;font-size:12px;color:#9aa1b3}",
      ".arkv-view select,.arkv-filters select,.arkv-search input{background:#1b1e27;border:1px solid #333a4a;color:#e6e8ef;border-radius:8px;padding:5px 8px;font-size:13px;outline:none}",
      ".arkv-filters{display:flex;gap:8px;padding:10px 16px;border-bottom:1px solid #22252f;flex-wrap:wrap;align-items:center}",
      ".arkv-filters select{min-width:130px;max-width:230px}",
      ".arkv-search{flex:1;min-width:180px;display:flex}",
      ".arkv-search input{width:100%}",
      ".arkv-count{font-size:12px;color:#8b93a6;white-space:nowrap}",
      ".arkv-grid{flex:1;min-height:0;overflow-y:auto;padding:12px 16px 20px;display:grid;grid-template-columns:repeat(auto-fill,minmax(clamp(118px,10.5vw,178px),1fr));grid-auto-rows:max-content;gap:12px;align-content:start;align-items:start}",
      ".arkv-card{background:#1b1e27;border:1px solid #2a2f3d;border-radius:10px;overflow:hidden;cursor:pointer;transition:transform .12s,border-color .12s;display:flex;flex-direction:column;min-height:0}",
      ".arkv-card:hover{transform:translateY(-2px);border-color:#3b6cf6}",
      ".arkv-card img{width:100%;height:auto;aspect-ratio:3/4;object-fit:contain;flex:0 0 auto;background:#0f1116;display:block}",
      ".arkv-cap{padding:5px 7px;font-size:11px;line-height:1.35;color:#c3c9d8;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}",
      ".arkv-cap b{display:block;color:#8f97aa;font-weight:400;font-size:10px}",
      ".arkv-empty{padding:40px;text-align:center;color:#8b93a6;font-size:13px;grid-column:1/-1}",
      ".arkv-foot{display:flex;align-items:center;gap:10px;padding:10px 16px;border-top:1px solid #262a36;font-size:12px;color:#8b93a6}",
      ".arkv-btn{padding:6px 14px;border-radius:8px;border:1px solid #333a4a;background:#1b1e27;color:#dfe3ee;cursor:pointer;font-size:12px}",
      ".arkv-btn:hover{border-color:#4d5568}",
      ".arkv-btn.arkv-primary{background:#3b6cf6;border-color:#3b6cf6;color:#fff}",
      ".arkv-spacer{flex:1}",
      ".arkv-toast{position:fixed;left:50%;bottom:56px;transform:translateX(-50%);background:#1f2430;border:1px solid #3a4256;color:#e6e8ef;padding:9px 18px;border-radius:10px;font-size:13px;z-index:100001;box-shadow:0 10px 30px rgba(0,0,0,.5)}",
      ".arkv-spin{display:inline-block;width:12px;height:12px;border:2px solid #4d5568;border-top-color:#3b6cf6;border-radius:50%;animation:arkv-r .7s linear infinite;vertical-align:-2px;margin-right:6px}",
      "@keyframes arkv-r{to{transform:rotate(360deg)}}",
      "@media (max-width:900px){.arkv-panel{width:97vw;height:94vh}.arkv-grid{grid-template-columns:repeat(auto-fill,minmax(104px,1fr));gap:8px;padding:10px}.arkv-filters{padding:8px 10px;gap:6px}.arkv-filters select{min-width:92px;font-size:12px}}",
      "@media (max-height:620px){.arkv-panel{height:96vh}.arkv-head{padding:8px 12px}.arkv-filters{padding:6px 12px}.arkv-card img{aspect-ratio:1/1}}",
      "@media (min-width:1700px){.arkv-panel{width:min(1600px,92vw)}}",
      ".arkv-tipbox{position:fixed;left:0;top:0;z-index:100003;max-width:460px;background:#252a37;border:1px solid #3f4759;color:#e8ebf3;padding:7px 11px;border-radius:9px;font-size:12px;line-height:1.55;pointer-events:none;opacity:0;transition:opacity .1s;box-shadow:0 8px 24px rgba(0,0,0,.55);white-space:pre-wrap;word-break:break-word}",
      ".arkv-tipbox.arkv-on{opacity:1}",
    ].join("\n");
    document.head.appendChild(css);
  }

  function toast(msg, ms) {
    var t = document.querySelector(".arkv-toast");
    if (t) t.remove();
    t = h("div", "arkv-toast", msg);
    document.body.appendChild(t);
    setTimeout(function () {
      t.remove();
    }, ms || 2200);
  }

  function tipEl() {
    var t = document.querySelector(".arkv-tipbox");
    if (!t) {
      t = h("div", "arkv-tipbox");
      document.body.appendChild(t);
      window.addEventListener("scroll", hideTip, true);
    }
    return t;
  }

  function showTip(text, ev) {
    var t = tipEl();
    t.textContent = text;
    t.style.left = "0px";
    t.style.top = "0px";
    t.classList.add("arkv-on");
    moveTip(ev);
  }

  function moveTip(ev) {
    var t = document.querySelector(".arkv-tipbox");
    if (!t || !t.classList.contains("arkv-on") || !ev) return;
    var pad = 14;
    var r = t.getBoundingClientRect();
    var x = ev.clientX + pad;
    var y = ev.clientY + pad;
    if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 8) y = ev.clientY - r.height - pad;
    if (x < 8) x = 8;
    if (y < 8) y = 8;
    t.style.left = x + "px";
    t.style.top = y + "px";
  }

  function hideTip() {
    var t = document.querySelector(".arkv-tipbox");
    if (t) t.classList.remove("arkv-on");
  }

  function tipText(item) {
    var meta = [item.series, item.cat, item.extra].filter(Boolean).join(" / ");
    var name = (item.code ? item.code + " · " : "") + (item.name || "");
    var lines = [];
    if (meta) lines.push("〔" + meta + "〕");
    if (name) lines.push(name);
    if (item.prompt) lines.push("关键词：" + item.prompt);
    lines.push("ID：" + item.id);
    return lines.join("\n");
  }

  function build() {
    if (el.mask) return;
    el.mask = h("div");
    el.mask.id = "arkv-mask";
    el.mask.className = "arkv-off";
    el.mask.addEventListener("click", function (ev) {
      if (ev.target === el.mask) close();
    });

    var panel = h("div", "arkv-panel");

    var head = h("div", "arkv-head");
    el.title = h("div", "arkv-title", "图库选图");
    head.appendChild(el.title);

    var tabs = h("div", "arkv-tabs");
    ["pose", "costume", "portrait"].forEach(function (kind) {
      var b = h("button", "arkv-tab", KIND_LABEL[kind]);
      b.dataset.kind = kind;
      b.onclick = function () {
        setKind(kind);
      };
      tabs.appendChild(b);
    });
    head.appendChild(tabs);

    var view = h("div", "arkv-view");
    view.appendChild(h("span", null, "视图"));
    el.viewSel = h("select");
    [
      ["model", "素体白模"],
      ["depth", "深度图 Depth"],
    ].forEach(function (pair) {
      var o = h("option", null, pair[1]);
      o.value = pair[0];
      el.viewSel.appendChild(o);
    });
    el.viewSel.onchange = function () {
      S.view = el.viewSel.value;
      reload();
    };
    view.appendChild(el.viewSel);
    head.appendChild(view);
    panel.appendChild(head);

    var filters = h("div", "arkv-filters");
    el.seriesSel = h("select");
    el.catSel = h("select");
    el.extraSel = h("select");
    [el.seriesSel, el.catSel, el.extraSel].forEach(function (sel, idx) {
      var key = ["series", "cat", "extra"][idx];
      sel.onchange = function () {
        S[key] = sel.value;
        if (key === "series") {
          S.cat = "";
          S.extra = "";
        }
        if (key === "cat") S.extra = "";
        fillFilters();
        reload();
      };
      filters.appendChild(sel);
    });

    var search = h("div", "arkv-search");
    el.q = h("input");
    el.q.type = "search";
    el.q.placeholder = "中文搜索：叉腰 / 弓步 / 女仆 / 短发 …";
    var timer = null;
    el.q.oninput = function () {
      clearTimeout(timer);
      timer = setTimeout(function () {
        S.q = el.q.value;
        reload();
      }, 280);
    };
    search.appendChild(el.q);
    filters.appendChild(search);

    el.count = h("div", "arkv-count", "");
    filters.appendChild(el.count);
    panel.appendChild(filters);

    el.grid = h("div", "arkv-grid");
    el.grid.addEventListener("scroll", function () {
      if (S.loading) return;
      if (el.grid.scrollTop + el.grid.clientHeight >= el.grid.scrollHeight - 320) {
        load(true);
      }
    });
    panel.appendChild(el.grid);

    var foot = h("div", "arkv-foot");
    el.status = h("div", null, "");
    foot.appendChild(el.status);
    foot.appendChild(h("div", "arkv-spacer"));
    el.pullBtn = h("button", "arkv-btn", "同步图库（git pull）");
    el.pullBtn.onclick = pull;
    foot.appendChild(el.pullBtn);
    var closeBtn = h("button", "arkv-btn arkv-primary", "关闭");
    closeBtn.onclick = close;
    foot.appendChild(closeBtn);
    panel.appendChild(foot);

    el.mask.appendChild(panel);
    document.body.appendChild(el.mask);
  }

  function setKind(kind) {
    S.kind = kind;
    S.series = "";
    S.cat = "";
    S.extra = "";
    el.viewSel.disabled = kind !== "pose";
    el.viewSel.parentElement.style.opacity = kind === "pose" ? "1" : ".45";
    Array.prototype.forEach.call(el.mask.querySelectorAll(".arkv-tab"), function (b) {
      b.classList.toggle("arkv-on", b.dataset.kind === kind);
    });
    fillFilters();
    reload();
  }

  function fillFilters() {
    var facets = (S.meta && S.meta.facets && S.meta.facets[S.kind]) || {};
    var pairs = [
      [el.seriesSel, "series", "全部体系"],
      [el.catSel, "cat", "全部分类"],
      [el.extraSel, "extra", "全部细分"],
    ];
    pairs.forEach(function (p) {
      var sel = p[0];
      var key = p[1];
      sel.innerHTML = "";
      var all = h("option", null, p[2]);
      all.value = "";
      sel.appendChild(all);
      (facets[key] || []).forEach(function (v) {
        var o = h("option", null, v);
        o.value = v;
        sel.appendChild(o);
      });
      sel.value = S[key] || "";
      sel.style.display = (facets[key] || []).length ? "" : "none";
    });
  }

  function reload() {
    S.offset = 0;
    S.total = 0;
    el.grid.innerHTML = "";
    load(false);
  }

  function load(append) {
    if (S.loading) return;
    S.loading = true;
    if (!append) {
      el.grid.innerHTML = "";
      var tip = h("div", "arkv-empty");
      tip.innerHTML = '<span class="arkv-spin"></span>加载中…';
      el.grid.appendChild(tip);
    }
    el.status.innerHTML = '<span class="arkv-spin"></span>读取索引';
    var qs = new URLSearchParams({
      kind: S.kind,
      series: S.series,
      cat: S.cat,
      extra: S.extra,
      q: S.q,
      view: S.view,
      offset: String(S.offset),
      limit: String(S.limit),
    });
    fetch(API + "/items?" + qs.toString())
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (data) {
        S.total = data.total;
        S.offset = data.offset + data.items.length;
        if (!append) el.grid.innerHTML = "";
        if (!data.items.length && !append) {
          var empty = h("div", "arkv-empty", S.q ? "没有匹配的素材，换个关键词试试" : "这个分类下没有素材");
          el.grid.appendChild(empty);
        }
        data.items.forEach(function (item) {
          el.grid.appendChild(card(item));
        });
        el.count.textContent = S.total + " 张";
        el.status.textContent =
          "已显示 " + Math.min(S.offset, S.total) + " / " + S.total + " 张" + (S.meta && S.meta.root ? "　镜像：" + S.meta.root : "");
        el.pullBtn.textContent = S.meta && S.meta.pulling ? "同步中…" : "同步图库（git pull）";
      })
      .catch(function (err) {
        el.grid.innerHTML = "";
        el.grid.appendChild(h("div", "arkv-empty", "加载失败：" + err.message));
        el.status.textContent = "";
      })
      .finally(function () {
        S.loading = false;
      });
  }

  function card(item) {
    var c = h("div", "arkv-card");
    var img = document.createElement("img");
    img.loading = "lazy";
    img.src = API + "/file?p=" + encodeURIComponent(item.thumb);
    img.onerror = function () {
      img.style.opacity = ".15";
    };
    c.appendChild(img);
    var cap = h("div", "arkv-cap");
    cap.appendChild(h("b", null, (item.code ? item.code + " · " : "") + (item.cat || item.series || "")));
    cap.appendChild(document.createTextNode(item.name || item.id));
    c.appendChild(cap);
    var fullTip = tipText(item);
    c.addEventListener("mouseenter", function (ev) {
      showTip(fullTip, ev);
    });
    c.addEventListener("mousemove", moveTip);
    c.addEventListener("mouseleave", hideTip);
    c.onclick = function () {
      pick(item);
    };
    return c;
  }

  function pick(item) {
    fetch(API + "/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ slot: S.slot, kind: S.kind, id: item.id, view: S.view }),
    })
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function () {
        var ok = clickApply(S.slot);
        toast(SLOT_LABEL[S.slot] + "已填入：" + item.name + (ok ? "" : "（请手动点「应用已选」）"));
        close();
      })
      .catch(function (err) {
        toast("选图失败：" + err.message, 3000);
      });
  }

  function clickApply(slot) {
    var id = APPLY_ID[slot];
    if (!id) return false;
    // 图库选来的姿势不再自动弹 3D（用户已经挑好姿势图了），给提示脚本一个时间窗
    if (slot === "pose") window.__arkvPoseFromGalleryUntil = Date.now() + 12000;
    var nodes = document.querySelectorAll("#" + id);
    var target = null;
    Array.prototype.forEach.call(nodes, function (n) {
      if (n.offsetParent !== null) target = n;
    });
    if (!target) target = nodes[0] || null;
    if (!target) return false;
    var btn = target.tagName === "BUTTON" ? target : target.querySelector("button");
    if (!btn) return false;
    btn.click();
    return true;
  }

  function pull() {
    el.pullBtn.disabled = true;
    fetch(API + "/gitpull", { method: "POST" })
      .then(function (r) {
        return r.json();
      })
      .then(function (data) {
        toast(data.started ? "已开始同步，稍后自动刷新" : "已有同步任务在进行", 2600);
        pollState(0);
      })
      .catch(function (err) {
        toast("同步失败：" + err.message, 3000);
        el.pullBtn.disabled = false;
      });
  }

  function pollState(tries) {
    fetch(API + "/state")
      .then(function (r) {
        return r.json();
      })
      .then(function (data) {
        el.status.textContent = data.pulling ? "同步中…" : "同步完成：" + (data.pull_log || "").split("\n").pop();
        if (data.pulling) {
          el.pullBtn.textContent = "同步中…";
          setTimeout(function () {
            pollState(tries + 1);
          }, 2000);
        } else {
          el.pullBtn.disabled = false;
          el.pullBtn.textContent = "同步图库（git pull）";
          return fetch(API + "/meta")
            .then(function (r) {
              return r.json();
            })
            .then(function (meta) {
              S.meta = meta;
              fillFilters();
              reload();
              toast("图库已更新：" + JSON.stringify(meta.counts), 3000);
            });
        }
      })
      .catch(function () {
        el.pullBtn.disabled = false;
      });
  }

  function open(slot) {
    injectStyle();
    build();
    S.slot = slot || "pose";
    S.view = "model";
    el.viewSel.value = "model";
    el.title.textContent = "图库选图 · " + (SLOT_LABEL[S.slot] || "");
    el.mask.classList.remove("arkv-off");
    el.pullBtn.disabled = false;

    if (S.meta && S.meta.ready) {
      setKind(S.slot === "role" ? "portrait" : S.slot === "costume" ? "costume" : "pose");
      return;
    }
    el.grid.innerHTML = "";
    el.grid.appendChild(h("div", "arkv-empty", "正在读取图库索引…"));
    fetch(API + "/meta")
      .then(function (r) {
        return r.json();
      })
      .then(function (meta) {
        S.meta = meta;
        if (!meta.ready) {
          el.grid.innerHTML = "";
          el.grid.appendChild(
            h("div", "arkv-empty", "图库未就绪：" + (meta.error || "镜像目录不存在") + "\n点右下角「同步图库」拉取。")
          );
          el.status.textContent = meta.error || "";
          return;
        }
        setKind(S.slot === "role" ? "portrait" : S.slot === "costume" ? "costume" : "pose");
      })
      .catch(function (err) {
        el.grid.innerHTML = "";
        el.grid.appendChild(h("div", "arkv-empty", "读取索引失败：" + err.message));
      });
  }

  function close() {
    hideTip();
    if (el.mask) el.mask.classList.add("arkv-off");
  }

  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") close();
  });

  window.arkvOpenGallery = open;
  window.arkvCloseGallery = close;
})();

/* 图槽工具栏（上传 / 摄像头 / 剪贴板）的悬停说明
 *
 * 这三个按钮由 Gradio 的 Image 组件渲染，只有英文 aria-label、没有可见提示；
 * 而且组件重渲染会重建节点，所以这里用定时重扫补 data-arkv-tip，再用一张深色小卡显示。
 * 之所以写在选图器文件里：javascript/ 下的 loader 带 mtime 版本号，改它要重启 Forge，
 * 而本文件是走 /arkv/gallery/client.js 路由（no-store）发出的，改完刷新页面即可生效。
 */
(function () {
  if (window.__arkvImgTipsLoaded) return;
  window.__arkvImgTipsLoaded = true;

  var TIPS = {
    "Upload file": "上传本地图片 · 也能直接把图拖进来",
    "Capture from camera": "调用摄像头拍一张",
    "Paste from clipboard": "粘贴剪贴板里的图 · Ctrl+V 也行",
    "上传文件": "上传本地图片 · 也能直接把图拖进来",
    "从摄像头拍摄": "调用摄像头拍一张",
    "从剪贴板粘贴": "粘贴剪贴板里的图 · Ctrl+V 也行"
  };

  var card = null;
  var current = null;
  var timer = 0;

  function ensureCard() {
    if (card && document.body.contains(card)) return card;
    card = document.createElement("div");
    card.id = "arkv-tipcard";
    card.style.cssText = [
      "position:fixed", "z-index:2147483000", "pointer-events:none",
      "max-width:260px", "padding:6px 10px", "border-radius:8px",
      "background:rgba(16,20,27,.96)", "border:1px solid rgba(120,170,255,.28)",
      "color:#cfd6e4", "font-size:12px", "line-height:1.5",
      "box-shadow:0 6px 18px rgba(0,0,0,.45)", "opacity:0",
      "transform:translateY(2px)", "transition:opacity .12s ease, transform .12s ease"
    ].join(";");
    document.body.appendChild(card);
    return card;
  }

  function show(target) {
    var text = target.getAttribute("data-arkv-tip");
    if (!text) return;
    var el = ensureCard();
    el.textContent = text;
    current = target;
    // 原生 title 会跟自定义卡叠在一起，先摘掉
    if (target.hasAttribute("title")) target.removeAttribute("title");
    var r = target.getBoundingClientRect();
    el.style.opacity = "0";
    el.style.left = "-9999px";
    el.style.top = "0px";
    var w = el.offsetWidth;
    var h = el.offsetHeight;
    var left = Math.min(Math.max(8, r.left + r.width / 2 - w / 2), window.innerWidth - w - 8);
    var top = r.top - h - 8;
    if (top < 8) top = Math.min(r.bottom + 8, window.innerHeight - h - 8);
    el.style.left = left + "px";
    el.style.top = top + "px";
    el.style.opacity = "1";
    el.style.transform = "translateY(0)";
  }

  function hide() {
    current = null;
    if (card) card.style.opacity = "0";
  }

  function scan() {
    var hosts = document.querySelectorAll(".arkv-slot");
    for (var i = 0; i < hosts.length; i++) {
      var btns = hosts[i].querySelectorAll("button");
      for (var j = 0; j < btns.length; j++) {
        var b = btns[j];
        if (b.getAttribute("data-arkv-tip")) continue;
        var key = (b.getAttribute("aria-label") || b.getAttribute("title") || "").trim();
        if (TIPS[key]) b.setAttribute("data-arkv-tip", TIPS[key]);
      }
    }
  }

  document.addEventListener(
    "mouseover",
    function (ev) {
      var t = ev.target;
      if (!t || !t.closest) return;
      var host = t.closest("[data-arkv-tip]");
      if (!host) {
        hide();
        return;
      }
      if (host === current) return;
      clearTimeout(timer);
      timer = setTimeout(function () {
        show(host);
      }, 120);
    },
    true
  );

  document.addEventListener(
    "mouseout",
    function (ev) {
      var t = ev.target;
      if (!t || !t.closest) return;
      var host = t.closest("[data-arkv-tip]");
      if (!host) return;
      if (ev.relatedTarget && host.contains(ev.relatedTarget)) return;
      clearTimeout(timer);
      hide();
    },
    true
  );

  window.addEventListener("scroll", hide, true);
  window.addEventListener("resize", hide);

  scan();
  setInterval(scan, 800);
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", scan, { once: true });
  }
})();

/* 参考图比例 → 出图宽度/高度
 *
 * 槽里放好图之后，把「宽度/高度」两个滑块的比值改成参考图的宽高比；
 * 面积保持不变（1344×640 ↔ 640×1344），这样显存/画质基本不跳。
 * 两个按钮：① 人像槽 / ② 姿势槽；勾上「自动同步」后换图就会跟着改。
 * 纯前端，不需要重启 Forge，改完刷新页面即可。
 */
(function () {
  if (window.__arkvFitLoaded) return;
  window.__arkvFitLoaded = true;
  window.__arkvFitBuild = "arkv-fit@2026-12-20";

  var STORE = "arkv.fitAspect.auto";
  var MIN = 512;   // 太小没意义，Forge 滑块下限 64，这里给个可用区间
  var MAX = 2048;  // Forge 宽高滑块上限
  var STEP = 8;    // 必须 8 的倍数
  var slots = [
    { name: "人像槽", rootId: "arkv_role_image", btnId: "arkv_fit_role", last: null },
    { name: "姿势槽", rootId: "arkv_pose_image", btnId: "arkv_fit_pose", last: null },
  ];

  function $(id) { return document.getElementById(id); }
  function visible(node) { return !!(node && node.offsetParent !== null); }

  function dims() {
    var pairs = [["txt2img_width", "txt2img_height"], ["img2img_width", "img2img_height"]];
    for (var i = 0; i < pairs.length; i++) {
      var a = $(pairs[i][0]), b = $(pairs[i][1]);
      if (a && b && visible(a) && visible(b)) return [a, b];
    }
    return null;
  }

  function num(root) {
    var inp = root.querySelector("input");
    var v = inp ? parseFloat(String(inp.value).replace(/[^\d.]/g, "")) : NaN;
    return isFinite(v) ? v : 0;
  }

  function store(root, v) {
    var inp = root.querySelector("input");
    if (!inp) return;
    var setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
    setter.call(inp, String(v));
    inp.dispatchEvent(new Event("input", { bubbles: true }));
    inp.dispatchEvent(new Event("change", { bubbles: true }));
  }

  function snap(v) {
    v = Math.round(v / STEP) * STEP;
    return Math.max(MIN, Math.min(MAX, v));
  }

  function sizeFor(w0, h0) {
    var pair = dims();
    if (!pair) return null;
    var curW = num(pair[0]) || 1024;
    var curH = num(pair[1]) || 1024;
    var area = curW * curH;
    var ratio = w0 / h0;
    var w = Math.sqrt(area * ratio);
    var h = w / ratio;
    // 先夹到可用区间，再按比例回推另一边，最后对齐 8
    if (h > MAX) { h = MAX; w = h * ratio; }
    if (w > MAX) { w = MAX; h = w / ratio; }
    if (w < MIN) { w = MIN; h = w / ratio; }
    if (h < MIN) { h = MIN; w = h * ratio; }
    return { w: snap(w), h: snap(h), pair: pair };
  }

  function srcOf(slot) {
    var root = $(slot.rootId);
    if (!root) return "";
    var imgs = root.querySelectorAll("img");
    for (var i = imgs.length - 1; i >= 0; i--) {
      var s = imgs[i].getAttribute("src") || "";
      if (!s) continue;
      if (s.indexOf("data:") === 0 || s.indexOf("blob:") === 0 ||
          s.indexOf("/file=") === 0 || s.indexOf("http") === 0) return s;
    }
    return "";
  }

  function toast(btn, text) {
    if (!btn) return;
    if (!btn.dataset.arkvLabel) btn.dataset.arkvLabel = btn.textContent;
    btn.textContent = text;
    clearTimeout(btn.__arkvT);
    btn.__arkvT = setTimeout(function () {
      btn.textContent = btn.dataset.arkvLabel;
    }, 1800);
  }

  function applySize(w0, h0, btn) {
    if (!(w0 > 0) || !(h0 > 0)) { toast(btn, "读不到尺寸"); return null; }
    var got = sizeFor(w0, h0);
    if (!got) { toast(btn, "找不到宽度/高度"); return null; }
    store(got.pair[0], got.w);
    store(got.pair[1], got.h);
    toast(btn, "✓ " + got.w + "×" + got.h);
    return { w: got.w, h: got.h };
  }

  // 给 3D 摆姿势面板用：按给定宽高比设置出图尺寸（面积不变），返回 {w,h}
  window.arkvFitToSize = function (w0, h0) {
    return applySize(Number(w0) || 0, Number(h0) || 0, null);
  };

  function apply(slot, src, btn) {
    if (!src) { toast(btn, "槽里还没图"); return false; }
    var probe = new Image();
    probe.onload = function () {
      applySize(probe.naturalWidth, probe.naturalHeight, btn);
    };
    probe.onerror = function () { toast(btn, "读不到图片尺寸"); };
    probe.src = src;
    return true;
  }

  function manual(slot) {
    apply(slot, srcOf(slot), $(slot.btnId));
  }

  function autoOn() {
    var box = $("arkv_fit_auto");
    if (!box) return false;
    var inp = box.querySelector("input[type=checkbox]");
    return !!(inp && inp.checked);
  }

  // 自动模式：巡检槽里的图片地址，变了就同步一次（手动按钮不受影响）
  function tick() {
    for (var i = 0; i < slots.length; i++) {
      var s = slots[i];
      var src = srcOf(s);
      if (src !== s.last) {
        var first = s.last === null;
        s.last = src;
        if (!first && src && autoOn()) apply(s, src, $(s.btnId));
      }
    }
  }

  document.addEventListener("click", function (ev) {
    var t = ev.target;
    if (!t || !t.closest) return;
    for (var i = 0; i < slots.length; i++) {
      if (t.closest("#" + slots[i].btnId)) { ev.preventDefault(); manual(slots[i]); return; }
    }
  }, true);

  // 勾选状态记在 localStorage，刷新后保持
  try {
    var saved = localStorage.getItem(STORE);
    if (saved !== null) {
      var box = $("arkv_fit_auto");
      var inp = box && box.querySelector("input[type=checkbox]");
      if (inp) {
        inp.checked = saved === "1";
        inp.dispatchEvent(new Event("change", { bubbles: true }));
      }
    }
  } catch (e) {}

  document.addEventListener("change", function (ev) {
    var t = ev.target;
    if (t && t.closest && t.closest("#arkv_fit_auto")) {
      try { localStorage.setItem(STORE, t.checked ? "1" : "0"); } catch (e) {}
    }
  }, true);

  tick();
  setInterval(tick, 700);
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", tick, { once: true });
  }
})();