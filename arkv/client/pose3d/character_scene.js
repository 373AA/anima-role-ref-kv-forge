/**
 * 同场景多角色（清单第 4 项）
 *
 * 设计：编辑器里始终只放一个「当前角色」的可编辑骨架，其余角色由 core 的
 * passive character 机制克隆静态副本；切换角色时把当前骨架的状态存回角色记录，
 * 再把目标角色的体型（浏览器内 morph 解算）与姿势装回去。
 *
 * 每个角色独立持有：meshParams（体型）、poses（各标签页姿势）、transform（位置/缩放）、color。
 */

const STYLE_ID = "arkv-character-scene-style";

const STYLE = `
.arkv-cs-list { display: flex; flex-direction: column; gap: 4px; margin-bottom: 6px; }
.arkv-cs-row {
    display: flex; align-items: center; gap: 6px; padding: 5px 6px;
    border: 1px solid #3a3a4a; border-radius: 6px; background: #1b1a24;
    cursor: pointer; font-size: 12px; color: #cfc9dd;
}
.arkv-cs-row.active { border-color: #f06a95; background: rgba(240, 106, 149, .14); color: #fff; }
.arkv-cs-row.hidden-char { opacity: .45; }
.arkv-cs-swatch { width: 10px; height: 10px; border-radius: 50%; flex: none; border: 1px solid rgba(255,255,255,.35); }
.arkv-cs-name { flex: 1 1 auto; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.arkv-cs-tag { font-size: 10px; color: #f06a95; flex: none; }
.arkv-cs-mini {
    flex: none; width: 20px; height: 20px; line-height: 18px; text-align: center;
    border: 1px solid #4a4a5a; border-radius: 4px; background: #232230; color: #cfc9dd;
    font-size: 11px; cursor: pointer; padding: 0;
}
.arkv-cs-mini:hover { border-color: #f06a95; color: #fff; }
.arkv-cs-actions { display: flex; gap: 6px; margin-bottom: 6px; }
.arkv-cs-actions .vnccs-ps-btn { flex: 1 1 auto; }
.arkv-cs-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
.arkv-cs-field { display: flex; flex-direction: column; gap: 2px; }
.arkv-cs-field label { font-size: 10px; color: #9b93ad; }
.arkv-cs-field input {
    width: 100%; box-sizing: border-box; padding: 3px 5px; font-size: 11px;
    border: 1px solid #3a3a4a; border-radius: 4px; background: #14131c; color: #e8e2f5;
}
.arkv-cs-hint { font-size: 10px; color: #8a8298; line-height: 1.5; margin-top: 4px; }
`;

// 场景单位实测：体型高度约 14.3 单位，1 单位 ≈ 21 px（zoom 1.0 时）
const CLONE_OFFSET = 7;
const MAX_SPREAD_ZOOM = 0.35;

const deepClone = (value) => {
    if (value == null) return value;
    if (typeof structuredClone === "function") {
        try {
            return structuredClone(value);
        } catch (_err) {
            /* 含不可克隆对象时退回 JSON */
        }
    }
    return JSON.parse(JSON.stringify(value));
};

export class CharacterSceneManager {
    constructor(widget) {
        this.widget = widget;
        this.characters = [];
        this.activeId = null;
        this.seq = 0;
        this.listEl = null;
        this.transformInputs = null;
        this._switching = false;
        this._rebuilding = false;
    }

    get viewer() {
        return this.widget?.viewer || null;
    }

    get active() {
        return this.characters.find((character) => character.id === this.activeId) || this.characters[0] || null;
    }

    get ready() {
        const viewer = this.viewer;
        return !!(viewer && viewer.isInitialized?.());
    }

    // --- 状态存取 -------------------------------------------------------------

    createCharacter(overrides = {}) {
        this.seq += 1;
        return Object.assign({
            id: `char-${Date.now().toString(36)}-${this.seq}`,
            name: `角色 ${this.characters.length + 1}`,
            mesh: deepClone(this.widget.meshParams || {}),
            poses: deepClone(this.widget.poses || [{}]),
            transform: { x: 0, y: 0, z: 0, zoom: 1 },
            color: "#ffffff",
            visible: true,
        }, overrides);
    }

    /** 把编辑器里的当前状态写回当前角色记录 */
    captureActive() {
        const character = this.active;
        if (!character) return null;
        const viewer = this.viewer;
        if (viewer && this.widget.poses && this.widget.activeTab != null) {
            const pose = viewer.getPose?.();
            if (pose) this.widget.poses[this.widget.activeTab] = pose;
        }
        character.mesh = deepClone(this.widget.meshParams || {});
        character.poses = deepClone(this.widget.poses || [{}]);
        const appearance = viewer?.activeCharacterAppearance || {};
        character.color = appearance.color || character.color || "#ffffff";
        character.transform = Object.assign(
            { x: 0, y: 0, z: 0, zoom: 1 },
            appearance.transform || character.transform,
        );
        return character;
    }

    /** 只同步体型，避免拖动滑块时产生整份深拷贝开销 */
    syncActiveMesh() {
        const character = this.active;
        if (character) character.mesh = deepClone(this.widget.meshParams || {});
    }

    // --- 场景装配 -------------------------------------------------------------

    /** 首次挂上 viewer 时创建「角色 1」 */
    ensureFirstCharacter() {
        if (this.characters.length) {
            this.activeId = this.activeId || this.characters[0].id;
            return this.active;
        }
        const character = this.createCharacter({ name: "角色 1" });
        this.characters.push(character);
        this.activeId = character.id;
        return character;
    }

    applyTransformToActive(character) {
        const viewer = this.viewer;
        if (!viewer || !character) return;
        viewer.setActiveCharacterAppearance?.({
            color: character.color || "#ffffff",
            transform: character.transform,
        });
        this.syncTransformInputs();
    }

    /** 把某角色的体型装进编辑器骨架（浏览器内 morph，失败则回落后端） */
    async applyMesh(character) {
        const widget = this.widget;
        if (!character?.mesh) return;
        widget.meshParams = deepClone(character.mesh);
        widget.refreshMeshUI?.();
        if (widget.morphEnabled && widget._morphReady) {
            const ok = await widget.applyMorphParams(character.mesh, { sync: false, fresh: true });
            if (ok) {
                this.syncTransformInputs();
                return;
            }
        }
        await widget.loadModel(false);
        this.syncTransformInputs();
    }

    applyPose(character) {
        const viewer = this.viewer;
        if (!viewer || !character) return;
        const pose = character.poses?.[this.widget.activeTab] || character.poses?.[0] || {};
        viewer.setPose(pose, true);
    }

    /** 重建所有非当前角色的静态副本（各自体型 + 各自姿势 + 位置） */
    async rebuildPassives() {
        const viewer = this.viewer;
        if (!viewer || this._rebuilding) return;
        const active = this.active;
        if (!active) return;
        if (this.characters.length < 2) {
            viewer.clearPassiveCharacters?.();
            viewer.requestRender?.();
            return;
        }
        this._rebuilding = true;
        try {
            viewer.clearPassiveCharacters?.();
            for (const character of this.characters) {
                if (character.id === active.id) continue;
                if (character.visible === false) continue;
                if (character.mesh) {
                    const widget = this.widget;
                    const previous = deepClone(widget.meshParams || {});
                    widget.meshParams = deepClone(character.mesh);
                    if (!(widget.morphEnabled && widget._morphReady)) {
                        widget.meshParams = previous;
                        continue;
                    }
                    const ok = await widget.applyMorphParams(character.mesh, { sync: false, fresh: true });
                    widget.meshParams = previous;
                    if (!ok) continue;
                }
                viewer.upsertPassiveCharacterFromActive?.(character.id, {
                    pose: character.poses?.[this.widget.activeTab] || character.poses?.[0] || {},
                    color: character.color,
                    transform: character.transform,
                });
                viewer.setPassiveCharacterPlacement?.(character.id, { transform: character.transform });
            }
        } finally {
            this._rebuilding = false;
            // 恢复当前角色自己的体型与姿势
            if (active.mesh) {
                const widget = this.widget;
                widget.meshParams = deepClone(active.mesh);
                if (widget.morphEnabled && widget._morphReady) {
                    await widget.applyMorphParams(active.mesh, { sync: false, fresh: true });
                }
            }
            this.applyPose(active);
            this.applyTransformToActive(active);
            this.syncTransformInputs();
            viewer.requestRender?.();
        }
    }

    /** viewer 重新加载数据后（换体型/重启）重新挂副本 */
    async onSceneLoaded() {
        this.ensureFirstCharacter();
        const active = this.active;
        if (active) this.applyTransformToActive(active);
        await this.rebuildPassives();
        this.render();
    }

    // --- 增删切换 -------------------------------------------------------------

    async addCharacter() {
        this.captureActive();
        const source = this.active;
        const character = this.createCharacter({
            mesh: deepClone(this.widget.meshParams || {}),
            poses: deepClone(this.widget.poses || [{}]),
            color: source?.color || "#ffffff",
            transform: {
                x: (source?.transform?.x || 0) + CLONE_OFFSET,
                y: source?.transform?.y || 0,
                z: source?.transform?.z || 0,
                zoom: source?.transform?.zoom || 1,
            },
        });
        character.name = `角色 ${this.characters.length + 1}`;
        this.characters.push(character);
        await this.select(character.id);
        this.fitAll();
    }

    /** 删除前弹一次确认：角色的体型/姿势/站位一起丢，且不能撤销 */
    confirmRemove(character) {
        const container = this.widget?.container;
        if (!container || !character) {
            this.removeCharacter(character?.id);
            return;
        }
        const overlay = document.createElement("div");
        overlay.className = "vnccs-ps-modal-overlay";
        overlay.style.zIndex = "1300";

        const modal = document.createElement("div");
        modal.className = "vnccs-ps-modal";
        modal.style.width = "360px";
        modal.style.maxWidth = "calc(100% - 32px)";

        const title = document.createElement("div");
        title.className = "vnccs-ps-modal-title";
        title.textContent = "删除角色";

        const content = document.createElement("div");
        content.className = "vnccs-ps-modal-content";

        const text = document.createElement("div");
        text.style.cssText = "font-size:12px;line-height:1.7;margin-bottom:12px;";
        text.textContent = `确定删除「${character.name}」？它的体型、姿势与站位会一起丢掉，且不能撤销。`;

        const row = document.createElement("div");
        row.style.cssText = "display:flex;gap:8px;justify-content:flex-end;";

        const close = () => { if (overlay.parentNode) overlay.parentNode.removeChild(overlay); };

        const btnCancel = document.createElement("button");
        btnCancel.className = "vnccs-ps-modal-btn cancel";
        btnCancel.textContent = "取消";
        btnCancel.onclick = close;

        const btnOk = document.createElement("button");
        btnOk.className = "vnccs-ps-modal-btn danger";
        btnOk.textContent = "删除";
        btnOk.onclick = () => {
            close();
            this.removeCharacter(character.id);
        };

        row.appendChild(btnCancel);
        row.appendChild(btnOk);
        content.appendChild(text);
        content.appendChild(row);
        modal.appendChild(title);
        modal.appendChild(content);
        overlay.appendChild(modal);
        overlay.onclick = (event) => { if (event.target === overlay) close(); };
        container.appendChild(overlay);
    }

    async removeCharacter(id) {
        const index = this.characters.findIndex((character) => character.id === id);
        if (index < 0) return;
        const wasActive = this.characters[index].id === this.activeId;
        this.characters.splice(index, 1);
        this.viewer?.removePassiveCharacter?.(id);
        if (!this.characters.length) {
            this.ensureFirstCharacter();
            this.render();
            return;
        }
        if (wasActive) {
            this.activeId = this.characters[0].id;
            await this.select(this.characters[0].id);
        } else {
            await this.rebuildPassives();
            this.render();
        }
        this.fitAll();
    }

    async select(id) {
        const target = this.characters.find((character) => character.id === id);
        if (!target || this._switching) return;
        this._switching = true;
        try {
            if (this.activeId !== id) this.captureActive();
            await this.applyMesh(target);
            this.activeId = target.id;
            this.applyPose(target);
            this.applyTransformToActive(target);
            await this.rebuildPassives();
        } finally {
            this._switching = false;
            this.render();
        }
    }

    async toggleVisible(id) {
        const character = this.characters.find((item) => item.id === id);
        if (!character) return;
        character.visible = character.visible === false;
        if (character.id !== this.activeId) {
            await this.rebuildPassives();
        } else {
            this.viewer?.setMannequinVisible?.(character.visible !== false);
        }
        this.render();
        this.fitAll();
    }

    // --- 位置 / 缩放 -----------------------------------------------------------

    setTransform(key, value) {
        const character = this.active;
        if (!character) return;
        const numeric = Number(value);
        if (!Number.isFinite(numeric)) return;
        character.transform[key] = numeric;
        this.applyTransformToActive(character);
        this.syncTransformInputs();
    }

    syncTransformInputs() {
        const character = this.active;
        if (!character || !this.transformInputs) return;
        for (const key of Object.keys(this.transformInputs)) {
            const input = this.transformInputs[key];
            if (input && document.activeElement !== input) {
                input.value = Number(character.transform[key] ?? 0).toFixed(2);
            }
        }
    }

    /** 按所有角色的横向分布推一个合适的缩放，先归一化位置再算 */
    fitAll() {
        const widget = this.widget;
        if (!widget?.exportParams) return;
        this.captureActive();
        const xs = this.characters.map((character) => Number(character.transform?.x) || 0);
        const maxAbs = xs.length ? Math.max(...xs.map((x) => Math.abs(x))) : 0;
        const zoom = maxAbs > 0 ? Math.min(1, Math.max(MAX_SPREAD_ZOOM, 1 / (1 + maxAbs * 0.055))) : 1;
        widget.exportParams.cam_zoom = Number(zoom.toFixed(2));
        widget.applyCameraToViewer?.(true);
        widget.syncToNode?.();
    }

    // --- UI ---------------------------------------------------------------

    installStyle() {
        const doc = globalThis.document;
        if (!doc?.head || doc.getElementById(STYLE_ID)) return;
        const style = doc.createElement("style");
        style.id = STYLE_ID;
        style.textContent = STYLE;
        doc.head.appendChild(style);
    }

    buildSection(container) {
        this.installStyle();
        const { el, content } = this.widget.createSection("角色（同场景）", true);

        const list = document.createElement("div");
        list.className = "arkv-cs-list";
        this.listEl = list;
        content.appendChild(list);

        const actions = document.createElement("div");
        actions.className = "arkv-cs-actions";

        const addBtn = document.createElement("button");
        addBtn.type = "button";
        addBtn.className = "vnccs-ps-btn primary";
        addBtn.textContent = "＋ 添加角色";
        addBtn.addEventListener("click", () => { this.addCharacter(); });

        const fitBtn = document.createElement("button");
        fitBtn.type = "button";
        fitBtn.className = "vnccs-ps-btn";
        fitBtn.textContent = "适配全部";
        fitBtn.title = "按角色分布自动调整相机缩放";
        fitBtn.addEventListener("click", () => this.fitAll());

        actions.appendChild(addBtn);
        actions.appendChild(fitBtn);
        content.appendChild(actions);

        const grid = document.createElement("div");
        grid.className = "arkv-cs-grid";
        this.transformInputs = {};
        const fields = [
            { key: "x", label: "左右 X", min: -50, max: 50, step: 0.05 },
            { key: "y", label: "上下 Y", min: -50, max: 50, step: 0.05 },
            { key: "z", label: "远近 Z", min: -40, max: 40, step: 0.05 },
            { key: "zoom", label: "缩放", min: 0.1, max: 7, step: 0.01 },
        ];
        for (const field of fields) {
            const wrap = document.createElement("div");
            wrap.className = "arkv-cs-field";
            const label = document.createElement("label");
            label.textContent = field.label;
            const input = document.createElement("input");
            input.type = "number";
            input.min = field.min;
            input.max = field.max;
            input.step = field.step;
            input.addEventListener("input", () => this.setTransform(field.key, input.value));
            wrap.appendChild(label);
            wrap.appendChild(input);
            grid.appendChild(wrap);
            this.transformInputs[field.key] = input;
        }
        content.appendChild(grid);

        const hint = document.createElement("div");
        hint.className = "arkv-cs-hint";
        hint.textContent = "每个角色各自保存体型、姿势与站位；导出/预览会把全场景一起拍进去。";
        content.appendChild(hint);

        container.appendChild(el);
        this.render();
        return el;
    }

    render() {
        if (!this.listEl) return;
        this.listEl.innerHTML = "";
        for (const character of this.characters) {
            const row = document.createElement("div");
            row.className = "arkv-cs-row"
                + (character.id === this.activeId ? " active" : "")
                + (character.visible === false ? " hidden-char" : "");
            row.title = "点击切换为编辑对象";

            const swatch = document.createElement("span");
            swatch.className = "arkv-cs-swatch";
            swatch.style.background = character.color || "#ffffff";

            const name = document.createElement("span");
            name.className = "arkv-cs-name";
            name.textContent = character.name;

            const eye = document.createElement("button");
            eye.type = "button";
            eye.className = "arkv-cs-mini";
            eye.textContent = character.visible === false ? "🚫" : "👁";
            eye.title = character.visible === false ? "显示" : "隐藏";
            eye.addEventListener("click", (event) => {
                event.stopPropagation();
                this.toggleVisible(character.id);
            });

            const del = document.createElement("button");
            del.type = "button";
            del.className = "arkv-cs-mini";
            del.textContent = "✕";
            del.title = "删除该角色";
            del.addEventListener("click", (event) => {
                event.stopPropagation();
                this.confirmRemove(character);
            });

            row.appendChild(swatch);
            row.appendChild(name);
            if (character.id === this.activeId) {
                const tag = document.createElement("span");
                tag.className = "arkv-cs-tag";
                tag.textContent = "编辑中";
                row.appendChild(tag);
            }
            row.appendChild(eye);
            if (this.characters.length > 1) row.appendChild(del);

            row.addEventListener("click", () => { this.select(character.id); });
            this.listEl.appendChild(row);
        }
        this.syncTransformInputs();
    }
}