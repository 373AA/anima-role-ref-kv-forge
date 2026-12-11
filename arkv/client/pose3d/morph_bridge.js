/**
 * Anima 参考三槽 · Pose Studio 本地 morph 桥
 *
 * 把上游 AHEKOT/ComfyUI_VNCCS_Utils 的 morph_worker.js（+ morph_runtime.mjs
 * + assets/pose_studio_makehuman.v2.bin.gz）接进本插件：
 * 左侧「网格参数」的滑块不再每次打后端 /character_studio/update_preview，
 * 而是在浏览器 Worker 里按 makehuman v2 target 直接算顶点，再交给
 * PoseViewerCore.updateBodyVertices() 就地更新几何。
 *
 * 后端接口仍保留作为兜底：worker 起不来 / 资产 404 / 顶点数不匹配时自动回落。
 */

const WORKER_URL = new URL('./morph_worker.js', import.meta.url).href;
// 换版本号可以强制浏览器丢掉旧的 worker / 模块缓存
const WORKER_VERSION = '20261211-1';

export class MorphBridge {
    constructor(options = {}) {
        this.workerUrl = options.workerUrl || WORKER_URL;
        this.state = 'idle'; // idle | loading | ready | failed
        this.lastError = null;
        this.onerror = options.onerror || null;

        this._worker = null;
        this._readyPromise = null;
        this._readyResolve = null;
        this._readyReject = null;

        this._seq = 0;
        this._inflight = null;   // { seq, resolve, reject }
        this._queued = null;     // { params, resolve, reject }
        this._disposed = false;
    }

    get ready() {
        return this.state === 'ready';
    }

    get isDisposed() {
        return this._disposed;
    }

    _workerTarget() {
        const sep = this.workerUrl.includes('?') ? '&' : '?';
        return this.workerUrl + sep + 'v=' + encodeURIComponent(WORKER_VERSION);
    }

    _ensureWorker() {
        if (this._worker) return this._worker;
        const worker = new Worker(this._workerTarget(), { type: 'module' });
        worker.onmessage = (event) => this._handleMessage(event.data);
        worker.onerror = (event) => {
            const message = (event && (event.message || event.type)) || 'morph worker 异常';
            this._fail(message);
        };
        this._worker = worker;
        return worker;
    }

    _handleMessage(data) {
        if (!data || typeof data !== 'object') return;
        if (data.type === 'ready') {
            this.state = 'ready';
            if (this._readyResolve) this._readyResolve(true);
            this._readyResolve = null;
            this._readyReject = null;
            return;
        }
        if (data.type === 'error') {
            const message = data.message || 'morph worker 报错';
            if (this._inflight) {
                const { reject, seq } = this._inflight;
                this._inflight = null;
                reject(new Error(message));
                this._drainQueue(seq);
                return;
            }
            this._fail(message);
            return;
        }
        if (data.type === 'result') {
            this._settle(data);
        }
    }

    _settle(data) {
        const inflight = this._inflight;
        if (!inflight) return;
        this._inflight = null;
        inflight.resolve(data);
        this._drainQueue(data.seq);
    }

    _drainQueue(doneSeq) {
        const queued = this._queued;
        this._queued = null;
        if (!queued) return;
        // 队列里只保留最新一次请求，旧的直接作废
        if (queued.seq && doneSeq && queued.seq <= doneSeq) {
            queued.resolve(null);
            return;
        }
        this._send(queued.params, queued.resolve, queued.reject);
    }

    _fail(message) {
        this.state = 'failed';
        this.lastError = message;
        if (this._readyReject) this._readyReject(new Error(message));
        this._readyResolve = null;
        this._readyReject = null;
        if (this._inflight) {
            const { reject } = this._inflight;
            this._inflight = null;
            reject(new Error(message));
        }
        if (this._queued) {
            const { resolve } = this._queued;
            this._queued = null;
            resolve(null);
        }
        if (typeof this.onerror === 'function') this.onerror(message);
    }

    init() {
        if (this._readyPromise) return this._readyPromise;
        this.state = 'loading';
        const worker = this._ensureWorker();
        this._readyPromise = new Promise((resolve, reject) => {
            this._readyResolve = resolve;
            this._readyReject = reject;
            worker.postMessage({ type: 'warmup', clientId: 'arkv' });
        });
        // 25s 还没 ready 就判失败（37 MB 资产解压 + 解析一般 1~3s）
        setTimeout(() => {
            if (this.state === 'loading') this._fail('morph 资产加载超时');
        }, 25000);
        return this._readyPromise;
    }

    _send(params, resolve, reject) {
        const seq = ++this._seq;
        this._inflight = { seq, resolve, reject };
        this._worker.postMessage({ type: 'solve', seq, params, clientId: 'arkv' });
    }

    /** 解算一组网格参数；返回 null 表示被更新的请求取代 */
    solve(params) {
        if (this._disposed) return Promise.resolve(null);
        return this.init().then(() => new Promise((resolve, reject) => {
            if (this._inflight) {
                if (this._queued) this._queued.resolve(null);
                this._queued = { params: { ...params }, resolve, reject };
                return;
            }
            this._send({ ...params }, resolve, reject);
        }));
    }

    dispose() {
        this._disposed = true;
        this.state = 'idle';
        if (this._worker) {
            try { this._worker.terminate(); } catch (err) { /* 忽略 */ }
        }
        this._worker = null;
        this._readyPromise = null;
        this._inflight = null;
        this._queued = null;
    }
}