// Diffucore UI: Alpine state + streaming. No build step.

// ── extension bridge ──────────────────────────────────────────────
// Set up before Alpine inits, so extension scripts (injected between this file
// and alpine.min.js) can register tabs and settings panels.
window.DiffucoreExt = (function () {
  const tabs = [];
  const settingsPanels = [];
  function registerTab(spec) {
    if (!spec || !spec.id || !spec.title || typeof spec.mount !== 'function') {
      console.warn('[DiffucoreExt] registerTab needs {id, title, mount(el)}');
      return;
    }
    if (!tabs.find(t => t.id === spec.id)) tabs.push(spec);
  }
  function registerSettingsPanel(spec) {
    if (!spec || !spec.id || !spec.title || typeof spec.mount !== 'function') {
      console.warn('[DiffucoreExt] registerSettingsPanel needs {id, title, mount(el)}');
      return;
    }
    if (!settingsPanels.find(s => s.id === spec.id)) settingsPanels.push(spec);
  }
  return { tabs, settingsPanels, registerTab, registerSettingsPanel };
})();

// Kept outside the Alpine state so DOM nodes never pass through its reactive proxy.
const _modalState = { active: null, prevFocus: null };
// The open X-ray's pixels: one byte per cell, tag after tag, and the loaded <img>.
const _xrayData = { regions: null, img: null, opening: false };

// ── fetch helper ──────────────────────────────────────────────────
// fetch + JSON parse that fails loudly: a non-2xx throws an Error carrying the
// status and FastAPI's `detail` (or a body snippet) instead of a cryptic
// .json() parse error.
async function fetchJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let detail = '';
    try {
      const body = await r.text();
      try { detail = JSON.parse(body).detail || ''; }
      catch (_) { detail = body.slice(0, 200); }
    } catch (_) { /* body unreadable */ }
    throw new Error(detail ? `${r.status}: ${detail}` : `Request failed (${r.status} ${r.statusText})`);
  }
  return r.json();
}

// The gallery Filters panel's exact-match filters, sent next to the query.
function emptyGalleryFilters() {
  return { model: '', sampler: '', scheduler: '', lora: '', size: '', seed: '',
           date_from: '', date_to: '', ratings: [] };
}

// ── model rack: what the detected file kinds mean ─────────────────
// /api/models file_kinds architecture -> load family; the order is the
// picker's section order.
const ARCHES = {
  sdxl:  { family: 'SD/SDXL', label: 'SDXL' },
  sd15:  { family: 'SD/SDXL', label: 'SD 1.5' },
  anima: { family: 'Anima',   label: 'Anima' },
  krea2: { family: 'Krea2',   label: 'Krea 2' },
  moss_image: { family: 'MOSS', label: 'MOSS-Image' },
  z_image: { family: 'ZImage', label: 'Z-Image' },
  flux1: { family: 'FLUX',    label: 'FLUX.1' },
  flux2: { family: 'FLUX',    label: 'FLUX.2' },
};
const FAMILY_LABELS = { 'SD/SDXL': 'SD / SDXL', Anima: 'Anima', FLUX: 'FLUX', Krea2: 'Krea 2', MOSS: 'MOSS-Image', ZImage: 'Z-Image' };
// Families each models/ folder can load: checkpoints/ holds SD/SDXL and
// all-in-one FLUX, diffusion-models/ the DiTs.
const SOURCES = { ckpt: ['SD/SDXL', 'FLUX'], dit: ['Anima', 'Krea2', 'MOSS', 'ZImage', 'FLUX'] };
// VAE / text encoder kinds each architecture loads, best first.
const COMPANIONS = {
  anima: { vae: ['qwen_image', 'qwen2d'], te: ['qwen3', 'qwen35'] },
  krea2: { vae: ['qwen_image', 'qwen2d'], te: ['qwen3vl'] },
  moss_image: { vae: ['flux2_small', 'flux2'], te: ['qwen35_9b'] },
  z_image: { vae: ['flux1'], te: ['qwen3_4b'] },
  flux1: { vae: ['flux1'], te: ['t5'], clip: ['clip_l'] },
  flux2: { vae: ['flux2'], te: ['flux2_lm', 'qwen3_4b'], clip: [] },
};

// ── searchable dropdown ───────────────────────────────────────────
// "_", "-", "." and spaces are interchangeable, so "2m sde" finds dpmpp_2m_sde.
function normQuery(s) { return String(s).toLowerCase().replace(/[_\-.\s]+/g, ' '); }
function queryMatches(text, q) {
  const t = normQuery(text);
  return normQuery(q).split(' ').every(w => !w || t.includes(w));
}
// Names as dropdown items, in the order and sections of `groups`
// ({section: [names]}); names it doesn't list go last, under "Other".
function groupItems(names, groups) {
  const rank = {};
  let r = 0;
  for (const [g, members] of Object.entries(groups || {})) for (const n of members) rank[n] = [g, r++];
  return names
    .map((n, i) => ({ value: n, label: n, group: rank[n] ? rank[n][0] : 'Other', r: rank[n] ? rank[n][1] : r + i }))
    .sort((a, b) => a.r - b.r);
}
// JS twin of diffucore's _flux2_reference_geometry: the size an Edit run
// outputs for a reference, after the 1 MP cap and the floor to a multiple of 16.
function flux2RefSize(w, h) {
  const area = 1024 * 1024;
  if (w * h > area) {
    const k = Math.sqrt(area / (w * h));
    w = Math.trunc(w * k);
    h = Math.trunc(h * k);
  }
  return [Math.floor(w / 16) * 16, Math.floor(h / 16) * 16];
}
const MAX_REFS = 4;
let comboSeq = 0;

document.addEventListener('alpine:init', () => {
  // opts: name, items() -> [{value, label, group, tag}] already in section
  // order, get(), set(value), and optional badge() for the closed button.
  Alpine.data('combo', (opts) => ({
    name: opts.name,
    uid: 'combo' + (++comboSeq),
    open: false,
    up: false,
    q: '',
    idx: 0,
    value() { return opts.get(); },
    get current() { return opts.items().find(i => i.value === opts.get()) || null; },
    get label() {
      const c = this.current;
      return c ? c.label : (opts.get() || opts.placeholder || 'Select…');
    },
    get badge() { return opts.badge ? opts.badge() : ''; },
    get matches() {
      return opts.items().filter(i => queryMatches(`${i.label} ${i.group || ''} ${i.tag || ''}`, this.q));
    },
    get groups() {
      const out = [];
      this.matches.forEach((it, n) => {
        if (!out.length || out[out.length - 1].name !== (it.group || '')) out.push({ name: it.group || '', items: [] });
        out[out.length - 1].items.push({ ...it, n });
      });
      return out;
    },
    toggle() { this.open ? this.close() : this.show(); },
    show(q = '') {
      const r = this.$el.getBoundingClientRect();
      const below = window.innerHeight - r.bottom;
      this.up = below < 380 && r.top > below;
      this.q = q;
      const i = this.matches.findIndex(it => it.value === opts.get());
      this.idx = i < 0 ? 0 : i;
      this.open = true;
      this.$nextTick(() => {
        // On touch screens focusing the search box pops the keyboard over the list.
        if (q || matchMedia('(pointer: fine)').matches) this.$refs.q.focus();
        this.scrollActive(true);
      });
    },
    close(refocus) {
      this.open = false;
      if (refocus) this.$refs.btn.focus();
    },
    choose(it) {
      if (!it) return;
      if (it.value !== opts.get()) opts.set(it.value);
      this.close(true);
    },
    move(d) {
      const n = this.matches.length;
      if (!n) return;
      this.idx = (this.idx + d + n) % n;
      this.scrollActive();
    },
    // Scrolls only the list (scrollIntoView would move the page too), keeping
    // the active option clear of the sticky section header.
    scrollActive(center) {
      this.$nextTick(() => {
        const list = this.$refs.list, el = list.querySelector('.combo-opt.active');
        if (!el) return;
        const l = list.getBoundingClientRect(), r = el.getBoundingClientRect(), head = 28;
        if (center) list.scrollTop += r.top - l.top - (l.height - r.height) / 2;
        else if (r.top < l.top + head) list.scrollTop -= l.top + head - r.top;
        else if (r.bottom > l.bottom) list.scrollTop += r.bottom - l.bottom;
      });
    },
    // Arrows open the list; typing opens it already searching.
    btnKey(e) {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); this.show(); }
      else if (e.key.length === 1 && e.key !== ' ' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        // Keys typed before the search box takes focus extend the query.
        if (this.open) { this.q += e.key; this.idx = 0; }
        else this.show(e.key);
      }
    },
    listKey(e) {
      if (e.key === 'ArrowDown') { e.preventDefault(); this.move(1); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); this.move(-1); }
      else if (e.key === 'Enter') { e.preventDefault(); this.choose(this.matches[this.idx]); }
      else if (e.key === 'Tab') this.close();
    },
  }));

  Alpine.data('app', () => ({
    // ── model rack ──────────────────────────────────────────────
    modelType: 'SD/SDXL',
    checkpoints: [], dits: [], vaes: [], tes: [], loras: [], detailers: [], upscalers: [],
    checkpoint: '', dit: '', vae: '', te: '', clip: '', fluxCheckpoint: '',
    // Header-detected kind per file ({checkpoints, dits, vaes, tes}: {name: kind|null}).
    fileKinds: { checkpoints: {}, dits: {}, vaes: {}, tes: {} },
    perf: { compile: false, cudaGraphs: false, channelsLast: true, tf32: false, fp16Acc: false, vaeFp16: false, fa2Attn: false, int8Attn: false, fusedGlue: false, int8: false, offload: 'full' },
    fa2Available: false,
    int8Available: false,
    fusedGlueAvailable: false,
    int8WeightsAvailable: false,
    recommendedOffload: 'full',   // VRAM-based default from the backend
    status: 'No model loaded',
    modelLoaded: false,
    loadingModel: false,
    // The user edited the model rack but hasn't loaded yet; SSE status from
    // another device must not clobber that selection.
    loadFormDirty: false,
    animaApplied: false,
    fluxApplied: false,
    kleinApplied: '',   // the klein DiT file whose defaults were last applied
    loadedFamily: null,   // the backend's loaded family, which the rack may differ from
    refImages: [],        // Edit mode references (data URLs)
    maxRefs: MAX_REFS,
    krea2Applied: false,
    krea2Variant: 'raw',   // 'raw' | 'turbo'; follows the DiT filename until overridden
    mossApplied: false,
    familyMemory: {},
    zimageVariant: 'turbo',   // 'turbo' | 'base'; follows the DiT filename until overridden
    mossUncondSkip: [22],  // the reference default, replaced by the backend's
    enhancing: null,   // 'tags', 'sentences', 'rewrite' or 'edit' while that runs
    editRequest: '',   // what 'edit' changes
    // What Enhance did to the prompt, oldest first: {style, before, after}. Undo
    // shows while the box still holds the last result.
    enhanceSteps: [],
    uiId: 'diffucore-ui', diffId: 'diffucore',

    // ── shared option sets ──────────────────────────────────────
    samplersSd: [],
    samplersAnima: [],
    samplersFlux: [],
    samplersKrea2: [],
    samplersMoss: [],
    samplersZimage: [],
    schedulersSd: ['karras'],
    schedulersAnima: ['flow'],
    schedulersFlux: ['flux'],
    schedulersKrea2: ['krea2'],
    schedulersMoss: ['moss'],
    schedulersZimage: ['zimage'],
    samplerGroups: {},
    schedulerGroups: {},
    paramTypes: ['None'],

    // ── navigation ──────────────────────────────────────────────
    tab: 'generate',
    mode: 't2i',

    // ── generate form (shared across modes) ─────────────────────
    form: {
      prompt: '', neg: '',
      sampler: 'dpmpp_2m', scheduler: 'karras',
      steps: 25, cfg: 6.0, seed: -1,
      width: 1024, height: 1024,
      strength: 0.6, shift: 3.0,
      teacacheOn: false, teacache: 0.15, teacacheCalibrated: true, teacacheForecast: 'hermite',
      teacacheRule: 'drift', teacacheFloor: 0,
      deepcacheOn: false, deepcache: 2,
      uncondSkip: '22',   // MOSS-Image and Anima: blocks the negative-prompt pass skips
      slgScale: 0, slgLayers: '24', slgStart: 0, slgStop: 1,   // MOSS-Image and Anima: Skip Layer Guidance
      slgUnit: 'steps', slgSigmaLo: 0.555, slgSigmaHi: 0.88,   // Anima: the skip window as step fractions or as σ
      lowresOn: false, lowresSigma: 0.95,   // Anima: half-res backbone calls while σ >= lowresSigma
      lowresCal: false,   // Anima: half-res calls see a calibrated noise level
      rewardNeg: false,   // Anima reward samplers: negative-prompt tags count against the pick
      rewardFast: false,   // Anima reward samplers: 3-call lookahead per particle instead of 6
      fdgOn: false, fdgLow: 0.45,   // Anima: coarse CFG scale below σ 0.90 (frequency-decoupled guidance)
      forecastOn: false, forecastRatio: 0.15, forecastSigma: 0.75,   // share of steps below σ forecast instead of run
      refPlacement: 'side',   // Anima reference image: 'side' keeps the prompt's scene, 'frame' copies the picture
    },
    // >1 submits N jobs: seed+i with a pinned seed, a fresh random with -1.
    batchCount: 1,

    // ── <lora:…> autocomplete in the prompt ─────────────────────
    loraAC: { open: false, items: [], index: 0, start: -1, key: 'prompt', el: null, set: null, wrap: null },

    inputImage: null,
    maskImage: null,
    refAttnImage: null,   // Anima reference image (data URL), any mode but Edit
    dragKey: null,
    maskBrush: 40,
    maskTool: 'brush',   // brush | eraser | rect
    maskMax: false,      // fullscreen the input & mask editor
    maskZoom: 1,         // display zoom while maximized (1 = fit)

    // ── detailer (ADetailer-style passes after generate) ────────
    // `models` is a stack of {model, prompt} run in sequence; the rest is shared.
    detail: {
      enabled: false, neg: '',
      models: [{ model: '', prompt: '' }],
      confidence: 0.3, strength: 0.4,
      dilation: 4, padding: 32, blur: 4, maxDet: 0,
      teacache: false,
    },

    // ── upscaler (tiled, after generate) ─────────────────────────
    // Refine-pass TeaCache, independent of the main slider (0 = off).
    upscale: {
      enabled: false, scale: 2.0, denoise: 0.35,
      tile: 1024, overlap: 128, prompt: '', teacache: 0.0, base: '',
    },

    // ── standalone upscale popover (from result / lightbox) ──────
    upscalePopover: { open: false, busy: false },
    upscaleForm: { scale: 2.0, denoise: 0.35, tile: 1024, overlap: 128, prompt: '', teacache: 0.0, base: '' },

    // ── standalone detailer popover (from result / lightbox) ─────
    detailPopover: { open: false, busy: false },
    detailForm: {
      models: [{ model: '', prompt: '' }],
      prompt: '', neg: '',
      confidence: 0.3, strength: 0.4,
      dilation: 4, padding: 32, blur: 4, maxDet: 0,
      teacache: 0.0,
    },

    // ── generation output ───────────────────────────────────────
    busy: false,
    cancelling: false,
    progress: { step: 0, total: 0 },
    resultUrl: null,
    // The fresh result is blurred when its rating reaches the Settings tier
    // (prompt verdict first, AI tagger's when it lands) until clicked.
    genBlur: true,
    genReveal: false,          // user clicked the blurred result to reveal it
    resultPath: null,          // outputs/… path of the currently shown result
    _promptNsfw: {},           // path -> {nsfw, rating} from the done event
    _visionNsfw: {},           // path -> {nsfw, rating} from the AI tagger (wins)
    session: [],            // results since the page opened, newest first: [{url, path, seed, info, nsfw, at, settings, fields}]
    compareUrl: null,       // the session result pinned to the right of the shown one
    wipe: 50,
    previewUrl: null,
    preview: true,
    fitImage: true,       // off = the result at its actual pixels
    // Which settings sections are open.
    sec: { sampling: true, size: true, guidance: true, speed: false, after: false, sweep: false },
    timelineOpen: false,
    timelineSigmas: [],   // the σ stops of a run with the current settings
    pane: 'prompt',       // the one shown on a phone: 'prompt' | 'image' | 'settings'
    rackOpen: false,      // the status bar's model panel
    queueOpen: false,
    info: '',
    lastSeed: -1,
    _titleBase: '',       // original tab title, captured on init
    _titleDone: false,    // a job finished while this tab was hidden

    // ── shared queue (broadcast over /api/events to every device) ──
    queue: [],            // [{id, kind, label, status}], running first
    runningJob: null,     // id of the job currently on the GPU (any device)
    runProg: { step: 0, total: 0 },  // progress of the running job (for the queue panel)
    myJobId: null,        // the single job THIS device submitted and is watching
    _myBatchIds: [],      // ids of in-flight batch jobs (empty for single-job flows)
    _jobWaiters: {},      // id -> resolve fn, fulfilled by the terminal SSE event

    // ── SSE connection state ─────────────────────────────────────
    // 'connected' | 'reconnecting' | 'down'; drives the "not live" banner.
    connState: 'connected',
    connDownSince: null,        // epoch ms when the connection went 'down'
    CONN_DOWN_TIMEOUT: 8000,    // reconnect grace before the outage banner
    _connTimer: null,

    // ── OSS calibration ─────────────────────────────────────────
    calibrating: false,
    ossCalibrated: null,          // null = unknown, true/false = checked
    ossInfo: '',
    _ossToken: 0,                 // bumped per status check; stale replies dropped

    // ── settings panel (global, non-per-image knobs) ────────────
    settingsOpen: false,
    settingsTab: 'teacache',
    settings: { curvature: 0.25, eta_max: 1.0, rsi_rate: 0.25, rsi_trust: 1.0, rsi_gate: true, gate_reduce: 'all', beta_alpha: 0.6, beta_beta: 0.6, lq_threshold: 0.025, cfg_interval_start: 0.0, cfg_interval_end: 1.0, cfg_interval_unit: 'steps', cfg_sigma_lo: 0.35, cfg_sigma_hi: 0.993, teacache_uncond_scale: 1.0, vae_tiling: 'auto', metadata_format: 'a1111', gen_defaults: null, nsfw_blur: true, blur_min_rating: 'R', delete_skips_trash: false, enhancer_model: 'qwen3vl_4b_bf16.safetensors', enhancer_int8: false },
    teacacheStatus: { loaded: false, calibratable: false, family: null, coefficients: null },
    calibratingTea: false,
    taggerStatus: { available: false, loaded: false, rated: 0, total: 0 },
    // THIS device's gallery-scan job; its progress keeps taggerStatus live.
    scanJob: null,

    // ── extensions ──────────────────────────────────────────────
    // `extTabs` come from window.DiffucoreExt.registerTab calls.
    extensions: [],
    extTabs: [],
    extInstallUrl: '',
    extInstallPip: false,  // opt-in: pip install -r is RCE on untrusted sources
    extBusy: false,
    _mountedExtTab: null,
    _mountedExtSettings: null,

    // ── gallery ─────────────────────────────────────────────────
    gallery: [],
    galleryGroups: [],
    galleryLimit: 60,   // chunked rendering: thumbs live in the DOM
    galleryQuery: '',   // search-box query, parsed by the backend (gallery_search.py)
    gallerySearching: false,
    galleryFiltersOpen: false,
    galleryFilters: emptyGalleryFilters(),
    galleryFacets: { models: [], samplers: [], schedulers: [], loras: [], sizes: [] },
    galleryFacetFields: [
      { key: 'model', facet: 'models', label: 'Model' },
      { key: 'sampler', facet: 'samplers', label: 'Sampler' },
      { key: 'scheduler', facet: 'schedulers', label: 'Scheduler' },
      { key: 'lora', facet: 'loras', label: 'LoRA' },
      { key: 'size', facet: 'sizes', label: 'Size' },
    ],
    _galleryToken: 0,   // bumped per listing fetch; stale responses dropped
    selected: null,
    selectedMeta: '',
    selectedFields: {},
    lightbox: { open: false, index: 0, info: false },
    // Prompt X-ray viewer. ``hover`` (a tag under the pointer) wins over ``pin``.
    xray: { open: false, path: '', url: '', trimmed: '', aspect: 1, job: null, tags: [], w: 0, h: 0, reader: '',
            hover: -1, pin: -1, tip: null, fromLightbox: false },
    // Reset on every navigation so a revealed image never carries over.
    lbReveal: false,
    deleteConfirm: false,   // two-click confirm in the lightbox Delete button

    // ── metadata reader ─────────────────────────────────────────
    metaPreview: null,
    metaText: '',
    metaFields: null,

    // ── x/y/z sweep (txt2img only; reuses the generate form) ──
    xyzSweep: false,
    // Axes start empty: preset values would turn bogus after a type switch.
    axes: {
      x: { type: 'Sampler', text: '', list: [] },
      y: { type: 'Steps', text: '', list: [] },
      z: { type: 'None', text: '', list: [] },
    },
    xyzGrids: [],
    xyzInfo: '',
    // One prompt, so one verdict covers every grid; `xyzPath` (the last grid)
    // lets a later "rated" event refine it.
    xyzNsfw: null,             // {nsfw, rating} from the done event
    xyzPath: null,
    xyzReveal: false,

    toast: '',
    toastKind: 'info',     // info | success | error

    // ── computed ────────────────────────────────────────────────
    get samplers() {
      if (this.modelType === 'Anima') return this.samplersAnima;
      if (this.modelType === 'FLUX') return this.samplersFlux;
      if (this.modelType === 'Krea2') return this.samplersKrea2;
      if (this.modelType === 'MOSS') return this.samplersMoss;
      if (this.modelType === 'ZImage') return this.samplersZimage;
      return this.samplersSd;
    },
    get schedulers() {
      if (this.modelType === 'Anima') return this.schedulersAnima;
      if (this.modelType === 'FLUX') {
        return this.modelArch === 'flux2' ? this.schedulersFlux : this.schedulersFlux.filter(s => s !== 'flux2');
      }
      if (this.modelType === 'Krea2') return this.schedulersKrea2;
      if (this.modelType === 'MOSS') return this.schedulersMoss;
      if (this.modelType === 'ZImage') return this.schedulersZimage;
      return this.schedulersSd;
    },
    get samplerItems() { return groupItems(this.samplers, this.samplerGroups); },
    get schedulerItems() { return groupItems(this.schedulers, this.schedulerGroups); },

    // The rack's main file: "ckpt:<name>" (checkpoints/) or "dit:<name>" (diffusion-models/).
    get modelKey() {
      if (this.modelType === 'SD/SDXL') return 'ckpt:' + this.checkpoint;
      if (this.modelType === 'FLUX' && this.fluxCheckpoint) return 'ckpt:' + this.fluxCheckpoint;
      return 'dit:' + this.dit;
    },
    // The file's architecture, or null when its header wasn't recognized or
    // its family can't load from that folder.
    fileArch(key) {
      const i = key.indexOf(':');
      const src = key.slice(0, i), name = key.slice(i + 1);
      const arch = (src === 'ckpt' ? this.fileKinds.checkpoints : this.fileKinds.dits)[name];
      return arch && ARCHES[arch] && SOURCES[src].includes(ARCHES[arch].family) ? arch : null;
    },
    get modelArch() { return this.fileArch(this.modelKey); },
    get modelSource() { return this.modelKey.slice(0, this.modelKey.indexOf(':')); },
    get modelKnown() { return this.modelItems.some(i => i.value === this.modelKey); },
    get modelBadge() { return this.modelArch ? ARCHES[this.modelArch].label : ''; },
    get modelItems() {
      const order = Object.keys(ARCHES);
      const items = [];
      for (const [src, list] of [['ckpt', this.checkpoints], ['dit', this.dits]]) {
        for (const name of list) {
          const value = src + ':' + name, arch = this.fileArch(value);
          let tag = '';
          if (!arch) tag = src === 'ckpt' ? 'checkpoints' : 'diffusion-models';
          else if (src === 'ckpt' && ARCHES[arch].family === 'FLUX') tag = 'all-in-one';
          items.push({ value, label: name, arch, tag, group: arch ? ARCHES[arch].label : 'Not recognized' });
        }
      }
      const rank = it => (it.arch ? order.indexOf(it.arch) : order.length);
      return items.sort((a, b) => rank(a) - rank(b)
        || a.label.localeCompare(b.label, undefined, { numeric: true, sensitivity: 'base' }));
    },
    // Families a file the header check couldn't place may be loaded as.
    get loadAsOptions() { return SOURCES[this.modelSource] || []; },
    familyLabel(f) { return FAMILY_LABELS[f] || f; },
    get needsSplitFiles() {
      return this.modelType === 'Anima' || this.modelType === 'Krea2' || this.modelType === 'MOSS'
        || this.modelType === 'ZImage' || (this.modelType === 'FLUX' && !this.fluxCheckpoint);
    },
    // The architecture whose VAE / text encoder kinds the rack suggests.
    get companionArch() {
      return this.modelArch || { Anima: 'anima', Krea2: 'krea2', MOSS: 'moss_image', ZImage: 'z_image' }[this.modelType] || null;
    },
    // A companion dropdown's files: those of a kind this model loads first.
    companionGroups(slot) {
      const files = slot === 'vae' ? this.vaeChoices : this.teChoices;
      const kinds = slot === 'vae' ? this.fileKinds.vaes : this.fileKinds.tes;
      const want = (COMPANIONS[this.companionArch] || {})[slot];
      if (!want) return [{ label: 'All files', files }];
      return [
        { label: 'For ' + ARCHES[this.companionArch].label, files: files.filter(f => want.includes(kinds[f])) },
        { label: 'Other files', files: files.filter(f => !want.includes(kinds[f])) },
      ].filter(g => g.files.length);
    },
    // Shift is flow-only, and honoured by Anima, MOSS-Image and Z-Image everywhere but
    // flow_dyn (and their own "moss" / "zimage" schedules) and by FLUX and Krea 2 only on plain flow.
    get isFlowModel() {
      return this.modelType === 'Anima' || this.modelType === 'FLUX' || this.modelType === 'Krea2'
        || this.modelType === 'MOSS' || this.modelType === 'ZImage';
    },
    // Edit mode needs the LOADED model to be FLUX.2, not just the rack's pick.
    get editAvailable() { return this.modelLoaded && this.loadedFamily === 'flux2'; },
    get xrayAvailable() { return this.modelLoaded && this.loadedFamily === 'anima'; },
    // Distilled klein has no guidance embedding, so CFG does nothing.
    get isKleinDistilled() {
      return this.modelType === 'FLUX' && this.modelArch === 'flux2' && this.modelSource === 'dit'
        && /klein/i.test(this.dit) && !/base/i.test(this.dit);
    },
    get isKrea2() { return this.modelType === 'Krea2'; },
    get isMoss() { return this.modelType === 'MOSS'; },
    get isZImage() { return this.modelType === 'ZImage'; },
    // Z-Image runs no negative-prompt pass at CFG 1 (Turbo's setting).
    get negativeUsed() { return this.modelType !== 'FLUX' && (!this.isZImage || this.form.cfg > 1); },
    get slgAvailable() { return this.isMoss || this.modelType === 'Anima'; },
    get refAttnShown() { return this.modelType === 'Anima' && this.mode !== 'edit'; },
    get isRewardSampler() { return this.modelType === 'Anima' && this.form.sampler.endsWith('_reward'); },
    get lowresCalShown() {
      return this.modelType === 'Anima' && (this.form.lowresOn || ['secant_onset', 'cogent3_pump_onset', 'cogent3_reward',
        'secant_anneal_reward', 'cogent3_pump_onset_reward', 'cogent3_pump_rate_reward',
        'secant_onset_reward'].includes(this.form.sampler));
    },
    get slgBySigma() { return this.modelType === 'Anima' && this.form.slgUnit === 'sigma'; },
    // What a collapsed section has switched on, so nothing that changes the
    // image hides behind it unseen.
    get guidanceActive() {
      const f = this.form, on = [];
      if (this.slgAvailable && f.slgScale > 0 && this.parseSkipBlocks(f.slgLayers)?.length) on.push('SLG');
      if (this.slgAvailable && this.parseSkipBlocks(f.uncondSkip)?.length) on.push('Uncond skip');
      if (this.modelType === 'Anima' && f.fdgOn) on.push('Frequency');
      if (this.isRewardSampler && f.rewardNeg) on.push('Avoid negative tags');
      return on;
    },
    get speedActive() {
      const f = this.form, anima = this.modelType === 'Anima', on = [];
      if (anima && f.lowresOn) on.push('Half-res');
      if (this.lowresCalShown && f.lowresCal) on.push('Calibrated half-res');
      if (this.isRewardSampler && f.rewardFast) on.push('Fast reward read');
      if (anima && f.teacacheOn) on.push('TeaCache');
      if (this.modelType === 'SD/SDXL' && f.deepcacheOn) on.push('DeepCache');
      if (f.forecastOn) on.push('EWMA');
      return on;
    },
    get afterActive() {
      return [this.detail.enabled && 'Detailer', this.upscale.enabled && 'Upscaler'].filter(Boolean);
    },

    // ── status bar ──────────────────────────────────────────────
    // `status` reads "name(file) (family, res)  |  VRAM 3.0 GB  |  …" once loaded.
    get modelText() {
      if (!this.modelLoaded || this.loadingModel) return this.status === 'No model loaded' ? 'Load a model' : this.status;
      const head = this.status.split('  |  ')[0];
      const m = /^[^(]*\((.+)\) \(([^()]+)\)/.exec(head);
      return m ? m[1].replace(/\.safetensors$/i, '') : head;
    },
    get vramText() { return (/VRAM [\d.]+ GB/.exec(this.status) || [''])[0]; },
    // Text-encoder files that can write (Anima's small Qwen3.5 encoders can't).
    get enhancerModels() {
      return this.tes.filter(n => ['qwen3vl', 'qwen3', 'qwen35_9b'].includes(this.fileKinds.tes[n]));
    },
    get krea2RawTooLarge() {
      return this.isKrea2 && this.krea2Variant === 'raw' && this.form.width * this.form.height > 1.3 * 1024 * 1024;
    },
    get shiftHonored() {
      if (this.modelType === 'Anima') return this.form.scheduler !== 'flow_dyn';
      if (this.modelType === 'MOSS') return !['moss', 'flow_dyn'].includes(this.form.scheduler);
      if (this.modelType === 'ZImage') return !['zimage', 'flow_dyn'].includes(this.form.scheduler);
      if (this.modelType === 'FLUX' || this.modelType === 'Krea2') return this.form.scheduler === 'flow';
      return false;
    },
    get offloadOptions() {
      return ['stream', 'full', 'encoders', 'none'];
    },
    get sweeping() {
      return this.mode === 't2i' && this.xyzSweep;
    },
    get axisTypes() {
      return this.paramTypes.filter(t => (this.slgAvailable || !t.startsWith('SLG '))
        && (t !== 'VAE' || this.modelType !== 'SD/SDXL'));
    },
    sweepsAxis(type) {
      return this.sweeping && Object.values(this.axes).some(a => a.type === type);
    },
    axisPlaceholder(axis) {
      return { 'SLG Scale': '0, 1.5', 'SLG Blocks': '10, 14, 14+24' }[axis.type] || 'comma separated';
    },

    // Sampler / Scheduler / Checkpoint / Text Encoder / VAE axes are multi-selects;
    // numeric axes keep a free-text comma list.
    axisIsList(axis) { return ['Sampler', 'Scheduler', 'Checkpoint', 'Text Encoder', 'VAE'].includes(axis.type); },
    axisOptions(axis) {
      if (axis.type === 'Scheduler') return this.schedulers;
      // Anima's, Krea 2's, MOSS-Image's and Z-Image's "checkpoint" is the DiT (VAE + TE stay
      // fixed). Files detected as another family are left out.
      if (axis.type === 'Checkpoint') {
        const src = ['Anima', 'Krea2', 'MOSS', 'ZImage'].includes(this.modelType) ? 'dit' : 'ckpt';
        return (src === 'dit' ? this.dits : this.checkpoints).filter(n => {
          const a = this.fileArch(src + ':' + n);
          return !a || ARCHES[a].family === this.modelType;
        });
      }
      // Files of a kind this model loads, plus files the header check couldn't place.
      if (axis.type === 'Text Encoder' || axis.type === 'VAE') {
        const [slot, files] = axis.type === 'VAE' ? ['vae', this.vaes] : ['te', this.tes];
        const want = (COMPANIONS[this.companionArch] || {})[slot], kinds = this.fileKinds[slot + 's'];
        return files.filter(n => !want || kinds[n] == null || want.includes(kinds[n]));
      }
      return this.samplers;
    },
    queryMatches(text, q) { return queryMatches(text, q); },
    axisValues(axis) {
      if (axis.type === 'None') return '';
      return this.axisIsList(axis) ? axis.list.join(', ') : axis.text;
    },
    // A type switch makes old values meaningless (stale sampler names would
    // load as bogus checkpoints), so clear both stores.
    clearAxisValues(axis) { axis.list = []; axis.text = ''; },
    get progressPct() {
      const t = this.progress.total;
      return t > 0 ? Math.round((this.progress.step / t) * 100) : 0;
    },
    // The AI verdict once it lands, else the done event's prompt verdict.
    get resultMeta() {
      const p = this.resultPath;
      if (!p) return null;
      return this._visionNsfw[p] || this._promptNsfw[p] || null;
    },
    // Blurred at or above the Settings tier. Decided from the rating, not the
    // server's fixed R-and-up `nsfw` flag, so changing the tier needs no re-rate.
    blurs(rating) {
      const order = ['PG', 'PG13', 'R', 'X', 'XXX'];
      const i = order.indexOf(rating);
      return i >= 0 && i >= order.indexOf(this.settings.blur_min_rating || 'R');
    },
    // The result and the one compared with it blur and reveal together.
    get blurMeta() {
      const b = this.compared;
      return [this.resultMeta, b && ((b.path && this._visionNsfw[b.path]) || b.nsfw)].find((m) => m && this.blurs(m.rating));
    },
    get resultNsfw() { return !!this.blurMeta; },
    get resultRating() { return this.blurMeta ? this.blurMeta.rating : ''; },
    get resultBlurred() {
      return !!(this.blurOn && this.resultNsfw && !this.genReveal);
    },
    // The Generate page's own toggle, independent of the gallery setting. It
    // rides along as `blur_check` so the server rates what this page blurs.
    get blurOn() { return !!this.genBlur; },
    // Blurred like a gallery thumbnail regardless of the canvas reveal.
    batchBlurred(b) {
      if (!this.blurOn) return false;
      const m = (b.path && this._visionNsfw[b.path]) || b.nsfw;
      return !!(m && this.blurs(m.rating));
    },
    get xyzMeta() {
      return (this.xyzPath && this._visionNsfw[this.xyzPath]) || this.xyzNsfw || null;
    },
    get xyzNsfwFlag() { return !!(this.xyzMeta && this.blurs(this.xyzMeta.rating)); },
    get xyzBlurred() { return !!(this.blurOn && this.xyzNsfwFlag && !this.xyzReveal); },
    get progressLabel() {
      const t = this.progress.total;
      if (t <= 0) return 'Starting…';
      const steps = `${this.progress.step} / ${t}  (${this.progressPct}%)`;
      return this.progress.cells ? `Image ${this.progress.cell}/${this.progress.cells} · ${steps}` : steps;
    },
    get checkpointChoices() { return this.choices(this.checkpoints, 'models/checkpoints/'); },
    get ditChoices()        { return this.choices(this.dits, 'models/diffusion-models/'); },
    get vaeChoices()        { return this.choices(this.vaes, 'models/vae/'); },
    get teChoices()         { return this.choices(this.tes, 'models/text-encoders/'); },
    get detailerChoices()   { return this.choices(this.detailers, 'models/detailers/'); },

    choices(list, where) {
      return list.length ? list : [`(none in ${where})`];
    },

    // ── init ────────────────────────────────────────────────────
    async init() {
      this.extTabs = window.DiffucoreExt ? [...window.DiffucoreExt.tabs] : [];
      await this.refreshModels();
      await this.loadSettings();
      this.applyGenDefaults();
      this.fitUncondSkip();
      // Drop the axes the picked family doesn't have.
      this.$watch('modelType', () => {
        for (const a of Object.values(this.axes)) {
          if (!this.axisTypes.includes(a.type)) { a.type = 'None'; this.clearAxisValues(a); }
        }
      });
      this._initGenToggles();
      this._initSections();
      // Every result reaches the canvas through resultUrl, extensions' included.
      this.$watch('resultUrl', () => this.keepResult());
      this.$watch('pane', () => this.resizeTextareas());
      this.rackOpen = !this.modelLoaded;
      this._initTitle();
      this.connectEvents();
      this.refreshExtensions();
    },

    // Per-device, so they live in localStorage rather than the shared
    // settings.json. Storage can throw (private mode, blocked site data).
    _initGenToggles() {
      for (const k of ['preview', 'genBlur', 'fitImage', 'timelineOpen']) {
        const key = 'diffucore.' + k;
        try {
          const v = localStorage.getItem(key);
          if (v !== null) this[k] = v === '1';
        } catch (e) { /* keep default */ }
        this.$watch(k, (v) => {
          try { localStorage.setItem(key, v ? '1' : '0'); } catch (e) { /* not persisted */ }
        });
      }
    },

    _initSections() {
      const key = 'diffucore.sections';
      try { Object.assign(this.sec, JSON.parse(localStorage.getItem(key))); } catch (e) { /* keep defaults */ }
      this.$watch('sec', (v) => {
        try { localStorage.setItem(key, JSON.stringify(v)); } catch (e) { /* not persisted */ }
      });
    },

    // ── browser-tab title reflects this device's job state ──────
    // Spinner + % while running; a "done" badge if it finished while hidden.
    _initTitle() {
      this._titleBase = document.title;   // "Diffucore"
      const apply = () => {
        if (this.busy) {
          this._titleDone = false;
          const t = this.progress.total;
          document.title = t > 0
            ? `⏳ ${this.progressPct}% · ${this._titleBase}`
            : `⏳ ${this._titleBase}`;
        } else {
          document.title = this._titleDone ? `✓ ${this._titleBase}` : this._titleBase;
        }
      };
      this.$watch('busy', (now, was) => {
        if (was && !now && document.hidden) this._titleDone = true;
        apply();
      });
      this.$watch('progress', apply);
      document.addEventListener('visibilitychange', () => {
        if (!document.hidden && this._titleDone) { this._titleDone = false; apply(); }
      });
      // Leaving the Generate tab re-blurs a revealed result, like closing the
      // lightbox does.
      this.$watch('tab', (t) => {
        if (t !== 'generate') { this.genReveal = false; this.xyzReveal = false; }
      });
    },

    // ── shared events (one SSE stream per device) ───────────────
    // A stalled stream would freeze the queue panel silently, so onerror goes
    // 'reconnecting' and, without a reconnect within CONN_DOWN_TIMEOUT, 'down'
    // (banner). The reconnect snapshot re-syncs everything.
    connectEvents() {
      const es = new EventSource('/api/events');
      this._connEscalate = () => {
        if (this.connState === 'down') return;
        this.connState = 'down';
        this.connDownSince = Date.now();
      };
      const armEscalator = () => {
        clearTimeout(this._connTimer);
        this._connTimer = setTimeout(this._connEscalate, this.CONN_DOWN_TIMEOUT);
      };
      const clearEscalator = () => {
        clearTimeout(this._connTimer);
        this._connTimer = null;
        this.connState = 'connected';
        this.connDownSince = null;
      };
      es.onopen = () => clearEscalator();
      es.onmessage = (e) => {
        if (this.connState !== 'connected') clearEscalator();
        this.onServerEvent(JSON.parse(e.data));
      };
      es.onerror = () => {
        if (this.connState === 'connected') {
          this.connState = 'reconnecting';
          armEscalator();
        }
      };
      this._es = es;
    },

    onServerEvent(ev) {
      switch (ev.type) {
        case 'snapshot':
          this.applyState(ev);
          this.queue = ev.jobs; this.runningJob = ev.running;
          if (ev.progress) this.runProg = { step: ev.progress.step, total: ev.progress.total };
          // A terminal event is lost if the SSE drops while the job ends. The
          // reconnect snapshot lists every live job, so resolve waiters whose
          // job is gone instead of leaving busy stuck.
          {
            const live = new Set((ev.jobs || []).map((j) => String(j.id)));
            for (const id of Object.keys(this._jobWaiters)) {
              if (!live.has(id)) {
                const w = this._jobWaiters[id];
                delete this._jobWaiters[id];
                const bi = this._myBatchIds.indexOf(+id);
                if (bi !== -1) this._myBatchIds.splice(bi, 1);
                if (String(this.myJobId) === id) this.myJobId = null;
                w({ type: 'error', message: 'Lost connection during the job. Check the gallery for the result.' });
              }
            }
          }
          break;
        case 'queue':
          this.queue = ev.jobs; this.runningJob = ev.running;
          break;
        case 'status':
          this.applyState(ev);
          break;
        case 'progress':
          // Feeds the queue panel; the main bar only tracks THIS device's jobs.
          this.runProg = { step: ev.step, total: ev.total };
          if (ev.job === this.scanJob) {
            this.taggerStatus.rated = ev.step;
            this.taggerStatus.total = ev.total;
          }
          if (ev.job === this.myJobId || this._myBatchIds.includes(ev.job))
            this.progress = { step: ev.step, total: ev.total, cell: ev.cell, cells: ev.cells };
          break;
        case 'preview':
          if (ev.job === this.myJobId || this._myBatchIds.includes(ev.job))
            this.previewUrl = ev.image;
          break;
        case 'rated':
          // The AI tagger's verdict for a freshly saved output.
          if (ev.path) this._visionNsfw[ev.path] = { nsfw: !!ev.nsfw, rating: ev.rating };
          break;
        case 'done':
        case 'error':
        case 'cancelled': {
          const w = this._jobWaiters[ev.job];
          if (w) { delete this._jobWaiters[ev.job]; w(ev); }
          const bi = this._myBatchIds.indexOf(ev.job);
          if (bi !== -1) this._myBatchIds.splice(bi, 1);
          // Only when THIS job ends: a job queued behind it already moved
          // myJobId, and nulling it would stop its progress routing.
          if (ev.job === this.myJobId) this.myJobId = null;
          break;
        }
      }
    },

    // Submit a job; resolves on its terminal SSE event.
    async submitJob(url, payload) {
      const r = await fetchJSON(url, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      this.myJobId = r.job;
      return new Promise((resolve) => { this._jobWaiters[r.job] = resolve; });
    },

    // Submit N copies of a job. A pinned seed is offset by i per copy; -1 is
    // forwarded so each gets a fresh random. Progress routes through
    // _myBatchIds, not myJobId.
    async submitBatch(url, payload, count) {
      const baseSeed = payload.seed;
      const promises = [];
      try {
        for (let i = 0; i < count; i++) {
          const body = { ...payload };
          if (baseSeed !== -1 && baseSeed != null) body.seed = baseSeed + i;
          const r = await fetchJSON(url, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          });
          this._myBatchIds.push(r.job);
          promises.push(new Promise((resolve) => { this._jobWaiters[r.job] = resolve; }));
        }
      } catch (e) {
        // Cancel the jobs already enqueued, then surface the error.
        for (const id of [...this._myBatchIds]) {
          delete this._jobWaiters[id];
          try {
            await fetch('/api/cancel', {
              method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ job: id }),
            });
          } catch (_) { /* the worker still drops the job from its queue */ }
        }
        this._myBatchIds = [];
        throw e;
      }
      return promises;
    },

    leaveEditIfUnavailable() {
      if (this.mode === 'edit' && !this.editAvailable) this.mode = 't2i';
    },

    applyState(s) {
      this.status = s.status;
      this.modelLoaded = !!s.loaded;
      if (s.loaded_family !== undefined) this.loadedFamily = s.loaded_family;
      this.leaveEditIfUnavailable();
      if (s.last_seed !== undefined) this.lastSeed = s.last_seed;
      // Don't overwrite a selection the user is editing locally.
      if (s.load_form && !this.loadFormDirty) this.restoreLoadForm(s.load_form);
    },

    restoreLoadForm(f) {
      this.modelType = f.model_type;
      if (f.model_type === 'FLUX') this.fluxCheckpoint = f.checkpoint || '';
      else if (f.checkpoint) this.checkpoint = f.checkpoint;
      if (f.dit) this.dit = f.dit;
      if (f.vae) this.vae = f.vae;
      if (f.te) this.te = f.te;
      if (f.clip) this.clip = f.clip;
      if (f.model_type === 'Krea2') {
        this.krea2Variant = f.variant || this.inferKrea2Variant(f.dit);
        this.krea2Applied = true;   // the restored variant stands; don't reset the form to its defaults
      }
      if (f.model_type === 'MOSS') {
        this.mossApplied = true;
        this.mode = 't2i';
      }
      if (f.model_type === 'ZImage') this.zimageVariant = f.variant || this.inferZimageVariant(f.dit);
      if (f.offload) this.perf.offload = f.offload;
      this.perf.compile = !!f.compile;
      this.perf.cudaGraphs = !!f.cuda_graphs;
      this.perf.channelsLast = !!f.channels_last;
      this.perf.tf32 = !!f.tf32;
      this.perf.fp16Acc = !!f.fp16_accumulation;
      this.perf.vaeFp16 = !!f.vae_fp16;
      this.perf.fa2Attn = f.attention === 'fa2_turing';
      this.perf.int8Attn = f.attention === 'int8_turing';
      this.perf.fusedGlue = !!f.fused_glue;
      this.perf.int8 = !!f.int8;
      this.syncSampler();
      this.syncScheduler();
    },

    async refreshModels() {
      const m = await fetchJSON('/api/models');
      this.checkpoints = m.checkpoints; this.dits = m.dits;
      this.vaes = m.vaes; this.tes = m.tes; this.loras = m.loras;
      this.detailers = m.detailers || [];
      this.upscalers = m.upscalers || [];
      this.samplersSd = m.samplers_sd;
      this.samplersAnima = m.samplers_anima;
      this.samplersFlux = m.samplers_flux;
      this.samplersKrea2 = m.samplers_krea2;
      this.samplersMoss = m.samplers_moss;
      this.samplersZimage = m.samplers_zimage;
      this.schedulersSd = m.schedulers_sd;
      this.schedulersAnima = m.schedulers_anima;
      this.schedulersFlux = m.schedulers_flux;
      this.schedulersKrea2 = m.schedulers_krea2;
      this.schedulersMoss = m.schedulers_moss;
      this.schedulersZimage = m.schedulers_zimage;
      this.mossUncondSkip = m.moss_uncond_skip || [22];
      this.samplerGroups = m.sampler_groups || {};
      this.schedulerGroups = m.scheduler_groups || {};
      this.fileKinds = m.file_kinds || { checkpoints: {}, dits: {}, vaes: {}, tes: {} };
      this.paramTypes = m.xyz_param_types;
      this.recommendedOffload = m.recommended_offload || 'full';
      this.fa2Available = !!m.fa2_available;
      this.int8Available = !!m.int8_available;
      this.fusedGlueAvailable = !!m.fused_glue_available;
      this.int8WeightsAvailable = !!m.int8_weights_available;
      this.uiId = m.ui_id; this.diffId = m.diff_id;
      // The first fetch seeds every selector; a later Refresh only replaces
      // selections whose file vanished.
      const firstFetch = !this._modelsFetched;
      const lost = !firstFetch && !this.modelKnown;
      if (firstFetch) {
        this._modelsFetched = true;
        this.perf.offload = this.recommendedOffload;
        this.checkpoint = this.checkpointChoices[0];
        this.dit = this.ditChoices[0];
        this.vae = this.vaeChoices[0];
        this.te = this.teChoices[0];
        this.clip = this.teChoices[0];
        this.detail.models[0].model = this.detailerChoices[0];
      } else {
        const keep = (cur, list) => (list.includes(cur) ? cur : list[0]);
        this.checkpoint = keep(this.checkpoint, this.checkpointChoices);
        this.dit = keep(this.dit, this.ditChoices);
        this.vae = keep(this.vae, this.vaeChoices);
        this.te = keep(this.te, this.teChoices);
        // '' is a valid CLIP pick ("(none)", FLUX.2).
        if (this.clip !== '' && !this.teChoices.includes(this.clip)) this.clip = '';
        for (const dm of this.detail.models) dm.model = keep(dm.model, this.detailerChoices);
      }
      this.syncSampler();
      this.syncScheduler();
      // Hydrate from the server's load state last.
      this.applyState(m);
      // With nothing to restore, or the picked file gone, start from the
      // picker's first file so the family matches it.
      if (((firstFetch && !m.load_form) || lost) && this.modelItems.length) {
        this.pickModel(this.modelItems[0].value);
        if (firstFetch) this.loadFormDirty = false;
      }
    },

    // Pick the rack's main file; the family comes from its header unless given
    // ("Load as" for a file that wasn't recognized).
    pickModel(key, family) {
      const i = key.indexOf(':');
      const src = key.slice(0, i), name = key.slice(i + 1);
      const arch = this.fileArch(key);
      // An unrecognized checkpoint is most likely an SD .ckpt; an unrecognized
      // DiT keeps the DiT family in use.
      if (!family) {
        family = arch ? ARCHES[arch].family
          : src === 'ckpt' ? 'SD/SDXL'
          : SOURCES.dit.includes(this.modelType) ? this.modelType : 'Anima';
      }
      if (src === 'ckpt' && family === 'FLUX') this.fluxCheckpoint = name;
      else if (src === 'ckpt') this.checkpoint = name;
      else {
        this.dit = name;
        if (family === 'FLUX') this.fluxCheckpoint = '';
      }
      if (family !== this.modelType) this.setModelType(family);
      if (family === 'Krea2') this.onKrea2DitChange();
      if (family === 'ZImage') this.onZimageDitChange();
      this.loadFormDirty = true;
      this.pickCompanions();
      // FLUX.1 and FLUX.2 share a family; only FLUX.2 has the "flux2" schedule.
      this.syncScheduler();
    },

    // Swap VAE / text encoder / CLIP for files of a kind this model loads,
    // keeping a current pick that fits or that the header check couldn't place.
    pickCompanions() {
      const want = COMPANIONS[this.companionArch];
      if (!want) return;
      const pick = (cur, files, kinds, accepted) => {
        if (files.includes(cur) && (kinds[cur] == null || accepted.includes(kinds[cur]))) return cur;
        for (const k of accepted) {
          const f = files.find(n => kinds[n] === k);
          if (f) return f;
        }
        return cur;
      };
      this.vae = pick(this.vae, this.vaes, this.fileKinds.vaes, want.vae);
      this.te = pick(this.te, this.tes, this.fileKinds.tes, want.te);
      if (want.clip) this.clip = want.clip.length ? pick(this.clip, this.tes, this.fileKinds.tes, want.clip) : '';
    },

    // The Generate knobs and companions each family was last left with, so a
    // round trip (Anima -> Z-Image -> Anima) returns to them.
    rememberFamily(type) {
      const { sampler, scheduler, steps, cfg, shift, uncondSkip } = this.form;
      this.familyMemory[type] = { sampler, scheduler, steps, cfg, shift, uncondSkip, vae: this.vae, te: this.te };
    },

    recallFamily(type) {
      const m = this.familyMemory[type];
      if (!m) return false;
      const { vae, te, ...knobs } = m;
      Object.assign(this.form, knobs);
      if (this.vaes.includes(vae)) this.vae = vae;
      if (this.tes.includes(te)) this.te = te;
      return true;
    },

    setModelType(type) {
      if (type !== this.modelType) this.rememberFamily(this.modelType);
      this.modelType = type;
      this.loadFormDirty = true;
      const recalled = this.recallFamily(type);
      this.syncSampler();
      this.syncScheduler();
      // FLUX, Krea 2, MOSS-Image and Z-Image always stream their DiT; the others take the
      // backend's VRAM-based default.
      this.perf.offload = ['FLUX', 'Krea2', 'MOSS', 'ZImage'].includes(type) ? 'stream' : this.recommendedOffload;
      // channels_last only helps conv backbones (SD/SDXL UNet + VAE).
      this.perf.channelsLast = (type === 'SD/SDXL');
      // Block numbers don't carry between families: swap the other's default,
      // keep anything typed.
      if (type === 'Anima' && this.form.slgLayers === '24') this.form.slgLayers = '14';
      if (type === 'MOSS' && this.form.slgLayers === '14') this.form.slgLayers = '24';
      this.fitUncondSkip();
      if (recalled) return;
      if (type === 'Anima' && !this.animaApplied) {
        this.animaApplied = true;
        this.form.sampler = 'er_sde';
        this.form.steps = 30;
        this.form.cfg = 4.0;
        // shift=3 makes a given strength far noisier than SDXL's EDM; 0.4
        // over-regenerates faces.
        this.detail.strength = 0.25;
      }
      if (type === 'FLUX' && !this.fluxApplied) {
        // FLUX-dev defaults, applied once (cfg = distilled guidance)
        this.fluxApplied = true;
        this.form.sampler = 'euler';
        this.form.steps = 20;
        this.form.cfg = 3.5;
      }
      if (type === 'Krea2') {
        if (!this.krea2Applied) {
          this.krea2Applied = true;
          this.krea2Variant = this.inferKrea2Variant(this.dit);
          this.applyKrea2Defaults();
        }
      }
      if (type === 'MOSS') {
        if (!this.mossApplied) {
          this.mossApplied = true;
          this.applyMossDefaults();
        }
      }
      // No once-only flag: a restored load form doesn't reset the form, so the first
      // pick of Z-Image from another family would otherwise keep that family's knobs.
      if (type === 'ZImage') {
        this.zimageVariant = this.inferZimageVariant(this.dit);
        this.applyZimageDefaults();
      }
    },

    // The reference's settings: euler, 50 steps, CFG 3, its own schedule at
    // shift 5, and an empty negative prompt (the encoded empty template).
    applyMossDefaults() {
      this.form.sampler = 'euler';
      this.form.scheduler = 'moss';
      this.form.steps = 50;
      this.form.cfg = 3.0;
      this.form.shift = 5.0;
      this.form.neg = '';
      this.form.uncondSkip = this.mossUncondSkip.join(', ');
      this.form.slgScale = 0;
      this.form.slgStart = 0;
      this.form.slgStop = 1;
      this.syncSampler();
      this.syncScheduler();
    },

    // MOSS-Image's reference uncond skip must not carry over to Anima, where it is opt-in.
    fitUncondSkip() {
      if (this.modelType === 'Anima' && this.form.uncondSkip === this.mossUncondSkip.join(', ')) this.form.uncondSkip = '';
    },

    // A skip-blocks field as block indices ('' = none), or null when it isn't a
    // comma list of non-negative integers.
    parseSkipBlocks(value) {
      const text = String(value ?? '').trim();
      if (!text) return [];
      const parts = text.split(/[\s,]+/).filter(Boolean);
      return parts.every(t => /^\d+$/.test(t)) ? parts.map(Number) : null;
    },

    inferKrea2Variant(dit) {
      return /turbo/i.test(dit || '') ? 'turbo' : 'raw';
    },

    // Raw: 28 steps at CFG 5.5 (Krea's 4.5 + 1). Turbo is distilled: 8 steps, no CFG pass.
    applyKrea2Defaults() {
      const turbo = this.krea2Variant === 'turbo';
      this.form.sampler = 'euler';
      this.form.scheduler = 'krea2';
      this.form.steps = turbo ? 8 : 28;
      this.form.cfg = turbo ? 1.0 : 5.5;
      this.syncSampler();
      this.syncScheduler();
    },

    setKrea2Variant(v) {
      this.loadFormDirty = true;
      if (v === this.krea2Variant) return;
      this.krea2Variant = v;
      this.applyKrea2Defaults();
    },

    onKrea2DitChange() {
      this.setKrea2Variant(this.inferKrea2Variant(this.dit));
    },

    inferZimageVariant(dit) {
      return /turbo/i.test(dit || '') ? 'turbo' : 'base';
    },

    // Turbo is distilled: 8 steps, no CFG pass, shift 3. Base: 50 steps at CFG 5
    // (the reference's guidance 4 + 1), shift 6, with a negative prompt.
    applyZimageDefaults() {
      const turbo = this.zimageVariant === 'turbo';
      this.form.sampler = 'euler';
      this.form.scheduler = 'zimage';
      this.form.steps = turbo ? 8 : 50;
      this.form.cfg = turbo ? 1.0 : 5.0;
      this.form.shift = turbo ? 3.0 : 6.0;
      this.syncSampler();
      this.syncScheduler();
    },

    setZimageVariant(v) {
      this.loadFormDirty = true;
      if (v === this.zimageVariant) return;
      this.zimageVariant = v;
      this.applyZimageDefaults();
    },

    onZimageDitChange() {
      this.setZimageVariant(this.inferZimageVariant(this.dit));
    },

    syncSampler() {
      const list = this.samplers;
      if (!list.includes(this.form.sampler)) this.form.sampler = list[0];
    },

    syncScheduler() {
      const list = this.schedulers;
      if (!list.includes(this.form.scheduler)) this.form.scheduler = list[0];
    },

    // Distilled klein: 4 steps, euler, FLUX.2's own schedule. Once per klein file.
    applyKleinDefaults(dit) {
      if (!dit || this.kleinApplied === dit) return;
      this.kleinApplied = dit;
      this.form.steps = 4;
      this.form.sampler = 'euler';
      this.form.scheduler = 'flux2';
      this.syncSampler();
      this.syncScheduler();
    },

    async loadModel() {
      this.loadingModel = true;
      this.status = 'Loading…';
      const klein = this.isKleinDistilled ? this.dit : '';
      try {
        const body = {
          model_type: this.modelType,
          checkpoint: this.modelType === 'FLUX' ? this.fluxCheckpoint : this.checkpoint,
          dit: this.dit, vae: this.vae, te: this.te, clip: this.clip,
          offload: this.perf.offload,
          compile: this.perf.compile,
          cuda_graphs: this.perf.cudaGraphs && !['Krea2', 'MOSS', 'ZImage'].includes(this.modelType),
          channels_last: this.perf.channelsLast,
          tf32: this.perf.tf32,
          fp16_accumulation: this.perf.fp16Acc,
          vae_fp16: this.perf.vaeFp16,
          // int8 only applies to the DiT families (head_dim 128).
          attention: this.modelType !== 'SD/SDXL' && this.perf.int8Attn ? 'int8_turing'
            : this.perf.fa2Attn ? 'fa2_turing' : 'sdpa',
          fused_glue: this.perf.fusedGlue && this.modelType === 'Anima',
          int8: this.perf.int8 && ['Anima', 'Krea2', 'MOSS', 'ZImage'].includes(this.modelType),
          variant: this.modelType === 'Krea2' ? this.krea2Variant
            : this.modelType === 'ZImage' ? this.zimageVariant : null,
        };
        // Queued like any job; the server broadcasts the new state everywhere.
        const ev = await this.submitJob('/api/load', body);
        if (ev.type === 'done') {
          this.status = ev.status;
          this.modelLoaded = !!ev.loaded;
          this.leaveEditIfUnavailable();
          // Our selection is now the loaded form, so broadcasts may sync again.
          if (this.modelLoaded) {
            this.loadFormDirty = false;
            this.applyKleinDefaults(klein);
            this.rackOpen = false;
          }
          if (!this.modelLoaded) this.flash(ev.status);
        } else if (ev.type === 'cancelled') {
          this.status = 'Load cancelled';
        } else if (ev.type === 'error') {
          this.status = 'Error: ' + ev.message;
          this.flash(ev.message);
        }
      } catch (e) {
        this.status = 'Error: ' + e;
        this.flash('' + e);
      } finally {
        this.loadingModel = false;
      }
    },

    // ── files ───────────────────────────────────────────────────
    onFile(evt, key) { this.readImage(evt.target.files[0], key); },
    onDrop(evt, key) { this.dragKey = null; this.readImage(evt.dataTransfer.files[0], key); },
    readImage(f, key) {
      if (!f) return;
      // Drops bypass the input's accept filter.
      if (f.type && !f.type.startsWith('image/')) { this.flash('Not an image file'); return; }
      const r = new FileReader();
      r.onload = () => {
        this[key] = r.result;
        if (key === 'inputImage') this.syncOutputSize(r.result);
      };
      r.readAsDataURL(f);
    },

    // ── Edit mode references ────────────────────────────────────
    imageSize(dataUrl) {
      return new Promise((res, rej) => {
        const img = new Image();
        img.onload = () => res([img.naturalWidth, img.naturalHeight]);
        img.onerror = rej;
        img.src = dataUrl;
      });
    },

    // The first reference sets the output size, as the engine does when it is unset.
    syncRefSize() {
      if (!this.refImages.length) return;
      this.imageSize(this.refImages[0]).then(([w, h]) => {
        [this.form.width, this.form.height] = flux2RefSize(w, h);
      }).catch(() => {});
    },

    async addRefs(files) {
      const room = MAX_REFS - this.refImages.length;
      const picked = [...files].filter(f => !f.type || f.type.startsWith('image/'));
      if (picked.length < files.length) this.flash('Not an image file');
      if (picked.length > room) this.flash(`Up to ${MAX_REFS} reference images`);
      const urls = await Promise.all(picked.slice(0, Math.max(room, 0)).map(f => new Promise((res, rej) => {
        const r = new FileReader();
        r.onload = () => res(r.result);
        r.onerror = rej;
        r.readAsDataURL(f);
      })));
      const wasEmpty = !this.refImages.length;
      for (const url of urls) {
        const [w, h] = await this.imageSize(url);
        if (w < 64 || h < 64) { this.flash('Reference image too small (min 64 px)'); continue; }
        if (Math.max(w / h, h / w) > 8) { this.flash('Reference image aspect ratio too extreme (max 8:1)'); continue; }
        if (this.refImages.length < MAX_REFS) this.refImages.push(url);
      }
      if (wasEmpty) this.syncRefSize();
    },

    onRefFiles(evt) {
      this.addRefs(evt.target.files);
      evt.target.value = '';
    },
    onRefDrop(evt) {
      this.dragKey = null;
      this.addRefs(evt.dataTransfer.files);
    },
    removeRef(i) {
      this.refImages.splice(i, 1);
      if (i === 0) this.syncRefSize();
    },

    // Match the output size to the source, rounded to ×8, so it isn't stretched.
    syncOutputSize(dataUrl) {
      const img = new Image();
      img.onload = () => {
        const r8 = n => Math.max(8, Math.round(n / 8) * 8);
        this.form.width = r8(img.naturalWidth);
        this.form.height = r8(img.naturalHeight);
      };
      img.src = dataUrl;
    },

    // ── inpaint mask painting ───────────────────────────────────
    // The offscreen `_mask` buffer is the source of truth (opaque white where
    // masked); the visible canvas is always base + orange-tinted mask, so every
    // tool just mutates `_mask` and redraws. Export flattens it onto black.
    // Buffers hang off the canvas element so Alpine never proxies them.
    initMask(c) {
      if (!c || !this.inputImage) return;
      const img = new Image();
      img.onload = () => {
        c.width = img.naturalWidth;
        c.height = img.naturalHeight;
        const blank = (w, h) => {
          const x = document.createElement('canvas');
          x.width = w; x.height = h;
          return x;
        };
        c._mask = blank(img.naturalWidth, img.naturalHeight);
        c._tint = blank(img.naturalWidth, img.naturalHeight);
        c._base = img;
        c._painting = false;
        c._dragging = false;
        c._undo = [];
        this.redrawMask(c);
        this.applyMaskZoom();
      };
      img.src = this.inputImage;
    },

    toggleMaskMax() {
      this.maskMax = !this.maskMax;
      this.maskZoom = 1;
      this.$nextTick(() => this.applyMaskZoom());
    },
    zoomMask(d) {
      this.maskZoom = Math.min(4, Math.max(1, Math.round((this.maskZoom + d) * 100) / 100));
      this.applyMaskZoom();
    },
    // Maximized: fit-to-viewport base × zoom; the stage scrolls to pan.
    applyMaskZoom() {
      const c = this.$refs.maskCanvas;
      if (!c || !c._base) return;
      if (!this.maskMax) { c.style.width = ''; c.style.height = ''; return; }
      const stage = c.parentElement;
      if (!stage) return;
      const aspect = c.width / c.height;
      const fit = Math.min(stage.clientWidth, stage.clientHeight * aspect);
      const w = fit * this.maskZoom;
      c.style.width = w + 'px';
      c.style.height = (w / aspect) + 'px';
    },

    redrawMask(c) {
      const ctx = c.getContext('2d');
      ctx.clearRect(0, 0, c.width, c.height);
      ctx.drawImage(c._base, 0, 0);
      const t = c._tint, tctx = t.getContext('2d');
      tctx.clearRect(0, 0, t.width, t.height);
      tctx.drawImage(c._mask, 0, 0);
      tctx.globalCompositeOperation = 'source-in';
      tctx.fillStyle = '#e8a065';
      tctx.fillRect(0, 0, t.width, t.height);
      tctx.globalCompositeOperation = 'source-over';
      ctx.save();
      ctx.globalAlpha = 0.5;
      ctx.drawImage(t, 0, 0);
      ctx.restore();
    },

    maskDown(e) {
      const c = e.currentTarget;
      if (!c._mask) return;
      // Capture the pointer so a stroke can run off the canvas edge.
      try { c.setPointerCapture(e.pointerId); } catch (_) {}
      const p = this.maskPos(c, e);
      if (this.maskTool === 'rect') {
        c._dragging = true;
        c._dragStart = p;
      } else {
        this.pushUndo(c);
        c._painting = true;
        c._last = p;
        this.paintSeg(c, p, p);
      }
    },
    maskMove(e) {
      const c = e.currentTarget;
      const p = this.maskPos(c, e);
      if (c._dragging) {
        this.redrawMask(c);
        const ctx = c.getContext('2d');
        ctx.fillStyle = 'rgba(232,160,101,0.5)';
        ctx.fillRect(c._dragStart.x, c._dragStart.y, p.x - c._dragStart.x, p.y - c._dragStart.y);
      } else if (c._painting) {
        this.paintSeg(c, c._last, p);
        c._last = p;
        this.strokeBrushRing(c, p);
      } else if (this.maskTool !== 'rect' && c._mask) {
        // Hover preview of the brush footprint.
        this.redrawMask(c);
        this.strokeBrushRing(c, p);
      }
    },
    // Clear the hover ring on leave (strokes and drags repaint themselves).
    maskLeave(e) {
      const c = e.currentTarget;
      if (c._mask && !c._painting && !c._dragging) this.redrawMask(c);
    },
    // Brush ring in canvas coordinates; a dark halo under a light ring keeps it
    // visible over the image and the mask tint.
    strokeBrushRing(c, p) {
      const rect = c.getBoundingClientRect();
      const scale = rect.width ? c.width / rect.width : 1; // canvas px per display px
      const ctx = c.getContext('2d');
      ctx.save();
      ctx.beginPath();
      ctx.arc(p.x, p.y, this.maskBrush / 2, 0, Math.PI * 2);
      ctx.lineWidth = 2 * scale;
      ctx.strokeStyle = 'rgba(0,0,0,0.65)';
      ctx.stroke();
      ctx.lineWidth = 1 * scale;
      ctx.strokeStyle = 'rgba(255,255,255,0.95)';
      ctx.stroke();
      ctx.restore();
    },
    maskUp(e) {
      const c = e.currentTarget;
      if (c._dragging) {
        c._dragging = false;
        this.fillRectMask(c, c._dragStart, this.maskPos(c, e));
      }
      c._painting = false;
    },

    maskPos(c, e) {
      const r = c.getBoundingClientRect();
      return {
        x: (e.clientX - r.left) * (c.width / r.width),
        y: (e.clientY - r.top) * (c.height / r.height),
      };
    },
    paintSeg(c, a, b) {
      const mctx = c._mask.getContext('2d');
      mctx.save();
      mctx.globalCompositeOperation = this.maskTool === 'eraser' ? 'destination-out' : 'source-over';
      mctx.strokeStyle = '#fff';
      mctx.lineWidth = this.maskBrush;
      mctx.lineCap = 'round';
      mctx.lineJoin = 'round';
      mctx.beginPath();
      mctx.moveTo(a.x, a.y);
      mctx.lineTo(b.x, b.y);
      mctx.stroke();
      mctx.restore();
      this.redrawMask(c);
    },
    fillRectMask(c, a, b) {
      const w = Math.abs(b.x - a.x), h = Math.abs(b.y - a.y);
      if (!w || !h) { this.redrawMask(c); return; }
      this.pushUndo(c);
      const mctx = c._mask.getContext('2d');
      mctx.fillStyle = '#fff';
      mctx.fillRect(Math.min(a.x, b.x), Math.min(a.y, b.y), w, h);
      this.redrawMask(c);
    },
    // Snapshot the mask before a mutating op. The first snapshot of a chain is
    // the empty mask, so painted-ness is read from the buffer, never the stack.
    pushUndo(c) {
      const mctx = c._mask.getContext('2d');
      c._undo.push(mctx.getImageData(0, 0, c._mask.width, c._mask.height));
      if (c._undo.length > 30) c._undo.shift();
    },
    undoMask() {
      const c = this.$refs.maskCanvas;
      if (!c || !c._undo || !c._undo.length) return;
      c._mask.getContext('2d').putImageData(c._undo.pop(), 0, 0);
      this.redrawMask(c);
    },
    invertMask() {
      const c = this.$refs.maskCanvas;
      if (!c || !c._mask) return;
      this.pushUndo(c);
      const m = c._mask, mctx = m.getContext('2d');
      const inv = document.createElement('canvas');
      inv.width = m.width; inv.height = m.height;
      const ictx = inv.getContext('2d');
      ictx.fillStyle = '#fff';
      ictx.fillRect(0, 0, inv.width, inv.height);
      ictx.globalCompositeOperation = 'destination-out';
      ictx.drawImage(m, 0, 0);
      mctx.clearRect(0, 0, m.width, m.height);
      mctx.drawImage(inv, 0, 0);
      this.redrawMask(c);
    },
    clearMask() {
      const c = this.$refs.maskCanvas;
      if (!c || !c._base) return;
      this.pushUndo(c);
      c._mask.getContext('2d').clearRect(0, 0, c._mask.width, c._mask.height);
      this.redrawMask(c);
    },
    // Flatten onto black: the white-on-black PNG the engine expects.
    exportMask() {
      const c = this.$refs.maskCanvas;
      if (!c || !c._mask) return null;
      const o = document.createElement('canvas');
      o.width = c._mask.width; o.height = c._mask.height;
      const octx = o.getContext('2d');
      octx.fillStyle = '#000';
      octx.fillRect(0, 0, o.width, o.height);
      octx.drawImage(c._mask, 0, 0);
      return o.toDataURL('image/png');
    },

    // One alpha scan of `_mask` is the source of truth for coverage (erase to
    // empty, undo, invert all change it); a few ms on a 2K canvas.
    maskHasCoverage(c) {
      const m = c && c._mask;
      if (!m) return false;
      const d = m.getContext('2d').getImageData(0, 0, m.width, m.height).data;
      for (let i = 3; i < d.length; i += 4) if (d[i] > 128) return true;
      return false;
    },

    // ── auto-growing textareas ──────────────────────────────────
    autogrow(el) {
      if (!el || el.offsetParent === null) return;   // hidden
      // The prompt box stretches to fill its pane; measure it unstretched, and
      // keep the pane where it was while the box is briefly short.
      const pane = el.closest('.pane'), top = pane && pane.scrollTop;
      el.style.flex = 'none';
      el.style.height = 'auto';
      el.style.height = el.scrollHeight + el.offsetHeight - el.clientHeight + 'px';
      el.style.flex = '';
      if (pane) pane.scrollTop = top;
    },
    resizeTextareas() {
      this.$nextTick(() => {
        this.$root.querySelectorAll('textarea.autosize').forEach((el) => this.autogrow(el));
      });
    },

    // ── <lora:…> autocomplete ───────────────────────────────────
    // Typing `<` lists LoRAs, filtered by the fragment after the last unclosed
    // `<` (past an optional `lora:`); picking one inserts `<lora:name:1.0>`. The
    // dropdown hides the .safetensors suffix.
    loraLabel(name) {
      return name.replace(/\.safetensors$/i, '');
    },
    // Used by the prompt (default) and the X/Y/Z Prompt S/R fields, which pass
    // {key, set} to write back to the axis text.
    loraAutocomplete(el, opts) {
      const o = opts || { key: 'prompt', set: (v) => { this.form.prompt = v; } };
      const before = el.value.slice(0, el.selectionStart);
      const lt = before.lastIndexOf('<');
      const m = lt === -1 ? null : before.slice(lt + 1).match(/^(?:lora:)?([^:>]*)$/i);
      if (!m) { this.loraAC.open = false; return; }
      const frag = m[1];
      const items = this.loras.filter((n) => n.toLowerCase().includes(frag.toLowerCase()));
      if (!items.length) { this.loraAC.open = false; return; }
      Object.assign(this.loraAC, {
        open: true, items, index: 0, start: lt, key: o.key, el,
        set: o.set, wrap: (n) => `<lora:${n}:1.0>`,
      });
    },
    loraKeydown(e) {
      const ac = this.loraAC;
      if (!ac.open) return;
      const n = ac.items.length;
      if (e.key === 'ArrowDown') { e.preventDefault(); ac.index = (ac.index + 1) % n; }
      else if (e.key === 'ArrowUp') { e.preventDefault(); ac.index = (ac.index - 1 + n) % n; }
      else if (e.key === 'Enter' || e.key === 'Tab') { e.preventDefault(); this.applyLora(ac.items[ac.index]); }
      else if (e.key === 'Escape') { e.preventDefault(); ac.open = false; }
    },

    // Ctrl/Cmd+Enter generates, unless the LoRA autocomplete is open; other
    // keys go to loraKeydown.
    promptKeydown(e) {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        if (this.loraAC.open) return;
        e.preventDefault();
        if (!this.busy) this.runGenerate();
        return;
      }
      this.loraKeydown(e);
    },
    applyLora(name) {
      const ac = this.loraAC;
      const el = ac.el;
      const before = el.value.slice(0, ac.start);
      const after = el.value.slice(el.selectionStart);
      const insert = ac.wrap(name);
      ac.set(before + insert + after);
      ac.open = false;
      this.$nextTick(() => {
        const caret = before.length + insert.length;
        el.focus();
        el.setSelectionRange(caret, caret);
        if (el.tagName === 'TEXTAREA') this.autogrow(el);
      });
    },

    // The Add LoRA picker: put the tag at the end of the prompt.
    addLora(name) {
      const p = this.form.prompt.trimEnd();
      this.form.prompt = p + (p ? ' ' : '') + `<lora:${this.loraLabel(name)}:1.0>`;
      this.resizeTextareas();
    },

    // ── generate ────────────────────────────────────────────────
    // ── timeline ────────────────────────────────────────────────
    // Step i runs at timelineSigmas[i]. A row covers steps p <= i < q; `from` and
    // `to` are its draggable ends and write the same fields the form does.
    get timelineShown() { return this.timelineOpen && this.slgAvailable && !this.sweeping; },
    get timelineSteps() { return Math.max(0, this.timelineSigmas.length - 1); },
    get timelineQuery() {
      const f = this.form, s = this.settings;
      const strength = this.mode === 'i2i' || this.mode === 'inpaint' ? f.strength : 1;
      return new URLSearchParams({
        family: this.modelType, scheduler: f.scheduler, steps: f.steps, shift: f.shift,
        width: f.width, height: f.height, strength,
        knobs: [s.beta_alpha, s.beta_beta, s.lq_threshold],   // read by the server; here so a change refetches
      }).toString();
    },
    loadTimeline(query) {
      clearTimeout(this._tlTimer);
      this._tlTimer = setTimeout(async () => {
        try { this.timelineSigmas = (await fetchJSON('/api/schedule?' + query)).sigmas; }
        catch (e) { this.timelineSigmas = []; }
      }, 100);
    },
    // One tick per stop, then the curve through them.
    get timelineTicks() { return this.timelineSigmas.map((s, i) => `M${i} 1V${1 - s}`).join(''); },
    get timelineCurve() { return this.timelineSigmas.map((s, i) => `${i ? 'L' : 'M'}${i} ${1 - s}`).join(''); },
    get timelineBands() {
      if (this.modelType !== 'Anima') return [];
      return [{ name: 'Layout', at: 0 }, { name: 'Shapes', at: this.tlStop(0.95) }, { name: 'Detail', at: this.tlStop(0.3) }];
    },
    // The first step at or below a noise level.
    tlStop(sigma) { return Math.max(0, this.timelineSigmas.findIndex((s) => s <= sigma)); },
    get timelineRows() {
      const n = this.timelineSteps, f = this.form, s = this.settings, anima = this.modelType === 'Anima';
      if (!n) return [];
      const end = (obj, key, kind, min = 0, max = 1) => ({
        get: () => obj[key],
        set: (k) => { obj[key] = Math.min(max, Math.max(min, this.tlValue(k, kind))); },
      });
      // Python's round(), which the engine places CFG's step fractions with.
      const even = (x) => (x % 1 === 0.5 ? 2 * Math.round(x / 2) : Math.round(x));
      const first = (share) => { for (let i = 0; i < n; i++) if (i / n >= share) return i; return n; };
      const cfg = anima && s.cfg_interval_unit === 'sigma'
        ? { p: this.tlStop(s.cfg_sigma_hi), q: this.tlStop(s.cfg_sigma_lo),
            from: end(s, 'cfg_sigma_hi', 'sigma'), to: end(s, 'cfg_sigma_lo', 'sigma') }
        : { p: even(s.cfg_interval_start * n), q: even(s.cfg_interval_end * n),
            from: end(s, 'cfg_interval_start', 'share'), to: end(s, 'cfg_interval_end', 'share') };
      const slg = this.slgBySigma
        ? { p: this.tlStop(f.slgSigmaHi), q: this.tlStop(f.slgSigmaLo),
            from: end(f, 'slgSigmaHi', 'sigma'), to: end(f, 'slgSigmaLo', 'sigma') }
        : { p: first(f.slgStart), q: first(f.slgStop),
            from: end(f, 'slgStart', 'share'), to: end(f, 'slgStop', 'share') };
      const uncond = this.parseSkipBlocks(f.uncondSkip)?.length, on = this.guidanceActive.includes('SLG');
      const rows = [
        { key: 'cfg', name: 'CFG', on: f.cfg > 1, text: 'Scale ' + f.cfg, ...cfg },
        { key: 'slg', name: 'SLG', on: on || !!uncond, ...slg,
          text: [on && `Scale ${f.slgScale}, blocks ${f.slgLayers}`, uncond && `Uncond skip ${f.uncondSkip}`].filter(Boolean).join(' · ') || 'Off' },
      ];
      if (anima && f.fdgOn) rows.push({ key: 'fdg', name: 'Frequency', on: true, text: 'Coarse CFG × ' + f.fdgLow, p: Math.max(cfg.p, this.tlStop(0.9 - 1e-6)), q: cfg.q });
      if (anima && f.lowresOn) rows.push({ key: 'lowres', name: 'Half-res', on: true, text: 'Until σ ' + f.lowresSigma, p: 0, q: this.tlStop(f.lowresSigma - 1e-6), to: end(f, 'lowresSigma', 'sigma', 0.8, 0.99) });
      if (anima && f.teacacheOn) rows.push({ key: 'tea', name: 'TeaCache', on: true, text: 'Threshold ' + f.teacache, p: 0, q: this.tlStop(f.teacacheFloor - 1e-6) || n, to: end(f, 'teacacheFloor', 'sigma') });
      if (f.forecastOn) rows.push({ key: 'ewma', name: 'EWMA', on: true, text: Math.round(f.forecastRatio * 100) + '% of steps', p: Math.max(1, this.tlStop(f.forecastSigma - 1e-6)), q: n - 1, from: end(f, 'forecastSigma', 'sigma', 0.3, 0.95) });
      return rows;
    },
    // The value that puts an end before step k: between the two stops, so the
    // step it lands on is never a rounding question.
    tlValue(k, kind) {
      const a = this.timelineSigmas, n = this.timelineSteps;
      if (kind === 'share') return k === 0 ? 0 : k === n ? 1 : +((k - 0.25) / n).toFixed(3);
      if (k === 0) return 1;
      if (k === n) return 0;
      const mid = (a[k - 1] + a[k]) / 2;
      for (let d = 3; d < 7; d++) {
        const v = +mid.toFixed(d);
        if (v > a[k] && v < a[k - 1]) return v;
      }
      return mid;
    },
    tlAt(e) {
      const r = this.$refs.tlTrack.getBoundingClientRect();
      return (e.clientX - r.left) / r.width * this.timelineSteps;
    },
    tlDown(e, row, which) {
      e.target.setPointerCapture(e.pointerId);
      this._tl = { key: row.key, which, x: this.tlAt(e), p: row.p, q: row.q, moved: false };
    },
    tlMove(e) {
      const d = this._tl;
      if (!d) return;
      const row = this.timelineRows.find((r) => r.key === d.key), n = this.timelineSteps;
      const by = Math.round(this.tlAt(e) - d.x);
      let { p, q } = d;
      if (d.which === 'from') p = Math.max(0, Math.min(q - 1, p + by));
      else if (d.which === 'to') q = Math.min(n, Math.max(p + 1, q + by));
      else { const k = Math.max(-p, Math.min(n - q, by)); p += k; q += k; }
      this.tlSet(row, p, q);
      d.moved ||= p !== d.p || q !== d.q;
    },
    // Only an end that changed step is written, so the other keeps its value.
    tlSet(row, p, q) {
      if (row.from && p !== row.p) row.from.set(p);
      if (row.to && q !== row.q) row.to.set(q);
    },
    tlUp() {
      const d = this._tl;
      this._tl = null;
      if (d?.moved && d.key === 'cfg') this.saveSettings();   // the CFG window lives in Settings
    },
    tlNudge(row, which, by) {
      const p = which === 'from' ? Math.max(0, Math.min(row.q - 1, row.p + by)) : row.p;
      const q = which === 'to' ? Math.min(this.timelineSteps, Math.max(row.p + 1, row.q + by)) : row.q;
      if (p === row.p && q === row.q) return;
      this.tlSet(row, p, q);
      if (row.key === 'cfg') this.saveSettings();
    },

    needModel() {
      this.flash('Load a model first');
      setTimeout(() => { this.rackOpen = true; });   // after click.outside has closed it
    },

    // ── session runs ────────────────────────────────────────────
    addResult(r) {
      if (this.session.some((b) => b.url === r.url)) return;
      r.at = new Date().toTimeString().slice(0, 5);
      this.session = [r, ...this.session].slice(0, 60);
      this.readSettings(this.session[0]);
    },
    // The image's own metadata, so upscales and extension results compare too.
    async readSettings(b) {
      let r = {};
      try { if (b.path) r = await fetchJSON('/api/metadata?path=' + encodeURIComponent(b.path)); }
      catch (e) { /* listed without settings */ }
      b.fields = r.fields || {};
      b.settings = r.settings || [];
    },
    // Consecutive results that differ only by seed, titled by what changed since
    // the generation before them.
    get runs() {
      const runs = [];
      for (const b of this.session) {
        const key = b.settings ? JSON.stringify(b.settings) : b.url;
        if (runs.length && runs[runs.length - 1].key === key) runs[runs.length - 1].images.push(b);
        else runs.push({ key, settings: b.settings || [], images: [b] });
      }
      runs.forEach((r, i) => {
        const val = (label) => (r.settings.find((s) => s.label === label) || {}).value;
        const base = runs.slice(i + 1).find((o) => this.isGeneration(o.settings));
        r.id = r.images[r.images.length - 1].url;
        r.full = this.isGeneration(r.settings);
        r.changes = base && r.settings.length ? this.settingChanges(r.settings, base.settings) : [];
        r.title = !r.settings.length ? (r.images[0].settings ? 'No settings saved' : '')
          : base ? 'Same settings'
          : r.full ? `${val('Sampler')}, ${val('Scheduler')}, ${val('Steps')} steps`
          : ['Upscaler', 'Detailer'].filter(val).map((l) => `${l} ${val(l)}`).join(', ');
        r.text = r.changes.map((c) => `${c.label}: ${c.a}${c.b && ` (was ${c.b})`}`).join('\n') || r.title;
        r.when = r.images[0].at + (this.runSeconds(r.images[0]) && ` · ${this.runSeconds(r.images[0])} s`);
      });
      return runs;
    },
    // A standalone upscale or detailer pass records no Size.
    isGeneration(settings) { return settings.some((s) => s.label === 'Size'); },
    runSeconds(b) {
      const m = /inference: ([\d.]+)s/.exec(b.info || '');
      return m ? (+m[1]).toFixed(1) : '';
    },
    // [{label, a, b}] for every setting that differs between two settings lists.
    settingChanges(a, b) {
      const A = new Map(a.map((s) => [s.label, s])), B = new Map(b.map((s) => [s.label, s]));
      const partial = !this.isGeneration(a) || !this.isGeneration(b);
      const isPrompt = (label) => label === 'Prompt' || label === 'Negative prompt';
      const rows = [];
      for (const label of new Set([...A.keys(), ...B.keys()])) {
        const x = A.get(label), y = B.get(label);
        if (x && y && x.value === y.value) continue;
        if (partial && isPrompt(label) && !(x && y)) continue;   // an upscale's own prompt, often empty
        if (isPrompt(label)) {
          rows.push({ label, ...this.promptChanges(x ? x.value : '', y ? y.value : '') });
        } else if ((x && y) || !((x || y).sub || (partial && label !== 'Upscaler' && label !== 'Detailer'))) {
          rows.push({ label, a: x ? x.value : 'off', b: y ? y.value : 'off' });
        }
      }
      return rows.sort((p, q) => isPrompt(p.label) - isPrompt(q.label));
    },
    // Only the tags or sentences one side has and the other lacks.
    promptChanges(a, b) {
      const parts = (t) => t.split(/[,\n]|\.\s/).map((p) => p.trim()).filter(Boolean);
      const A = parts(a), B = parts(b);
      const only = (p, q) => p.filter((t) => !q.includes(t)).join(', ');
      return only(A, B) || only(B, A) ? { a: only(A, B), b: only(B, A) } : { a: 'reordered', b: '' };
    },
    async useRun(r) {
      const { seed, ...fields } = r.images[0].fields;
      // The metadata leaves out what was off.
      this.applyFields({ teacacheOn: false, deepcacheOn: false, ...fields });
      this.detail.enabled = !!fields.detailer;
      this.upscale.enabled = !!fields.upscale;
      this.resizeTextareas();
      const model = (r.settings.find((s) => s.label === 'Model') || {}).value;
      const set = (r.settings.find((s) => s.set) || {}).set;
      if (set && this.modelType !== 'FLUX' && Object.keys(set).some((k) => this.settings[k] !== set[k])) {
        Object.assign(this.settings, set);
        await this.saveSettings();
      }
      this.flash('Settings loaded' + (model && model !== this.modelText.split('/').pop() ? `. That run used ${model}` : ''));
    },

    // ── compare ─────────────────────────────────────────────────
    get compared() {
      if (!this.compareUrl || this.sweeping || !this.resultUrl || this.compareUrl === this.resultUrl) return null;
      return this.session.find((b) => b.url === this.compareUrl) || null;
    },
    setCompare(on) {
      const i = this.session.findIndex((b) => b.url === this.resultUrl);
      const b = on && (this.session[i + 1] || this.session[i - 1]);
      this.compareUrl = b ? b.url : null;
      this.wipe = 50;
      this.genReveal = false;
      this.pane = 'image';
    },
    // Comparing, a click picks the right side; the shown result stays.
    pickResult(b) {
      if (!this.compared) this.showResult(b);
      else if (b.url !== this.resultUrl) { this.compareUrl = b.url; this.genReveal = false; }
    },
    get compareRows() {
      const a = this.session.find((b) => b.url === this.resultUrl), b = this.compared;
      if (!a || !b) return [];
      const rows = this.settingChanges(a.settings || [], b.settings || []);
      if (a.seed !== b.seed) rows.push({ label: 'Seed', a: a.seed, b: b.seed });
      if (this.runSeconds(a) && this.runSeconds(b)) rows.push({ label: 'Time', a: this.runSeconds(a) + ' s', b: this.runSeconds(b) + ' s' });
      return rows;
    },
    keepResult() {
      if (!this.resultUrl) return;
      this.pane = 'image';
      this.addResult({
        url: this.resultUrl, path: this.resultPath, seed: this.lastSeed, info: this.info,
        nsfw: this._promptNsfw[this.resultPath],
      });
    },
    showResult(b) {
      this.resultUrl = b.url;
      this.resultPath = b.path;
      this.lastSeed = b.seed;
      this.info = b.info;
      this.genReveal = false;
    },
    async resultToMode(mode) {
      this.selectImage({ url: this.resultUrl, path: this.resultPath });
      await this.sendToMode(mode);
    },

    runGenerate() {
      return this.sweeping ? this.generateXyz() : this.generate();
    },

    // The skip-layer payload fields Generate and X/Y/Z share, or null after
    // flashing what is wrong.
    skipFields() {
      let uncondSkip = null;
      let slgLayers = [];
      if (this.slgAvailable) {
        uncondSkip = this.parseSkipBlocks(this.form.uncondSkip);
        if (uncondSkip === null) { this.flash('Uncond skip blocks: use block numbers like 22 or 22, 30'); return null; }
      }
      if (this.slgAvailable) {
        slgLayers = this.parseSkipBlocks(this.form.slgLayers);
        if (slgLayers === null) { this.flash('SLG blocks: use block numbers like 24 or 24, 30'); return null; }
        if (!this.slgBySigma && this.form.slgStart > this.form.slgStop) { this.flash('Skip window: start must not exceed stop'); return null; }
        if (this.slgBySigma && !(Number.isFinite(this.form.slgSigmaLo) && this.form.slgSigmaLo < this.form.slgSigmaHi)) { this.flash('Skip window: "Down to σ" must be below "From σ"'); return null; }
      }
      return {
        uncond_skip_layers: uncondSkip,
        slg_layers: slgLayers, slg_scale: this.form.slgScale,
        slg_start: this.form.slgStart, slg_stop: this.form.slgStop,
        slg_sigma_lo: this.slgBySigma ? this.form.slgSigmaLo : null,
        slg_sigma_hi: this.slgBySigma ? this.form.slgSigmaHi : null,
        lowres_sigma: this.modelType === 'Anima' && this.form.lowresOn ? this.form.lowresSigma : 0,
        lowres_calibrated: this.modelType === 'Anima' && this.form.lowresCal,
        fdg_low: this.modelType === 'Anima' && this.form.fdgOn ? this.form.fdgLow : 1.0,
        reward_negative: this.isRewardSampler && this.form.rewardNeg,
        reward_fast_read: this.isRewardSampler && this.form.rewardFast,
        forecast_ratio: this.form.forecastOn ? this.form.forecastRatio : 0,
        forecast_sigma: this.form.forecastSigma,
      };
    },

    async generate() {
      // A load in flight is fine: the job queues behind it.
      if (!this.modelLoaded && !this.loadingModel) { this.needModel(); return; }
      const skip = this.skipFields();
      if (!skip) return;
      if (this.modelType === 'Anima' && this.form.teacacheOn && skip.slg_scale > 0 && skip.slg_layers.length) {
        this.flash('SLG is incompatible with TeaCache: set the SLG scale to 0 or disable TeaCache');
        return;
      }
      if (this.refAttnShown && this.refAttnImage && this.form.teacacheOn) {
        this.flash('The reference image is incompatible with TeaCache: clear it or disable TeaCache');
        return;
      }
      if (this.mode === 'i2i' && !this.inputImage) { this.flash('Provide an input image'); return; }
      if (this.mode === 'edit' && !this.refImages.length) { this.flash('Add a reference image'); return; }
      if (this.mode === 'inpaint') {
        if (!this.inputImage) { this.flash('Provide an input image'); return; }
        if (!this.maskHasCoverage(this.$refs.maskCanvas)) {
          this.flash('Paint a mask over the image');
          return;
        }
        this.maskImage = this.exportMask();
      }
      this.busy = true;
      this.cancelling = false;
      this.progress = { step: 0, total: 0 };
      this.previewUrl = null;
      this.info = '';
      this.pane = 'image';
      try {
        // Calibrate OSS for this steps/size/shift on first use, then generate,
        // under one click. The status is re-checked fresh.
        if (this.needsOss()) {
          await this.checkOssStatus();
          if (this.ossCalibrated === false) {
            if (!await this._streamCalibrate()) return;
            this.progress = { step: 0, total: 0 };
          }
        }
        const payload = {
          mode: this.mode,
          prompt: this.form.prompt, neg: this.form.neg,
          sampler: this.form.sampler, scheduler: this.form.scheduler,
          steps: this.form.steps, cfg: this.form.cfg, seed: this.form.seed,
          width: this.form.width, height: this.form.height,
          strength: this.form.strength, shift: this.form.shift,
          teacache: this.form.teacacheOn ? this.form.teacache : 0,
          teacache_calibrated: this.form.teacacheCalibrated,
          teacache_forecast: this.form.teacacheForecast,
          teacache_rule: this.form.teacacheRule,
          teacache_sigma_floor: this.form.teacacheFloor,
          deepcache: this.form.deepcacheOn ? this.form.deepcache : 1,
          ...skip,
          input_image: this.mode === 'i2i' || this.mode === 'inpaint' ? this.inputImage : null,
          mask_image: this.mode === 'inpaint' ? this.maskImage : null,
          reference_images: this.mode === 'edit' ? this.refImages : [],
          reference_image: this.refAttnShown ? this.refAttnImage : null,
          reference_placement: this.form.refPlacement,
          preview: this.preview,
          blur_check: this.blurOn,
          detail_enabled: this.detail.enabled,
          detail_models: this.detail.models,
          detail_neg: this.detail.neg,
          detail_confidence: this.detail.confidence,
          detail_strength: this.detail.strength,
          detail_dilation: this.detail.dilation,
          detail_padding: this.detail.padding,
          detail_blur: this.detail.blur,
          detail_max: this.detail.maxDet,
          detail_teacache: this.detail.teacache,
          upscale_enabled: this.upscale.enabled,
          upscale_scale: this.upscale.scale,
          upscale_denoise: this.upscale.denoise,
          upscale_tile: this.upscale.tile,
          upscale_overlap: this.upscale.overlap,
          upscale_prompt: this.upscale.prompt,
          upscale_teacache: this.upscale.teacache,
          upscale_base: this.upscale.base,
        };
        // Batch: submit N copies and await all; a single job keeps submitJob.
        const batchCount = Math.max(1, Math.min(16, Math.floor(this.batchCount) || 1));
        if (batchCount > 1) {
          const promises = await this.submitBatch('/api/generate', payload, batchCount);
          const results = await Promise.all(promises.map((p) => p.then((ev) => {
            if (ev.type !== 'done') return ev;
            const nsfw = { nsfw: !!ev.nsfw_prompt, rating: ev.prompt_rating };
            if (ev.path) this._promptNsfw[ev.path] = nsfw;
            ev.url = ev.image_url + '?t=' + Date.now();
            this.addResult({ url: ev.url, path: ev.path, seed: ev.seed, info: ev.info, nsfw });
            return ev;
          })));
          this.previewUrl = null;
          let lastDone = null, nDone = 0, nErr = 0, nCancel = 0;
          for (const ev of results) {
            if (ev.type === 'done') { nDone++; lastDone = ev; }
            else if (ev.type === 'error') nErr++;
            else if (ev.type === 'cancelled') nCancel++;
          }
          if (lastDone) {
            this.resultPath = lastDone.path;
            this.genReveal = false;
            this.resultUrl = lastDone.url;
            this.info = `Batch: ${nDone} done`
              + (nErr ? `, ${nErr} errored` : '')
              + (nCancel ? `, ${nCancel} cancelled` : '')
              + `  |  ${lastDone.info}`;
            this.lastSeed = lastDone.seed;
          } else {
            this.info = `Batch: ${nCancel ? 'cancelled' : 'no images'}`
              + (nErr ? ` · ${nErr} errored` : '');
          }
          if (nErr) this.flash(`${nErr} batch job(s) failed`);
        } else {
          const ev = await this.submitJob('/api/generate', payload);
          if (ev.type === 'done') {
            this.previewUrl = null;
            this.resultUrl = ev.image_url + '?t=' + Date.now();
            this.resultPath = ev.path || null;
            if (ev.path) this._promptNsfw[ev.path] = { nsfw: !!ev.nsfw_prompt, rating: ev.prompt_rating };
            this.genReveal = false;
            this.info = ev.info;
            this.lastSeed = ev.seed;
          } else if (ev.type === 'cancelled') {
            this.previewUrl = null;
            this.info = 'Cancelled';
          } else if (ev.type === 'error') {
            this.info = 'Error: ' + ev.message;
            this.flash(ev.message);
          }
        }
      } catch (e) {
        this.info = 'Error: ' + e;
      } finally {
        this.busy = false;
        this.cancelling = false;
        this.previewUrl = null;
        // In case a terminal event was missed.
        this._myBatchIds = [];
      }
    },

    // Cancel a job by id (default: this device's). A running job stops at its
    // next step, a queued one is dropped; with no arg every batch member goes.
    async cancel(jobId) {
      if (jobId == null && this._myBatchIds.length > 0) {
        this.cancelling = true;
        for (const id of [...this._myBatchIds]) {
          try {
            await fetch('/api/cancel', {
              method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ job: id }),
            });
          } catch (e) { /* the stream still resolves each */ }
        }
        return;
      }
      const id = jobId ?? this.myJobId ?? this.runningJob;
      if (id == null) return;
      if (id === this.myJobId) this.cancelling = true;
      try {
        await fetch('/api/cancel', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job: id }),
        });
      } catch (e) {
        /* the stream still resolves; just drop the cancelling state */
      }
    },

    // ── x/y/z sweep ─────────────────────────────────────────────
    async generateXyz() {
      // Queue behind an in-flight load (see generate()).
      if (!this.modelLoaded && !this.loadingModel) { this.needModel(); return; }
      // A Prompt S/R search term missing from both prompts makes every cell
      // identical. Same case-sensitive match as the backend's replace.
      const haystack = this.form.prompt + '\n' + this.form.neg;
      for (const axis of [this.axes.x, this.axes.y, this.axes.z]) {
        if (axis.type !== 'Prompt S/R') continue;
        const search = (axis.text.split(',')[0] || '').trim();
        if (search && !haystack.includes(search)) {
          this.flash(`Prompt S/R: "${search}" is not in the prompt or negative prompt`);
          return;
        }
      }
      const skip = this.skipFields();
      if (!skip) return;
      this.busy = true;
      this.progress = { step: 0, total: 0 };
      this.previewUrl = null;
      this.xyzInfo = '';
      this.xyzNsfw = null;
      this.xyzPath = null;
      this.xyzReveal = false;
      this.pane = 'image';
      const payload = {
        prompt: this.form.prompt, neg: this.form.neg,
        width: this.form.width, height: this.form.height,
        steps: this.form.steps, cfg: this.form.cfg,
        sampler: this.form.sampler, scheduler: this.form.scheduler,
        seed: this.form.seed, shift: this.form.shift,
        teacache: this.form.teacacheOn ? this.form.teacache : 0,
        teacache_calibrated: this.form.teacacheCalibrated,
        teacache_forecast: this.form.teacacheForecast,
        teacache_rule: this.form.teacacheRule,
        teacache_sigma_floor: this.form.teacacheFloor,
        ...skip,
        x_type: this.axes.x.type, x_vals: this.axisValues(this.axes.x),
        y_type: this.axes.y.type, y_vals: this.axisValues(this.axes.y),
        z_type: this.axes.z.type, z_vals: this.axisValues(this.axes.z),
        preview: this.preview,
        blur_check: this.blurOn,
      };
      try {
        const ev = await this.submitJob('/api/xyz', payload);
        if (ev.type === 'done') {
          this.xyzGrids = ev.grids;
          this.xyzPath = ev.path || null;
          this.xyzNsfw = { nsfw: !!ev.nsfw_prompt, rating: ev.prompt_rating };
          this.xyzReveal = false;
          this.xyzInfo = ev.info;
        } else if (ev.type === 'cancelled') {
          this.xyzInfo = 'Cancelled';
        } else if (ev.type === 'error') {
          this.xyzInfo = 'Error: ' + ev.message;
          this.flash(ev.message);
        }
      } catch (e) {
        this.xyzInfo = 'Error: ' + e;
      } finally {
        this.busy = false;
        this.cancelling = false;
        this.previewUrl = null;
      }
    },

    // ── OSS calibration ─────────────────────────────────────────
    // Reads form fields synchronously so Alpine's x-effect re-checks on change.
    async checkOssStatus() {
      const { scheduler, steps, width, height, shift } = this.form;
      // A token drops stale replies while a slider fires one check per tick. It
      // is bumped before the early return too, so an in-flight check can't
      // revive a verdict after switching away from oss.
      const token = ++this._ossToken;
      if (this.modelType !== 'Anima' || scheduler !== 'oss' || !this.modelLoaded) {
        this.ossCalibrated = null;
        return;
      }
      const q = new URLSearchParams({ steps, width, height, shift });
      try {
        const calibrated = (await fetchJSON('/api/oss_status?' + q)).calibrated;
        if (token !== this._ossToken) return;
        this.ossCalibrated = calibrated;
      } catch (e) {
        if (token === this._ossToken) this.ossCalibrated = null;
      }
    },

    needsOss() {
      return this.modelType === 'Anima' && this.mode === 't2i' && this.form.scheduler === 'oss';
    },

    // Queue a calibration job; returns true on success. The caller owns `busy`,
    // so calibrate→generate runs under one spinner.
    async _streamCalibrate() {
      this.calibrating = true;
      this.ossInfo = '';
      this.progress = { step: 0, total: 0 };
      let ok = false;
      try {
        const ev = await this.submitJob('/api/calibrate_oss', {
          prompt: this.form.prompt, neg: this.form.neg,
          steps: this.form.steps, cfg: this.form.cfg, seed: this.form.seed,
          width: this.form.width, height: this.form.height, shift: this.form.shift,
        });
        if (ev.type === 'done') {
          this.ossInfo = ev.info;
          this.ossCalibrated = true;
          ok = true;
        } else if (ev.type === 'cancelled') {
          this.ossInfo = 'Cancelled';
        } else if (ev.type === 'error') {
          this.ossInfo = 'Error: ' + ev.message;
          this.flash(ev.message);
        }
      } catch (e) {
        this.ossInfo = 'Error: ' + e;
      } finally {
        this.calibrating = false;
      }
      return ok;
    },

    async calibrateOss() {
      if (!this.modelLoaded) { this.flash('Load a model first'); return; }
      this.busy = true;
      try {
        if (await this._streamCalibrate()) this.flash('OSS calibrated');
      } finally {
        this.busy = false;
        this.cancelling = false;
      }
    },

    // ── settings panel ──────────────────────────────────────────
    async loadSettings() {
      try { this.settings = await fetchJSON('/api/settings'); }
      catch (e) { /* keep defaults */ }
    },

    async saveSettings() {
      try {
        this.settings = await fetchJSON('/api/settings', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(this.settings),
        });
        this.flash('Settings saved');
      } catch (e) { this.flash('Could not save settings'); }
    },
    // Sampler-section auto-save. Skip while a field is mid-edit (''/null under
    // .number) or the CFG interval pair is out of order, which the backend
    // rejects, so a two-field edit commits once instead of toasting per blur.
    saveSamplerSettings() {
      const s = this.settings;
      const nums = [s.curvature, s.eta_max, s.rsi_rate, s.rsi_trust,
                    s.beta_alpha, s.beta_beta, s.lq_threshold,
                    s.cfg_interval_start, s.cfg_interval_end, s.cfg_sigma_lo, s.cfg_sigma_hi];
      if (nums.some((n) => n == null || n === '' || Number.isNaN(n))) return;
      if (s.cfg_interval_start >= s.cfg_interval_end || s.cfg_sigma_lo >= s.cfg_sigma_hi) return;
      this.saveSettings();
    },
    // Same guard for the TeaCache tab's lone number field.
    saveTeacacheSettings() {
      const v = this.settings.teacache_uncond_scale;
      if (v == null || v === '' || Number.isNaN(v)) return;
      this.saveSettings();
    },

    async refreshTeacacheStatus() {
      try { this.teacacheStatus = await fetchJSON('/api/teacache_status'); }
      catch (e) { this.teacacheStatus = { loaded: false, calibratable: false, family: null, coefficients: null }; }
    },

    async refreshTaggerStatus() {
      try { this.taggerStatus = await fetchJSON('/api/tagger_status'); }
      catch (e) { this.taggerStatus = { available: false, loaded: false, rated: 0, total: 0 }; }
    },

    // Rate every gallery image lacking an AI verdict, as one queued job.
    async scanGallery() {
      if (this.scanJob) { this.flash('Already rating the gallery'); return; }
      if (this.busy) return;
      try {
        const r = await fetchJSON('/api/gallery_scan', { method: 'POST' });
        if (!r.job) { this.flash('All images already rated'); return; }
        this.scanJob = r.job;
        this.flash(`Rating ${r.total} images…`);
        const ev = await new Promise((resolve) => { this._jobWaiters[r.job] = resolve; });
        this.scanJob = null;
        if (ev.type === 'done') {
          this.flash(`Rated ${r.total} images`);
          this.refreshTaggerStatus();
          if (this.tab === 'gallery') this.searchGallery();
        } else if (ev.type === 'error') {
          this.flash('Rating failed: ' + ev.message);
        }
      } catch (e) {
        this.scanJob = null;
        this.flash('' + e);
      }
    },
    get scanPct() {
      const t = this.taggerStatus.total;
      return t > 0 ? Math.min(100, Math.round((this.taggerStatus.rated / t) * 100)) : 0;
    },

    // Seed the Generate tab from saved defaults, then re-validate choices
    // against the current model type and model files.
    applyGenDefaults() {
      const d = this.settings.gen_defaults;
      if (!d) return;
      // Unpinned prompt/negative come back as null.
      this.applyFields(Object.fromEntries(Object.entries(d).filter(([, v]) => v !== null)));
      if (d.batchCount != null) this.batchCount = d.batchCount;
      if (d.xyzSweep != null) this.xyzSweep = d.xyzSweep;
      for (const a of ['x', 'y', 'z']) {
        const s = d.axes && d.axes[a];
        if (!s || !this.axisTypes.includes(s.type)) continue;
        const axis = this.axes[a];
        axis.type = s.type;
        axis.text = s.text || '';
        axis.list = (s.list || []).filter((v) => this.axisOptions(axis).includes(v));
      }
      for (const dm of this.detail.models) {
        if (!this.detailerChoices.includes(dm.model)) dm.model = this.detailerChoices[0];
      }
      if (this.upscale.base && !this.upscalers.includes(this.upscale.base)) this.upscale.base = '';
    },

    // Everything on the Generate tab except the input image/mask and the
    // per-device Live preview / Blur NSFW toggles.
    async saveGenDefaults() {
      const f = this.form;
      const d = JSON.parse(JSON.stringify({
        ...f, batchCount: this.batchCount, detailer: this.detail, upscale: this.upscale,
        xyzSweep: this.xyzSweep, axes: this.axes,
      }));
      // Pin prompt/negative only when filled.
      if (!(f.prompt && f.prompt.trim())) delete d.prompt;
      if (!(f.neg && f.neg.trim())) delete d.neg;
      this.settings.gen_defaults = d;
      await this.saveSettings();
    },

    swapDimensions() {
      const w = this.form.width;
      this.form.width = this.form.height;
      this.form.height = w;
    },

    clearGenDefaults() {
      this.settings.gen_defaults = null;
      this.saveSettings();
    },

    openSettings() {
      this.settingsOpen = true;
      this.refreshTeacacheStatus();
      this.refreshTaggerStatus();
    },

    // ── modal a11y ─────────────────────────────────────────────
    // Overlays get dialog semantics, a Tab trap, and an `inert` app shell.
    // Wired via x-effect on each overlay.
    modalA11y(el, open, label) {
      if (!el) return;
      if (open) {
        if (_modalState.active === label) return;
        _modalState.active = label;
        el.setAttribute('role', 'dialog');
        el.setAttribute('aria-modal', 'true');
        if (label) el.setAttribute('aria-label', label);
        _modalState.prevFocus = document.activeElement;
        const shell = this.$root.querySelector('.shell');
        if (shell) shell.setAttribute('inert', '');
        this.$nextTick(() => {
          const f = el.querySelector('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])');
          if (f) f.focus();
        });
      } else if (_modalState.active === label) {
        _modalState.active = null;
        const shell = this.$root.querySelector('.shell');
        if (shell) shell.removeAttribute('inert');
        const prev = _modalState.prevFocus;
        _modalState.prevFocus = null;
        // The previous element may be hidden by now (the gallery→upscale
        // handoff closes the lightbox), and focusing it would drop focus to
        // <body>; fall back to the nav's gear.
        if (prev && prev.isConnected && prev.offsetParent !== null) {
          prev.focus();
        } else {
          const gear = this.$root.querySelector('.rail .gear');
          if (gear) gear.focus();
        }
      }
    },
    // Keep Tab/Shift+Tab cycling inside the open dialog.
    modalTab(e, el) {
      if (e.key !== 'Tab') return;
      const list = [...el.querySelectorAll('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])')]
        .filter(f => !f.disabled && f.offsetParent !== null);
      if (!list.length) return;
      const first = list[0], last = list[list.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    },

    // Fit the TeaCache polynomial for the loaded Anima family, as a queued job.
    async calibrateTeacache() {
      if (!this.teacacheStatus.calibratable) { this.flash('Load an Anima model first'); return; }
      this.busy = true;
      this.calibratingTea = true;
      this.progress = { step: 0, total: 0 };
      try {
        const ev = await this.submitJob('/api/calibrate_teacache', {
          prompt: 'a detailed photograph of a fox in a forest',
          neg: 'blurry, low quality',
          steps: 50, cfg: 4.0, seed: 0, width: 1024, height: 1024, shift: 3.0,
        });
        if (ev.type === 'done') { await this.refreshTeacacheStatus(); this.flash('TeaCache calibrated'); }
        else if (ev.type === 'error') { this.flash('Error: ' + ev.message); }
        else if (ev.type === 'cancelled') { this.flash('Calibration cancelled'); }
      } finally {
        this.busy = false;
        this.calibratingTea = false;
        this.cancelling = false;
      }
    },

    // ── detailer model stack ────────────────────────────────────
    addDetailModel() {
      this.detail.models.push({ model: this.detailerChoices[0], prompt: '' });
    },
    removeDetailModel(i) {
      this.detail.models.splice(i, 1);
      if (!this.detail.models.length) this.detail.models.push({ model: this.detailerChoices[0], prompt: '' });
    },

    // ── standalone upscale ───────────────────────────────────────
    async openUpscale() {
      // Capture the source now. A gallery image carries its own metadata for the
      // refine pass; a fresh result is described by the live form.
      let fromGallery = false;
      if (this.lightbox.open && this.selected) {
        await this._metaLoad;                    // metadata may still be loading
        this._upscaleSrc = { url: this.selected.url, meta: this.selectedFields };
        fromGallery = true;
      } else if (this.resultUrl) {
        this._upscaleSrc = { url: this.resultUrl, meta: null };
      } else {
        this._upscaleSrc = null;
      }
      const meta = this._upscaleSrc && this._upscaleSrc.meta;
      this.upscaleForm.prompt = (meta && meta.prompt) || this.upscale.prompt;
      this.upscaleForm.scale = this.upscale.scale;
      this.upscaleForm.denoise = this.upscale.denoise;
      this.upscaleForm.tile = this.upscale.tile;
      this.upscaleForm.overlap = this.upscale.overlap;
      this.upscaleForm.teacache = this.upscale.teacache;
      this.upscaleForm.base = this.upscale.base;
      // The popover and progress bar live on the Generate tab.
      if (fromGallery) { this.closeLightbox(); this.tab = 'generate'; }
      this.upscalePopover.open = true;
      this.upscalePopover.busy = false;
    },
    closeUpscale() { this.upscalePopover.open = false; },
    async runUpscale() {
      const src = this._upscaleSrc;
      if (!src) { this.flash('No image to upscale'); return; }
      if (!this.modelLoaded) { this.flash('Load a model first'); return; }
      this.closeUpscale();   // reveal the progress bar + live preview
      this.busy = true;
      this.progress = { step: 0, total: 0 };
      this.previewUrl = null;
      try {
        const blob = await (await fetch(src.url)).blob();
        const inputImage = await new Promise((res, rej) => {
          const r = new FileReader();
          r.onload = () => res(r.result);
          r.onerror = rej;
          r.readAsDataURL(blob);
        });
        // A gallery image's metadata over the form, or the form for a fresh result.
        const refine = src.meta ? { ...this.form, ...src.meta } : this.form;
        const payload = {
          input_image: inputImage,
          scale: this.upscaleForm.scale, denoise: this.upscaleForm.denoise,
          tile: this.upscaleForm.tile, overlap: this.upscaleForm.overlap,
          base: this.upscaleForm.base,
          prompt: this.upscaleForm.prompt,
          neg: refine.neg,
          steps: refine.steps, cfg: refine.cfg,
          sampler: refine.sampler, scheduler: refine.scheduler,
          seed: refine.seed,
          teacache: this.upscaleForm.teacache,
          teacache_calibrated: this.form.teacacheCalibrated,
          teacache_forecast: this.form.teacacheForecast,
          teacache_rule: this.form.teacacheRule,
          teacache_sigma_floor: this.form.teacacheFloor,
          forecast_ratio: this.form.forecastOn ? this.form.forecastRatio : 0,
          forecast_sigma: this.form.forecastSigma,
          deepcache: this.form.deepcacheOn ? this.form.deepcache : 1,
          preview: this.preview,
          blur_check: this.blurOn,
        };
        const ev = await this.submitJob('/api/upscale', payload);
        if (ev.type === 'done') {
          this.previewUrl = null;
          this.resultUrl = ev.image_url + '?t=' + Date.now();
          // Carry the upscale's own verdict, or the canvas would keep the
          // previous result's blur state.
          this.resultPath = ev.path || null;
          if (ev.path) this._promptNsfw[ev.path] = { nsfw: !!ev.nsfw_prompt, rating: ev.prompt_rating };
          this.genReveal = false;
          this.info = ev.info;
          this.closeUpscale();
          this.closeLightbox();
          this.tab = 'generate';
          this.flash('Upscale done');
        } else if (ev.type === 'cancelled') {
          this.previewUrl = null;
          this.info = 'Upscale cancelled';
        } else if (ev.type === 'error') {
          this.info = 'Error: ' + ev.message;
          this.flash(ev.message);
        }
      } catch (e) {
        this.info = 'Error: ' + e;
      } finally {
        this.upscalePopover.busy = false;
        this.busy = false;
        this.cancelling = false;
        this.previewUrl = null;
      }
    },

    // ── standalone detailer ──────────────────────────────────────
    // Like the upscale popover: refine an existing image without re-sampling.
    addDetailFormModel() {
      this.detailForm.models.push({ model: this.detailerChoices[0], prompt: '' });
    },
    removeDetailFormModel(i) {
      this.detailForm.models.splice(i, 1);
      if (!this.detailForm.models.length) this.addDetailFormModel();
    },
    async openDetail() {
      let fromGallery = false;
      if (this.lightbox.open && this.selected) {
        await this._metaLoad;                    // metadata may still be loading
        this._detailSrc = { url: this.selected.url, meta: this.selectedFields };
        fromGallery = true;
      } else if (this.resultUrl) {
        this._detailSrc = { url: this.resultUrl, meta: null };
      } else {
        this._detailSrc = null;
      }
      // Seed the popover from the Generate-tab detailer panel.
      const meta = this._detailSrc && this._detailSrc.meta;
      this.detailForm.models = this.detail.models.map(dm => ({ ...dm }));
      if (!this.detailForm.models.length) this.addDetailFormModel();
      for (const dm of this.detailForm.models) {
        if (!dm.model) dm.model = this.detailerChoices[0];
      }
      this.detailForm.prompt = (meta && meta.prompt) || this.form.prompt;
      this.detailForm.neg = this.detail.neg || (meta && meta.neg) || this.form.neg;
      this.detailForm.confidence = this.detail.confidence;
      this.detailForm.strength = this.detail.strength;
      this.detailForm.dilation = this.detail.dilation;
      this.detailForm.padding = this.detail.padding;
      this.detailForm.blur = this.detail.blur;
      this.detailForm.maxDet = this.detail.maxDet;
      if (fromGallery) { this.closeLightbox(); this.tab = 'generate'; }
      this.detailPopover.open = true;
      this.detailPopover.busy = false;
    },
    closeDetail() { this.detailPopover.open = false; },
    async runDetail() {
      const src = this._detailSrc;
      if (!src) { this.flash('No image to detail'); return; }
      if (!this.modelLoaded) { this.flash('Load a model first'); return; }
      const models = this.detailForm.models.filter(dm => dm.model && !dm.model.startsWith('('));
      if (!models.length) { this.flash('Pick at least one detection model'); return; }
      this.closeDetail();   // reveal the progress bar + live preview
      this.busy = true;
      this.progress = { step: 0, total: 0 };
      this.previewUrl = null;
      try {
        const blob = await (await fetch(src.url)).blob();
        const inputImage = await new Promise((res, rej) => {
          const r = new FileReader();
          r.onload = () => res(r.result);
          r.onerror = rej;
          r.readAsDataURL(blob);
        });
        // A gallery image's metadata over the form, or the form for a fresh result.
        const refine = src.meta ? { ...this.form, ...src.meta } : this.form;
        const payload = {
          input_image: inputImage,
          models,
          prompt: this.detailForm.prompt,
          neg: this.detailForm.neg,
          confidence: this.detailForm.confidence,
          strength: this.detailForm.strength,
          dilation: this.detailForm.dilation,
          padding: this.detailForm.padding,
          blur: this.detailForm.blur,
          max_det: this.detailForm.maxDet,
          steps: refine.steps, cfg: refine.cfg,
          sampler: refine.sampler, scheduler: refine.scheduler,
          seed: refine.seed,
          teacache: this.detailForm.teacache,
          teacache_calibrated: this.form.teacacheCalibrated,
          teacache_forecast: this.form.teacacheForecast,
          teacache_rule: this.form.teacacheRule,
          teacache_sigma_floor: this.form.teacacheFloor,
          forecast_ratio: this.form.forecastOn ? this.form.forecastRatio : 0,
          forecast_sigma: this.form.forecastSigma,
          deepcache: this.form.deepcacheOn ? this.form.deepcache : 1,
          preview: this.preview,
          blur_check: this.blurOn,
        };
        const ev = await this.submitJob('/api/detail', payload);
        if (ev.type === 'done') {
          this.previewUrl = null;
          this.resultUrl = ev.image_url + '?t=' + Date.now();
          // Carry this run's own verdict, not the previous result's blur state.
          this.resultPath = ev.path || null;
          if (ev.path) this._promptNsfw[ev.path] = { nsfw: !!ev.nsfw_prompt, rating: ev.prompt_rating };
          this.genReveal = false;
          this.info = ev.info;
          this.closeLightbox();
          this.tab = 'generate';
          this.flash('Detailer done');
        } else if (ev.type === 'cancelled') {
          this.previewUrl = null;
          this.info = 'Detailer cancelled';
        } else if (ev.type === 'error') {
          this.info = 'Error: ' + ev.message;
          this.flash(ev.message);
        }
      } catch (e) {
        this.info = 'Error: ' + e;
      } finally {
        this.detailPopover.busy = false;
        this.busy = false;
        this.cancelling = false;
        this.previewUrl = null;
      }
    },

    // ── gallery ─────────────────────────────────────────────────
    // Both listing fetches share a monotonic token, so an out-of-order response
    // can't overwrite a newer one.
    async openGallery() {
      this.tab = 'gallery';
      this.selected = null;
      this.selectedMeta = '';
      this.galleryLimit = 60;
      this.galleryQuery = '';
      this.galleryFilters = emptyGalleryFilters();
      // The first open after a restart builds the backend index.
      this.gallerySearching = true;
      if (this.galleryFiltersOpen) this.loadGalleryFacets();
      const token = ++this._galleryToken;
      try {
        const images = (await fetchJSON('/api/gallery')).images;
        if (token !== this._galleryToken) return;
        this.gallery = images;
        this.buildGalleryGroups();
      } catch (e) {
        /* keep the previous list on a transient error */
      } finally {
        if (token === this._galleryToken) this.gallerySearching = false;
      }
    },

    // Debounced search against the backend's cached metadata index.
    async searchGallery() {
      const params = new URLSearchParams();
      const q = (this.galleryQuery || '').trim();
      if (q) params.set('q', q);
      for (const [k, v] of Object.entries(this.galleryFilters)) {
        const val = Array.isArray(v) ? v.join(',') : String(v).trim();
        if (val) params.set(k === 'ratings' ? 'rating' : k, val);
      }
      this.gallerySearching = true;
      const token = ++this._galleryToken;
      try {
        const qs = params.toString();
        const images = (await fetchJSON(qs ? `/api/gallery?${qs}` : '/api/gallery')).images;
        if (token !== this._galleryToken) return;
        this.gallery = images;
        this.selected = null;
        this.selectedMeta = '';
        this.galleryLimit = 60;
        this.buildGalleryGroups();
      } catch (e) {
        /* keep the previous list on a transient error */
      } finally {
        if (token === this._galleryToken) this.gallerySearching = false;
      }
    },

    get galleryFilterCount() {
      return Object.values(this.galleryFilters)
        .filter((v) => (Array.isArray(v) ? v.length : String(v).trim())).length;
    },
    toggleGalleryFilters() {
      this.galleryFiltersOpen = !this.galleryFiltersOpen;
      if (this.galleryFiltersOpen) this.loadGalleryFacets();
    },
    async loadGalleryFacets() {
      try {
        this.galleryFacets = await fetchJSON('/api/gallery_facets');
      } catch (e) {
        /* the dropdowns keep their previous options */
      }
    },
    toggleGalleryRating(r) {
      const cur = this.galleryFilters.ratings;
      this.galleryFilters.ratings = cur.includes(r) ? cur.filter((x) => x !== r) : [...cur, r];
      this.searchGallery();
    },
    clearGalleryFilters() {
      this.galleryQuery = '';
      this.galleryFilters = emptyGalleryFilters();
      this.searchGallery();
    },

    // Group the first `galleryLimit` images into day sections, keeping each
    // image's flat index so the lightbox pages across the whole list.
    buildGalleryGroups() {
      const groups = [];
      let cur = null;
      this.gallery.slice(0, this.galleryLimit).forEach((img, i) => {
        if (!cur || cur.date !== img.date) {
          cur = { date: img.date, label: this.dateLabel(img.date), images: [] };
          groups.push(cur);
        }
        cur.images.push({ img, index: i });
      });
      this.galleryGroups = groups;
    },

    // Render the next chunk as the bottom sentinel nears the viewport.
    observeSentinel(el) {
      new IntersectionObserver((entries) => {
        if (entries[0].isIntersecting) this.loadMoreGallery();
      }, { root: el.closest('.page'), rootMargin: '400px' }).observe(el);
    },
    loadMoreGallery() {
      if (this.galleryLimit >= this.gallery.length) return;
      this.galleryLimit += 60;
      this.buildGalleryGroups();
    },

    dateLabel(d) {
      const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(d || '');
      if (!m) return d || 'Unknown date';
      const dt = new Date(+m[1], +m[2] - 1, +m[3]);
      const today = new Date(); today.setHours(0, 0, 0, 0);
      const diff = Math.round((today - dt) / 86400000);
      if (diff === 0) return 'Today';
      if (diff === 1) return 'Yesterday';
      return dt.toLocaleDateString(undefined, { year: 'numeric', month: 'long', day: 'numeric' });
    },

    async selectImage(img) {
      this.selected = img;
      // Drop the previous metadata so nothing acts on stale data meanwhile.
      this.selectedMeta = '';
      this.selectedFields = null;
      // Token: when paging fast, an earlier fetch may resolve last. Consumers
      // await _metaLoad.
      const token = img.url;
      this._metaToken = token;
      this._metaLoad = (async () => {
        try {
          const r = await fetchJSON('/api/metadata?path=' + encodeURIComponent(img.path));
          if (this._metaToken !== token) return;
          this.selectedMeta = r.raw;
          this.selectedFields = r.fields;
        } catch (e) {
          if (this._metaToken === token) this.selectedMeta = '';
        }
      })();
      return this._metaLoad;
    },

    // ── lightbox carousel ───────────────────────────────────────
    openLightbox(i) {
      this.lightbox.index = i;
      this.lightbox.open = true;
      this.lbReveal = false;
      this.selectImage(this.gallery[i]);
    },
    closeLightbox() {
      this.lightbox.open = false;
      this.deleteConfirm = false;
      this.lbReveal = false;
    },
    lbPrev() { this.lbGo(-1); },
    lbNext() { this.lbGo(1); },
    lbGo(d) {
      const n = this.gallery.length;
      if (!n) return;
      this.deleteConfirm = false;
      this.lightbox.index = (this.lightbox.index + d + n) % n;
      this.lbReveal = false;
      this.selectImage(this.gallery[this.lightbox.index]);
    },
    // Toggle the blur of a blurred image; a no-op otherwise, so a plain click
    // still selects.
    reveal() {
      if (!this.lbReveal && !this.lbBlurred) return;
      this.lbReveal = !this.lbReveal;
    },
    get lbBlurred() {
      return !!(this.selected && this.blurs(this.selected.rating) && this.settings.nsfw_blur);
    },
    lightboxKey(e) {
      if (!this.lightbox.open) return;
      if (e.key === 'Escape') this.closeLightbox();
      else if (e.key === 'ArrowLeft') this.lbPrev();
      else if (e.key === 'ArrowRight') this.lbNext();
      else if (e.key === 'r' || e.key === 'R') this.reveal();
    },
    lbTouchStart(e) { this._touchX = e.changedTouches[0].clientX; },
    lbTouchEnd(e) {
      const dx = e.changedTouches[0].clientX - this._touchX;
      if (Math.abs(dx) > 40) (dx < 0 ? this.lbNext() : this.lbPrev());
    },

    // ── prompt X-ray ─────────────────────────────────────────────
    get xrayActive() { return this.xray.hover >= 0 ? this.xray.hover : this.xray.pin; },
    get xrayProgress() {
      return this.runningJob === this.xray.job && this.runProg.total
        ? this.runProg.step / this.runProg.total : 0;
    },
    // Strength runs from 1x (a meaningless edit) to about 30x.
    xrayBar(s) { return Math.min(1, Math.max(0, Math.log2(s) / 5)).toFixed(3); },

    async openXray(src) {
      if (_xrayData.opening) return;   // a double click would queue two jobs
      _xrayData.opening = true;
      const fromLightbox = this.lightbox.open;
      const img = new Image();
      img.src = src.url;
      let r;
      try {
        await img.decode();
        r = await fetchJSON('/api/xray', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path: src.path }),
        });
      } catch (e) {
        this.flash('X-ray failed: ' + e.message);
        return;
      } finally {
        _xrayData.opening = false;
      }
      const done = new Promise((resolve) => { this._jobWaiters[r.job] = resolve; });
      _xrayData.regions = null;
      _xrayData.img = img;
      Object.assign(this.xray, {
        open: true, path: src.path, url: src.url, trimmed: '', aspect: img.naturalWidth / img.naturalHeight, job: r.job,
        tags: [], reader: '', hover: -1, pin: -1, tip: null, fromLightbox,
      });
      this.lightbox.open = false;
      const ev = await done;
      if (this.xray.job !== r.job) return;   // closed meanwhile
      this.xray.job = null;
      if (ev.type !== 'done') {
        if (ev.type === 'error') this.flash('X-ray failed: ' + ev.message);
        this.closeXray();
        return;
      }
      const x = ev.xray;
      _xrayData.regions = Uint8Array.from(atob(x.regions), (c) => c.charCodeAt(0));
      const strongest = x.tags.reduce((b, t, i) => (t.strength > x.tags[b].strength ? i : b), 0);
      Object.assign(this.xray, { tags: x.tags, w: x.w, h: x.h, reader: x.reader, trimmed: x.trimmed, pin: strongest });
    },
    closeXray() {
      if (!this.xray.open) return;
      const job = this.xray.job;
      Object.assign(this.xray, { open: false, job: null, hover: -1, pin: -1, tip: null });
      if (job) this.cancel(job);
      if (this.xray.fromLightbox) this.lightbox.open = true;
    },
    // loadToWorkspace() with the prompt cut down to the tags that drew something.
    async loadXrayTrimmed() {
      let r;
      try { r = await fetchJSON('/api/metadata?path=' + encodeURIComponent(this.xray.path)); }
      catch (e) { this.flash('Could not load the settings: ' + e.message); return; }
      const dropped = this.xray.tags.filter((t) => t.weak).map((t) => t.text);
      this.applyFields({ ...r.fields, prompt: this.xray.trimmed });
      this.xray.fromLightbox = false;   // on to Generate, not back to the gallery
      this.closeXray();
      this.tab = 'generate';
      this.resizeTextareas();
      this.flash('Loaded without: ' + dropped.join(', '));
    },

    // The tag that peaks under the pointer. Each tag counts relative to its own
    // peak, so a small object wins over a big one that also touches the spot.
    xrayPoint(e) {
      const { w, h, tags } = this.xray, regions = _xrayData.regions;
      if (!regions) return;
      const box = e.currentTarget.getBoundingClientRect();
      const fx = (e.clientX - box.left) / box.width, fy = (e.clientY - box.top) / box.height;
      if (fx < 0 || fy < 0 || fx >= 1 || fy >= 1) return;
      const cell = Math.floor(fy * h) * w + Math.floor(fx * w);
      let best = -1, level = 40;
      tags.forEach((t, i) => {
        const v = regions[i * w * h + cell];
        if (!t.weak && v > level) { best = i; level = v; }
      });
      this.xray.hover = best;
      this.xray.tip = { x: fx * 100, y: fy * 100 };
    },

    // Paint the image in full colour inside the active tag's region; CSS dims the
    // copy underneath.
    drawXray() {
      const canvas = this.$refs.xrayCanvas, i = this.xrayActive;
      const { w, h } = this.xray, { regions, img } = _xrayData;
      if (!canvas || !img) return;
      const scale = Math.min(1, 1536 / Math.max(img.naturalWidth, img.naturalHeight));
      canvas.width = Math.round(img.naturalWidth * scale);
      canvas.height = Math.round(img.naturalHeight * scale);
      if (!regions || i < 0) return;
      const mask = document.createElement('canvas');
      mask.width = w; mask.height = h;
      const px = new ImageData(w, h);
      for (let c = 0; c < w * h; c++) px.data[c * 4 + 3] = regions[i * w * h + c];
      mask.getContext('2d').putImageData(px, 0, 0);
      const g = canvas.getContext('2d');
      g.imageSmoothingQuality = 'high';
      g.filter = `blur(${Math.round(canvas.width / w / 2)}px)`;   // hide the cell grid
      g.drawImage(mask, 0, 0, canvas.width, canvas.height);
      g.filter = 'none';
      g.globalCompositeOperation = 'source-in';
      g.drawImage(img, 0, 0, canvas.width, canvas.height);
    },

    async loadToWorkspace() {
      await this._metaLoad;
      this.applyFields(this.selectedFields);
      this.closeLightbox();
      this.tab = 'generate';
      this.resizeTextareas();
      this.flash('Loaded settings into Generate');
    },

    // Two-click delete: the first click arms, the second fires (click.outside
    // disarms). Then step to a neighbour, or close if the gallery is empty.
    async deleteSelected() {
      if (!this.selected) return;
      if (!this.deleteConfirm) {
        this.deleteConfirm = true;
        return;
      }
      this.deleteConfirm = false;
      const path = this.selected.path;
      const idx = this.lightbox.index;
      try {
        const permanent = this.settings.delete_skips_trash ? '&permanent=true' : '';
        const r = await fetch('/api/gallery?path=' + encodeURIComponent(path) + permanent, {
          method: 'DELETE',
        });
        if (!r.ok) {
          const detail = await r.json().catch(() => ({}));
          this.flash('Could not delete: ' + (detail.detail || r.statusText));
          return;
        }
      } catch (e) {
        this.flash('Could not delete: ' + e);
        return;
      }
      // A search-result list refetches on the next open/search.
      this.gallery = this.gallery.filter((g) => g.path !== path);
      this.session = this.session.filter((b) => b.path !== path);
      this.buildGalleryGroups();
      if (this.gallery.length === 0) {
        this.closeLightbox();
        this.selected = null;
        this.selectedMeta = '';
        this.selectedFields = null;
        this.flash('Deleted. Gallery is now empty');
        return;
      }
      const nextIdx = Math.min(idx, this.gallery.length - 1);
      this.lightbox.index = nextIdx;
      this.lbReveal = false;
      this.selectImage(this.gallery[nextIdx]);
      this.flash('Deleted');
    },

    async sendToMode(mode) {
      if (!this.selected) return;
      let dataUrl;
      try {
        const blob = await (await fetch(this.selected.url)).blob();
        dataUrl = await new Promise((res, rej) => {
          const r = new FileReader();
          r.onload = () => res(r.result);
          r.onerror = rej;
          r.readAsDataURL(blob);
        });
      } catch (e) {
        this.flash('Could not load image: ' + e);
        return;
      }
      if (mode === 'edit') {
        // The settings stay as they are: an iterative edit wants a new instruction, not the old one.
        this.refImages = [dataUrl];
        this.syncRefSize();
      } else {
        this.inputImage = dataUrl;
        this.maskImage = null;
        await this._metaLoad;
        this.applyFields(this.selectedFields);
        this.syncOutputSize(this.inputImage);
      }
      this.mode = mode;
      this.closeLightbox();
      this.tab = 'generate';
      this.pane = 'prompt';
      this.resizeTextareas();
      this.flash('Sent to ' + { i2i: 'img2img', inpaint: 'inpaint', edit: 'edit' }[mode]);
    },

    // ── metadata reader ─────────────────────────────────────────
    uploadMeta(evt) { this.readMeta(evt.target.files[0]); },
    onMetaDrop(evt) { this.dragKey = null; this.readMeta(evt.dataTransfer.files[0]); },
    async readMeta(f) {
      if (!f) return;
      // Drops bypass accept="image/png", and only PNGs carry the parameters chunk.
      if (f.type && f.type !== 'image/png') { this.flash('Metadata lives in PNGs. Drop a PNG file'); return; }
      const pre = new FileReader();
      pre.onload = () => { this.metaPreview = pre.result; };
      pre.readAsDataURL(f);
      const fd = new FormData();
      fd.append('file', f);
      try {
        const r = await fetchJSON('/api/metadata/parse', { method: 'POST', body: fd });
        this.metaText = r.text;
        this.metaFields = Object.keys(r.fields).length ? r.fields : null;
      } catch (e) {
        this.metaText = '';
        this.metaFields = null;
        this.flash('Could not read metadata: ' + e.message);
      }
    },

    sendMetaToGenerate() {
      if (this.metaFields) this.applyFields(this.metaFields);
      this.mode = 't2i';
      this.tab = 'generate';
      this.resizeTextareas();
      this.flash('Sent to txt2img');
    },

    // Map a normalised workspace-fields dict onto the form.
    applyFields(f) {
      if (!f) return;
      const keys = ['prompt', 'neg', 'steps', 'cfg', 'sampler', 'scheduler',
                    'seed', 'shift', 'strength', 'width', 'height',
                    'teacacheOn', 'teacache', 'teacacheCalibrated', 'teacacheForecast',
                    'teacacheRule', 'teacacheFloor',
                    'deepcacheOn', 'deepcache', 'uncondSkip',
                    'slgScale', 'slgLayers', 'slgStart', 'slgStop', 'slgUnit', 'slgSigmaLo', 'slgSigmaHi', 'lowresOn', 'lowresSigma', 'lowresCal',
                    'fdgOn', 'fdgLow', 'rewardNeg', 'rewardFast', 'forecastOn', 'forecastRatio', 'forecastSigma'];
      for (const k of keys) if (f[k] !== undefined) this.form[k] = f[k];
      // An Anima image without the key ran no uncond skip.
      if (f.uncondSkip === undefined && this.modelType === 'Anima') this.form.uncondSkip = '';
      // Metadata from another family's image may name a sampler the active
      // family can't run.
      this.syncSampler();
      this.syncScheduler();
      if (f.detailer) this.applyDetailer(f.detailer);
      if (f.upscale) this.applyUpscale(f.upscale);
    },

    // Restore the upscaler panel from `upscale` metadata; absent leaves it alone.
    applyUpscale(u) {
      this.upscale.enabled = u.enabled !== false;
      for (const k of ['scale', 'denoise', 'tile', 'overlap', 'teacache', 'base', 'prompt']) {
        if (u[k] !== undefined) this.upscale[k] = u[k];
      }
    },

    // Restore the detailer panel from `detailer` metadata; absent leaves it alone.
    applyDetailer(d) {
      this.detail.enabled = d.enabled !== false;
      if (Array.isArray(d.models) && d.models.length) {
        this.detail.models = d.models.map(m => ({ model: m.model || '', prompt: m.prompt || '' }));
      }
      if (d.neg !== undefined) this.detail.neg = d.neg;
      for (const k of ['confidence', 'strength', 'dilation', 'padding', 'blur', 'maxDet', 'teacache']) {
        if (d[k] !== undefined) this.detail[k] = d[k];
      }
    },

    // Parse A1111-style parameters pasted into the prompt box onto the form,
    // like SD WebUI's read-params arrow.
    async importFromPrompt() {
      const text = this.form.prompt;
      if (!text || !text.trim()) { this.flash('Paste generation parameters into the prompt first'); return; }
      try {
        const r = await fetchJSON('/api/metadata/parse_text', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text }),
        });
        // Only an actual settings key counts, not just prompt/neg/seed.
        const f = r.fields || {};
        const hasSettings = ['steps', 'cfg', 'sampler', 'scheduler', 'width', 'height', 'strength', 'shift']
          .some((k) => f[k] !== undefined);
        if (!hasSettings) { this.flash('No generation parameters found'); return; }
        this.applyFields(f);
        this.resizeTextareas();
        this.flash('Imported generation settings');
      } catch (e) {
        this.flash('Could not parse: ' + e);
      }
    },

    get lastEnhance() {
      const step = this.enhanceSteps.at(-1);
      return step && step.after === this.form.prompt ? step : null;
    },

    // Krea 2 rewrites the prompt; Anima adds 'tags' or 'sentences' to it, or does a
    // 'rewrite' of it in sentences; 'edit' does what editRequest says (a queued job). Waits on its own id so a running generation keeps the progress bar.
    async enhancePrompt(style = 'sentences') {
      if (this.enhancing) return;
      if (!this.form.prompt.trim()) { this.flash('Write a prompt to enhance first'); return; }
      const request = style === 'edit' ? this.editRequest.trim() : '';
      if (style === 'edit' && !request) return;
      this.enhancing = style;
      try {
        // The same button again: another try at the same prompt. Another one builds on the result.
        const last = this.lastEnhance, again = last?.style === style && last.request === request;
        const original = again ? last.before : this.form.prompt;
        const r = await fetchJSON('/api/enhance_prompt', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt: original, style, request }),
        });
        if (r.downloading) this.flash('Downloading the tag model (2 GB, first time only)');
        const ev = await new Promise((resolve) => { this._jobWaiters[r.job] = resolve; });
        if (ev.type === 'done') {
          const kept = again ? this.enhanceSteps.slice(0, -1) : last ? this.enhanceSteps : [];
          this.enhanceSteps = [...kept, { style, request, before: original, after: ev.prompt }];
          this.form.prompt = ev.prompt;
          this.resizeTextareas();
          if (style === 'edit') this.flash(this.promptChanges(original, ev.prompt), 'success');
        } else if (ev.type === 'error') {
          this.flash((style === 'edit' ? 'Change' : 'Enhance') + ' failed: ' + ev.message);
        }
      } catch (e) {
        this.flash((style === 'edit' ? 'Change' : 'Enhance') + ' failed: ' + e.message);
      } finally {
        this.enhancing = null;
      }
    },

    // "white dress → maid, maid headdress", for the toast.
    promptChanges(before, after) {
      const parts = (s) => s.split(/[,\n]|(?<=[.!?])\s/).map((p) => p.trim()).filter(Boolean);
      const [old, now] = [parts(before), parts(after)];
      const short = (list) => { const s = list.join(', '); return s.length > 90 ? s.slice(0, 90) + '…' : s; };
      const gone = short(old.filter((p) => !now.includes(p))), came = short(now.filter((p) => !old.includes(p)));
      return gone && came ? `${gone} → ${came}` : came ? `Added ${came}` : `Removed ${gone}`;
    },

    undoEnhance() {
      this.form.prompt = this.enhanceSteps.pop().before;
      this.resizeTextareas();
    },

    // Arrow-key navigation among a group's sibling <button>s. Radio groups
    // activate on move; tablists pass activate=false so arrows only move focus
    // and Enter/Space activates (tab handlers can be expensive).
    navGroup(e, activate = true) {
      const keys = ['ArrowRight', 'ArrowDown', 'ArrowLeft', 'ArrowUp', 'Home', 'End'];
      if (!keys.includes(e.key)) return;
      const btns = [...e.currentTarget.querySelectorAll('button')]
        .filter(b => !b.disabled && b.offsetParent !== null);
      if (!btns.length) return;
      let i = btns.indexOf(document.activeElement);
      if (i < 0) i = 0;
      let n;
      if (e.key === 'Home') n = 0;
      else if (e.key === 'End') n = btns.length - 1;
      else {
        const fwd = e.key === 'ArrowRight' || e.key === 'ArrowDown';
        n = (i + (fwd ? 1 : -1) + btns.length) % btns.length;
      }
      e.preventDefault();
      btns[n].focus();
      if (activate) btns[n].click();
    },

    // ── toast ───────────────────────────────────────────────────
    // A small FIFO (capped at 4) so a burst of messages each get a turn.
    flash(msg, kind) {
      if (!msg) return;
      this._toastQueue.push({ msg, kind: kind || this._toastKind(msg) });
      if (this._toastQueue.length > 4) this._toastQueue.length = 4;
      if (!this._toastShowing) this._toastNext();
    },
    // Infer severity from the message unless `kind` is given.
    _toastKind(msg) {
      if (/fail|error|could ?n.t|could not|cannot|unable/i.test(msg)) return 'error';
      if (/saved|done|copied|loaded|imported|installed|updated|deleted|sent|calibrated/i.test(msg)) return 'success';
      return 'info';
    },
    _toastQueue: [],
    _toastShowing: false,
    _toastNext() {
      const item = this._toastQueue.shift();
      if (item == null) { this._toastShowing = false; this.toast = ''; return; }
      this._toastShowing = true;
      this.toast = item.msg;
      this.toastKind = item.kind;
      clearTimeout(this._toastTimer);
      this._toastTimer = setTimeout(() => {
        this.toast = '';
        // A gap so the fade-out completes before the next toast fades in.
        setTimeout(() => this._toastNext(), 250);
      }, 2500);
    },

    // navigator.clipboard needs a secure context, so plain-HTTP LAN clients
    // fall back to execCommand.
    async copyText(text, done) {
      if (!text) return;
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(text);
        } else {
          const ta = document.createElement('textarea');
          ta.value = text;
          ta.setAttribute('readonly', '');
          ta.style.position = 'fixed';
          ta.style.opacity = '0';
          document.body.appendChild(ta);
          ta.select();
          document.execCommand('copy');
          document.body.removeChild(ta);
        }
        this.flash(done);
      } catch (e) {
        this.flash('Could not copy: ' + e);
      }
    },

    // ── extensions ──────────────────────────────────────────────

    async refreshExtensions() {
      try {
        const r = await fetchJSON('/api/extensions');
        this.extensions = r.extensions || [];
      } catch (e) { /* server may be mid-startup; retried on next open */ }
    },

    // x-effect: fetch only while the Extensions settings tab is active.
    refreshExtensionsIfOpen(tab) {
      if (tab === 'extensions') this.refreshExtensions();
    },

    isExtTab(tab) {
      return this.extTabs.some(t => t.id === tab);
    },

    switchExtTab(t) {
      this.tab = t.id;
      this.$refs.extTabMount.closest('.page').scrollTop = 0;   // extensions share one page
    },

    // x-effect: mount/unmount the extension tab panel when `tab` changes.
    mountExtTab(tab, el) {
      if (!el) return;
      const spec = this.extTabs.find(t => t.id === tab);
      if (spec && this._mountedExtTab !== spec) {
        this._unmountExtTab();
        try { spec.mount(el); this._mountedExtTab = spec; }
        catch (e) { el.textContent = 'Extension UI error: ' + e; }
      } else if (!spec && this._mountedExtTab) {
        this._unmountExtTab();
      }
    },

    _unmountExtTab() {
      if (this._mountedExtTab && this._mountedExtTab.unmount) {
        const el = this.$refs.extTabMount;
        try { this._mountedExtTab.unmount(el); } catch (e) { /* best-effort */ }
      }
      this._mountedExtTab = null;
      const el = this.$refs.extTabMount;
      if (el) el.innerHTML = '';
    },

    mountExtSettings(tab, el) {
      if (!el) return;
      if (tab !== 'extensions') return;
      // Every registered settings panel gets a child container, mounted once.
      if (this._mountedExtSettings) return;
      const specs = (window.DiffucoreExt && window.DiffucoreExt.settingsPanels) || [];
      for (const spec of specs) {
        const child = document.createElement('div');
        child.className = 'ext-settings-panel';
        el.appendChild(child);
        try { spec.mount(child); } catch (e) {
          child.textContent = 'Extension settings UI error: ' + e;
        }
      }
      this._mountedExtSettings = true;
    },

    async installExtension() {
      const url = this.extInstallUrl.trim();
      if (!url) return;
      this.extBusy = true;
      try {
        // Installs run as a job; the terminal SSE event resolves the promise.
        const r = await fetchJSON('/api/extensions/install', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ url, install_pip_deps: this.extInstallPip }),
        });
        if (!r.job) throw new Error('install did not return a job id');
        const ev = await new Promise((resolve) => { this._jobWaiters[r.job] = resolve; });
        if (ev.type === 'error') throw new Error(ev.message || 'install failed');
        if (ev.type === 'cancelled') { this.flash('Install cancelled'); return; }
        const name = (ev.extension && (ev.extension.name || ev.extension.title)) || url;
        this.flash('Installed ' + name);
        this.extInstallUrl = '';
        await this.refreshExtensions();
        // Extension JS is injected server-side, so its UI needs a page reload.
        if (ev.extension && ev.extension.has_ui) this.flash('Reload the page to load the extension UI');
        // Surface a skipped-deps / load-error note.
        if (ev.extension && ev.extension.load_error) {
          this.flash('Note: ' + ev.extension.load_error);
        }
      } catch (e) {
        this.flash('Install failed: ' + e.message);
      } finally {
        this.extBusy = false;
      }
    },

    async updateExtension(name) {
      this.extBusy = true;
      try {
        // Like install, update runs as a job.
        const r = await fetchJSON('/api/extensions/update', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name, install_pip_deps: this.extInstallPip }),
        });
        if (!r.job) throw new Error('update did not return a job id');
        const ev = await new Promise((resolve) => { this._jobWaiters[r.job] = resolve; });
        if (ev.type === 'error') throw new Error(ev.message || 'update failed');
        if (ev.type === 'cancelled') { this.flash('Update cancelled'); return; }
        const ext = ev.extension || {};
        this.flash('Updated ' + name + (ext.version ? ' to v' + ext.version : ''));
        await this.refreshExtensions();
        if (ext.has_ui) this.flash('Reload the page to load the updated extension UI');
        if (ext.load_error) this.flash('Note: ' + ext.load_error);
      } catch (e) {
        this.flash('Update failed: ' + e.message);
      } finally {
        this.extBusy = false;
      }
    },

    async toggleExtension(name, enabled) {
      this.extBusy = true;
      try {
        const r = await fetch('/api/extensions/toggle', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name, enabled }),
        });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || 'toggle failed');
        await this.refreshExtensions();
        if (enabled && data.extension.has_ui)
          this.flash('Reload the page to load the extension UI');
      } catch (e) {
        this.flash('Toggle failed: ' + e.message);
        await this.refreshExtensions();
      } finally {
        this.extBusy = false;
      }
    },

    async reloadExtension(name) {
      this.extBusy = true;
      try {
        const r = await fetch('/api/extensions/reload?name=' + encodeURIComponent(name), {
          method: 'POST',
        });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || 'reload failed');
        await this.refreshExtensions();
        this.flash('Reloaded ' + name + (data.extension.load_error
          ? ' (error: ' + data.extension.load_error + ')' : ''));
      } catch (e) {
        this.flash('Reload failed: ' + e.message);
      } finally {
        this.extBusy = false;
      }
    },

    async uninstallExtension(name) {
      if (!confirm('Uninstall extension "' + name + '"? This deletes its folder.')) return;
      this.extBusy = true;
      try {
        const r = await fetch('/api/extensions/uninstall', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name }),
        });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || 'uninstall failed');
        this.flash('Uninstalled ' + name);
        await this.refreshExtensions();
      } catch (e) {
        this.flash('Uninstall failed: ' + e.message);
      } finally {
        this.extBusy = false;
      }
    },
  }));
});
