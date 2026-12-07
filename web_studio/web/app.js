const state = {
  system: null,
  projects: [],
  project: null,
  selectedCutId: null,
  selectedTakeId: null,
  durationMode: "frames",
  paramMode: "auto",
  assets: {
    first_key: null,
    last_key: null,
    ref_images: [],
    ref_videos: [],
    audio: null,
    ref_audios: [],
  },
  linkSource: null,
  activeJobId: null,
  jobTimer: null,
  planTimer: null,
  enhancer: null,
  worker: { alive: false, gpu_pci_bus: null, loaded_model: null },
  enhDraftPrompts: {},
  enhancedSourceKey: null,
  currentPlayer: null,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, ms = 3200) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), ms);
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const txt = await res.text();
  let data = {};
  try {
    data = txt ? JSON.parse(txt) : {};
  } catch {
    data = { error: txt };
  }
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

function fmtDate(sec) {
  if (!sec) return "";
  const d = new Date(sec * 1000);
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(d.getMonth() + 1)}/${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function alignFrames(raw) {
  const f = Math.max(5, Math.min(362, Math.round(raw)));
  if (f <= 5) return 5;
  return Math.min(362, Math.floor((f - 5 + 16) / 17) * 17 + 5);
}

function getWidthHeight() {
  const preset = $("resPreset").value;
  if (preset !== "custom") {
    const [w, h] = preset.split("x").map(Number);
    return { width: w, height: h };
  }
  return {
    width: Math.max(256, Math.round((Number($("widthInput").value) || 1280) / 32) * 32),
    height: Math.max(256, Math.round((Number($("heightInput").value) || 704) / 32) * 32),
  };
}

function updateDurationDisplay() {
  const fps = Math.max(8, Math.min(60, Number($("fpsInput").value) || 24));
  let raw = 124;
  if (state.durationMode === "seconds") {
    const sec = Math.max(0.2, Number($("secondsInput").value) || 5.0);
    raw = Math.round(sec * fps);
  } else {
    raw = Math.max(5, Number($("framesInput").value) || 124);
  }
  const aligned = alignFrames(raw);
  const realSec = (aligned / fps).toFixed(2);
  $("alignedDurationInfo").textContent = `${aligned}f / ${realSec}s`;
}

function renderEngineStatus() {
  const sys = state.system;
  if (!sys) return;
  const stEl = $("engineStatus");
  if (sys.h3rust_found) {
    stEl.textContent = t("engine_ok");
    stEl.className = "badge badge-ok";
  } else {
    stEl.textContent = t("engine_missing");
    stEl.className = "badge badge-err";
  }
}

function renderSystemPromptOptions() {
  const sys = state.system;
  if (!sys) return;
  const spSel = $("sysPromptSelect");
  const prev = spSel.value;
  spSel.innerHTML = "";
  for (const p of sys.system_prompts || []) {
    const opt = document.createElement("option");
    opt.value = p.id;
    const i18nKey = `sys_preset_${p.id}`;
    const localized = t(i18nKey);
    opt.textContent = localized !== i18nKey ? localized : p.label;
    opt.dataset.text = p.text;
    spSel.appendChild(opt);
  }
  if (prev && [...spSel.options].some((o) => o.value === prev)) {
    spSel.value = prev;
  }
}

function renderManualModelAndLoraOptions() {
  const sys = state.system;
  if (!sys) return;
  const mModel = $("mModel");
  const prevModel = mModel.value;
  const baseModels = [
    ["auto", t("m_auto")],
    ["ref2va", "ref2va (INT8)"],
    ["ref2va-w6a8", "ref2va-w6a8 (W6A8)"],
    ["fl2va", "fl2va (INT8)"],
    ["fl2va-w6a8", "fl2va-w6a8 (W6A8)"],
  ];
  mModel.innerHTML = "";
  for (const [v, lbl] of baseModels) {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = lbl;
    mModel.appendChild(opt);
  }
  for (const f of (sys.models && sys.models.diffusion_files) || []) {
    const opt = document.createElement("option");
    opt.value = f;
    opt.textContent = f;
    mModel.appendChild(opt);
  }
  if (prevModel && [...mModel.options].some((o) => o.value === prevModel)) {
    mModel.value = prevModel;
  }

  const mLora = $("mLora");
  const prevLora = mLora.value;
  mLora.innerHTML = `<option value="auto">${escapeHtml(t("m_auto"))}</option><option value="none">${escapeHtml(t("m_none"))}</option>`;
  for (const f of (sys.models && sys.models.lora_files) || []) {
    const opt = document.createElement("option");
    opt.value = f;
    opt.textContent = f;
    mLora.appendChild(opt);
  }
  if (prevLora && [...mLora.options].some((o) => o.value === prevLora)) {
    mLora.value = prevLora;
  }
}

function renderProjectOptions() {
  const sel = $("projectSelect");
  const prev = sel.value;
  sel.innerHTML = "";
  for (const p of state.projects || []) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = t("proj_opt_fmt", {
      name: p.name,
      cuts: p.cut_count,
      takes: p.take_count,
    });
    sel.appendChild(opt);
  }
  if (prev && [...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  }
}

function syncLangMenuUI() {
  const lang = window.H3I18N ? window.H3I18N.getLang() : "ja";
  document.querySelectorAll(".lang-option").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.lang === lang);
  });
}

function refreshLocalizedUI() {
  if (window.H3I18N) window.H3I18N.applyDomI18n();
  syncLangMenuUI();
  renderEngineStatus();
  renderSystemPromptOptions();
  renderManualModelAndLoraOptions();
  if (state.system && state.system.gpus) {
    renderGpuSelect(state.system.gpus);
  }
  renderProjectOptions();
  updateWorkerResidencyUI(state.worker);
  refreshEnhancerStatusBadge();
  renderCuts();
  renderRenders();
  renderHistoryFilter();
  renderHistory();
  renderMaterialSlots();
  updateAdjacentKeyframeButtons();
  schedulePlanPreview();
}

function populateSystemUI() {
  const sys = state.system;
  renderEngineStatus();
  renderGpuSelect(sys.gpus || []);
  renderSystemPromptOptions();
  renderManualModelAndLoraOptions();

  if (sys.enhancer) {
    state.enhancer = sys.enhancer;
    $("autoEnhanceCheck").checked = !!(sys.enhancer.configured && sys.enhancer.enabled_by_default);
    if (sys.enhancer.default_style) {
      $("enhanceStyleSelect").value = sys.enhancer.default_style;
    }
    populateEnhancerForm(sys.enhancer);
    refreshEnhancerStatusBadge();
  }

  const savedKeep = localStorage.getItem("h3rust_keep_model");
  $("keepModelCheck").checked =
    savedKeep !== null ? savedKeep === "1" : !!(sys.worker && sys.worker.alive);
  if (sys.worker && sys.worker.alive) {
    $("keepModelCheck").checked = true;
  }
  updateWorkerResidencyUI(sys.worker || { alive: false, gpu_pci_bus: null, loaded_model: null });

  if (sys.running_job_id) {
    startJobPolling(sys.running_job_id);
  }
}

function updateWorkerResidencyUI(worker) {
  state.worker = worker || { alive: false, gpu_pci_bus: null, loaded_model: null };
  const wrap = $("keepModelWrap");
  const dot = $("workerResidencyDot");
  if (!wrap || !dot) return;
  if (state.worker.alive) {
    const bus = state.worker.gpu_pci_bus || "auto";
    const mdl = state.worker.loaded_model || "MiniMax H3";
    wrap.classList.add("resident");
    dot.classList.remove("hidden");
    dot.title = t("keep_model_resident_tip", { bus, model: mdl });
    wrap.title = t("keep_model_resident_tip", { bus, model: mdl });
  } else {
    wrap.classList.remove("resident");
    dot.classList.add("hidden");
    wrap.title = t("keep_model_tip");
  }
}

async function unloadResidentWorker(reasonText = null) {
  try {
    const res = await api("/api/worker/unload", { method: "POST" });
    updateWorkerResidencyUI(res.worker);
    if (res.gpus) {
      const selectedBus = $("gpuSelect").value;
      renderGpuSelect(res.gpus);
      if (selectedBus && [...$("gpuSelect").options].some((o) => o.value === selectedBus)) {
        $("gpuSelect").value = selectedBus;
      }
    }
    if (res.unloaded) {
      const busLabel = res.was_gpu ? ` (GPU PCI ${res.was_gpu})` : "";
      showToast(reasonText ? `${reasonText}${busLabel}` : `モデルをアンロードしました${busLabel}`);
    }
    return true;
  } catch (e) {
    showToast(`アンロード失敗: ${e.message}`, 4500);
    return false;
  }
}

async function refreshEnhancerStatusBadge() {
  const el = $("enhancerStatus");
  const ec = state.enhancer;
  if (!el || !ec) return;
  if (ec.provider === "gemini" || ec.provider === "anthropic") {
    const label = ec.provider === "gemini" ? "Gemini" : "Claude";
    if (ec.has_api_key) {
      el.textContent = t("enh_configured", { label });
      el.className = "badge badge-ok clickable-badge";
    } else {
      el.textContent = t("enh_need_key", { label });
      el.className = "badge badge-warn clickable-badge";
    }
    return;
  }
  el.textContent = t("enh_checking");
  el.className = "badge badge-muted clickable-badge";
  try {
    const res = await api("/api/enhancer/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    const models = res.models || [];
    const chosen = ec.model || models[0] || "";
    if (models.length > 0 || chosen) {
      const shortName = chosen.length > 24 ? chosen.slice(0, 22) + "…" : chosen;
      el.textContent = t("enh_connected", { model: shortName || "OK" });
      el.className = "badge badge-ok clickable-badge";
    } else {
      el.textContent = t("enh_connected_nomodel");
      el.className = "badge badge-warn clickable-badge";
    }
  } catch {
    if (ec.configured) {
      el.textContent = t("enh_disconnected");
      el.className = "badge badge-err clickable-badge";
    } else {
      el.textContent = t("enh_unconfigured");
      el.className = "badge badge-muted clickable-badge";
    }
  }
}

function currentEnhanceSourceKey() {
  return JSON.stringify([
    $("promptText").value.trim(),
    $("negPromptText").value.trim(),
    $("enhanceStyleSelect").value,
  ]);
}

function setEnhancedDisplay(enPrompt, enNeg, metaLabel) {
  const box = $("enhancedResultBox");
  const p = (enPrompt || "").trim();
  const n = (enNeg || "").trim();
  $("enhancedPromptText").value = p;
  $("enhancedNegPromptText").value = n;
  if (p || n) {
    box.classList.remove("hidden");
    $("enhancedMetaBadge").textContent = metaLabel || "強化済";
    $("enhancedMetaBadge").className = "badge badge-accent";
  } else {
    box.classList.add("hidden");
  }
}

function loadEnhSysEditorFor(styleKey) {
  const ec = state.enhancer || {};
  const defs = ec.default_system_prompts || {};
  const defText = defs[styleKey] || "";
  const curText =
    state.enhDraftPrompts[styleKey] !== undefined
      ? state.enhDraftPrompts[styleKey]
      : (ec.custom_system_prompts && ec.custom_system_prompts[styleKey]) || defText;
  $("enhSysPromptEditor").value = curText;
  updateEnhSysBadge(styleKey, curText);
}

function updateEnhSysBadge(styleKey, curText) {
  const ec = state.enhancer || {};
  const defs = ec.default_system_prompts || {};
  const defText = (defs[styleKey] || "").trim();
  const isCustom = curText.trim().length > 0 && curText.trim() !== defText;
  const badge = $("enhSysStatusBadge");
  badge.textContent = isCustom ? "カスタム編集済" : "既定";
  badge.className = isCustom ? "badge badge-accent" : "badge badge-muted";
}

function populateEnhancerForm(ec) {
  if (!ec) return;
  $("enhProvider").value = ec.provider || "openai_compat";
  $("enhApiUrl").value = ec.api_url || "";
  $("enhModel").value = ec.model || "";
  $("enhTemp").value = ec.temperature !== undefined ? ec.temperature : 0.4;
  $("enhTopP").value = ec.top_p !== undefined && ec.top_p !== null ? ec.top_p : "";
  $("enhTopK").value = ec.top_k !== undefined && ec.top_k !== null ? ec.top_k : "";
  $("enhVision").checked = !!ec.send_vision;
  $("enhDefaultOn").checked = ec.configured ? !!ec.enabled_by_default : true;
  $("enhDefaultStyle").value = ec.default_style || "h3_enhance";
  $("enhApiKey").value = "";
  $("enhApiKey").placeholder = ec.has_api_key
    ? "API キー保存済み（変更時のみ入力）"
    : "ローカル LM Studio / Ollama は空欄でOK";
  state.enhDraftPrompts = { ...(ec.custom_system_prompts || {}) };
  const editStyle = $("enhanceStyleSelect").value || ec.default_style || "h3_enhance";
  $("enhEditStyleSelect").value = editStyle;
  loadEnhSysEditorFor(editStyle);
}

function renderGpuSelect(gpus) {
  const sel = $("gpuSelect");
  const prev = sel.value;
  sel.innerHTML = "";
  if (!gpus.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "GPU未検出 (自動)";
    sel.appendChild(opt);
    return;
  }
  // Pick first idle GPU by default if no previous selection
  let defaultBus = "";
  for (const g of gpus) {
    const utilStr =
      g.util_pct !== null && g.util_pct !== undefined
        ? t("gpu_util_fmt", { u: g.util_pct })
        : "";
    const opt = document.createElement("option");
    opt.value = g.pci_bus;
    opt.textContent = t("gpu_opt_fmt", {
      bus: g.pci_bus,
      name: g.name,
      free: g.free_gib,
      total: g.total_gib,
      util: utilStr,
    });
    sel.appendChild(opt);
    if (!defaultBus && (g.util_pct === 0 || g.util_pct === null) && g.free_gib >= 14.0) {
      defaultBus = g.pci_bus;
    }
  }
  if (prev && [...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  } else if (defaultBus) {
    sel.value = defaultBus;
  }
}

async function loadProjects(selectId = null) {
  const data = await api("/api/projects");
  state.projects = data.projects || [];
  renderProjectOptions();
  const sel = $("projectSelect");
  const target = selectId || (state.project && state.project.id) || (state.projects[0] && state.projects[0].id);
  if (target) {
    sel.value = target;
    await loadProject(target);
  }
}

async function loadProject(projectId) {
  state.project = await api(`/api/projects/${projectId}`);
  const savedCutKey = `h3rust_cut_${projectId}`;
  const savedCutNum = sessionStorage.getItem(savedCutKey);
  if (savedCutNum !== null && state.selectedCutId === null) {
    const n = parseInt(savedCutNum, 10);
    if (!Number.isNaN(n)) {
      const found = (state.project.cuts || []).find((c) => c.number === n);
      $("cutNumberInput").value = n;
      if (found) {
        state.selectedCutId = found.id;
        $("cutNameInput").value = found.name || "";
      }
    }
  }
  renderCuts();
  renderRenders();
  renderHistoryFilter();
  renderHistory();
  renderMaterialSlots();
  updateRenderRangeDefaults();
  updateAdjacentKeyframeButtons();
  schedulePlanPreview();
}

function updateRenderRangeDefaults() {
  if (!state.project || !state.project.cuts.length) return;
  const nums = state.project.cuts.map((c) => c.number).sort((a, b) => a - b);
  $("renderStartCut").value = nums[0];
  $("renderEndCut").value = nums[nums.length - 1];
}

function renderCuts() {
  const list = $("cutsList");
  list.innerHTML = "";
  if (!state.project) return;
  const cuts = [...state.project.cuts].sort((a, b) => a.number - b.number);
  for (const c of cuts) {
    const takes = state.project.takes.filter((t) => t.cut_id === c.id && t.status === "done");
    const div = document.createElement("div");
    div.className = "cut-item" + (state.selectedCutId === c.id ? " active" : "");
    const linkInfo = c.link_source
      ? `<div class="cut-meta">${escapeHtml(
          t("cut_link_from", {
            num: c.link_source.source_cut_number,
            point: c.link_source.is_last_frame
              ? t("cut_link_last")
              : c.link_source.point_sec.toFixed(2) + "s",
          })
        )}</div>`
      : "";
    div.innerHTML = `
      <div class="cut-item-top">
        <div>
          <span class="cut-num-badge">#${c.number}</span>
          <strong>${escapeHtml(c.name || "Cut " + c.number)}</strong>
        </div>
        <div class="cut-actions">
          <button class="btn btn-xs" data-act="edit">${escapeHtml(t("cut_edit"))}</button>
          <button class="btn btn-xs btn-danger" data-act="del">×</button>
        </div>
      </div>
      <div class="cut-meta">${escapeHtml(t("cut_generated_count", { n: takes.length }))}</div>
      ${linkInfo}
    `;
    div.addEventListener("click", (e) => {
      if (e.target.closest("button")) return;
      selectCut(c);
    });
    div.querySelector('[data-act="edit"]').addEventListener("click", async () => {
      const vals = await showInputDialog({
        title: t("dlg_edit_cut_title"),
        message: t("dlg_edit_cut_msg", { num: c.number }),
        fields: [
          { key: "number", label: t("dlg_cut_num_field"), type: "number", value: String(c.number) },
          { key: "name", label: t("dlg_cut_name_field"), type: "text", value: c.name || `Cut ${c.number}` },
        ],
        confirmText: t("dlg_save_btn"),
      });
      if (!vals) return;
      const newNum = parseInt(vals.number, 10);
      if (Number.isNaN(newNum)) return showToast("Cut # must be a number");
      const newName = vals.name.trim() || `Cut ${newNum}`;
      await api(`/api/projects/${state.project.id}/cuts/${c.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ number: newNum, name: newName }),
      });
      await loadProject(state.project.id);
      if (state.selectedCutId === c.id) {
        $("cutNumberInput").value = newNum;
        $("cutNameInput").value = newName;
        sessionStorage.setItem(`h3rust_cut_${state.project.id}`, String(newNum));
      }
      updateAdjacentKeyframeButtons();
      showToast(`Cut #${newNum}`);
    });
    div.querySelector('[data-act="del"]').addEventListener("click", async () => {
      const ok = await showConfirmDialog({
        title: t("dlg_del_cut_title"),
        message: t("dlg_del_cut_msg", { num: c.number, name: c.name || `Cut ${c.number}` }),
        detail: t("dlg_del_cut_detail"),
        confirmText: t("dlg_delete_btn"),
        danger: true,
      });
      if (!ok) return;
      await api(`/api/projects/${state.project.id}/cuts/${c.id}`, { method: "DELETE" });
      if (state.selectedCutId === c.id) state.selectedCutId = null;
      await loadProject(state.project.id);
    });
    list.appendChild(div);
  }
}

function selectCut(c) {
  state.selectedCutId = c.id;
  $("cutNumberInput").value = c.number;
  $("cutNameInput").value = c.name || "";
  if (state.project) {
    sessionStorage.setItem(`h3rust_cut_${state.project.id}`, String(c.number));
  }
  renderCuts();
  updateAdjacentKeyframeButtons();
  // Preview active take if available
  if (c.active_take_id) {
    const t = state.project.takes.find((x) => x.id === c.active_take_id);
    if (t) playTake(t);
  }
}

function renderRenders() {
  const list = $("rendersList");
  list.innerHTML = "";
  if (!state.project) return;
  const renders = [...(state.project.renders || [])].reverse();
  if (!renders.length) {
    list.innerHTML = `<div class="hint">${escapeHtml(t("renders_empty"))}</div>`;
    return;
  }
  for (const r of renders) {
    const url = `/api/projects/${state.project.id}/renders/${encodeURIComponent(r.file_name)}`;
    const segDesc = (r.segments || [])
      .map((s) => `#${s.cut_number}(${s.used_duration_sec}s${s.trimmed ? "✂" : ""})`)
      .join(" → ");
    const div = document.createElement("div");
    div.className = "render-item";
    div.innerHTML = `
      <div class="render-item-top">
        <strong>${escapeHtml(r.name)}</strong>
        <span>${r.duration_sec}s</span>
      </div>
      <div class="cut-meta">${escapeHtml(segDesc)}</div>
      <div class="hist-btns" style="margin-top:5px">
        <button class="btn btn-xs btn-accent" data-act="play">${escapeHtml(t("btn_play"))}</button>
        <button class="btn btn-xs" data-act="popup">${escapeHtml(t("btn_popup_play"))}</button>
        <a class="btn btn-xs" href="${url}?download=1&name=${encodeURIComponent(r.name + '.mp4')}">${escapeHtml(t("dl_btn"))}</a>
        <button class="btn btn-xs btn-danger" data-act="del">${escapeHtml(t("dlg_delete_btn"))}</button>
      </div>
    `;
    div.querySelector('[data-act="play"]').addEventListener("click", () => {
      playRender(r);
    });
    div.querySelector('[data-act="popup"]').addEventListener("click", () => {
      playRender(r);
      openPopupForCurrentPlayer(0);
    });
    div.querySelector('[data-act="del"]').addEventListener("click", async () => {
      await api(`/api/projects/${state.project.id}/renders/${r.id}`, { method: "DELETE" });
      await loadProject(state.project.id);
    });
    list.appendChild(div);
  }
}

function renderHistoryFilter() {
  const sel = $("historyFilterCut");
  const prev = sel.value;
  sel.innerHTML = `<option value="all">${escapeHtml(t("filter_all_cuts"))}</option>`;
  if (!state.project) return;
  const cuts = [...state.project.cuts].sort((a, b) => a.number - b.number);
  for (const c of cuts) {
    const opt = document.createElement("option");
    opt.value = c.id;
    opt.textContent = `#${c.number} ${c.name}`;
    sel.appendChild(opt);
  }
  if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
}

function renderHistory() {
  const list = $("historyList");
  list.innerHTML = "";
  if (!state.project) return;
  const filterCut = $("historyFilterCut").value;
  let takes = [...state.project.takes].reverse();
  if (filterCut !== "all") {
    takes = takes.filter((t) => t.cut_id === filterCut);
  }
  if (!takes.length) {
    list.innerHTML = `<div class="hint">${escapeHtml(t("history_empty"))}</div>`;
    return;
  }
  for (const t of takes) {
    const cut = state.project.cuts.find((c) => c.id === t.cut_id);
    const isActive = cut && cut.active_take_id === t.id;
    const statusCls =
      t.status === "done" ? "badge-ok" : t.status === "running" ? "badge-accent" : "badge-err";
    const thumbUrl = t.thumb
      ? `/api/projects/${state.project.id}/outputs/${encodeURIComponent(t.thumb)}`
      : "";
    const matCount =
      (t.assets.first_key ? 1 : 0) +
      (t.assets.last_key ? 1 : 0) +
      (t.assets.ref_images || []).length +
      (t.assets.ref_videos || []).length +
      (t.assets.audio ? 1 : 0);

    const div = document.createElement("div");
    div.className = "hist-item" + (state.selectedTakeId === t.id ? " selected-view" : "");
    div.innerHTML = `
      <input type="checkbox" class="hist-check" value="${t.id}" />
      ${
        thumbUrl
          ? `<img class="hist-thumb" src="${thumbUrl}" alt="thumb" />`
          : `<div class="hist-thumb"></div>`
      }
      <div>
        <div class="hist-title">
          <span class="cut-num-badge">#${t.cut_number}</span>
          <span>${escapeHtml(t.cut_name || "Cut " + t.cut_number)}</span>
          <span class="badge ${statusCls}">${t.status}</span>
          ${isActive ? `<span class="badge badge-ok">${escapeHtml(window.t("badge_adopted"))}</span>` : ""}
          ${t.enhanced_prompt || t.enhanced_negative_prompt ? `<span class="badge badge-accent">${escapeHtml(window.t("badge_enhanced"))}</span>` : ""}
        </div>
        <div class="hist-prompt">${escapeHtml(t.prompt || "—")}</div>
        <div class="hist-meta">
          ${fmtDate(t.created_at)} | ${t.resolved_model} | seed:${t.seed} | CFG:${t.cfg} | ${t.aligned_frames}f@${t.fps}fps | ${t.elapsed_sec}s | ${matCount}
        </div>
        <div class="hist-btns">
          ${t.status === "done" ? `<button class="btn btn-xs btn-accent" data-act="play">${escapeHtml(window.t("btn_play"))}</button>` : ""}
          ${t.status === "done" ? `<button class="btn btn-xs" data-act="popup">${escapeHtml(window.t("btn_popup_play"))}</button>` : ""}
          <button class="btn btn-xs" data-act="load">${escapeHtml(window.t("btn_load_take"))}</button>
          ${t.enhanced_prompt || t.enhanced_negative_prompt ? `<button class="btn btn-xs" data-act="show_en">${escapeHtml(window.t("btn_show_enhanced"))}</button>` : ""}
          ${t.status === "done" && !isActive ? `<button class="btn btn-xs" data-act="adopt">${escapeHtml(window.t("btn_adopt"))}</button>` : ""}
        </div>
      </div>
    `;
    const playFn = () => {
      if (t.status === "done") playTake(t);
    };
    const th = div.querySelector(".hist-thumb");
    if (th) th.addEventListener("click", playFn);
    const pb = div.querySelector('[data-act="play"]');
    if (pb) pb.addEventListener("click", playFn);
    const popb = div.querySelector('[data-act="popup"]');
    if (popb) {
      popb.addEventListener("click", () => {
        if (t.status !== "done") return;
        playTake(t);
        openPopupForCurrentPlayer(0);
      });
    }
    div.querySelector('[data-act="load"]').addEventListener("click", () => {
      loadTakeIntoForm(t);
      showToast("履歴の設定とマテリアル参照をフォームへ読み込みました（元の履歴は変更されません）");
    });
    const sen = div.querySelector('[data-act="show_en"]');
    if (sen) {
      sen.addEventListener("click", () => {
        const parts = [];
        parts.push("【元のプロンプト】\n" + (t.prompt || "(なし)"));
        if (t.enhanced_prompt) {
          parts.push("【✨ 強化されたプロンプト（英語）】\n" + t.enhanced_prompt);
        }
        if (t.negative_prompt) {
          parts.push("【元のネガティブプロンプト】\n" + t.negative_prompt);
        }
        if (t.enhanced_negative_prompt) {
          parts.push("【✨ 強化されたネガティブプロンプト（英語）】\n" + t.enhanced_negative_prompt);
        }
        openTextModal(`プロンプト比較 (Cut #${t.cut_number} / seed ${t.seed})`, parts.join("\n\n----------------------------------------\n\n"));
      });
    }
    const ab = div.querySelector('[data-act="adopt"]');
    if (ab) {
      ab.addEventListener("click", async () => {
        await api(`/api/projects/${state.project.id}/cuts/${t.cut_id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ active_take_id: t.id }),
        });
        await loadProject(state.project.id);
        showToast(`Cut #${t.cut_number} の採用テイクを更新しました`);
      });
    }
    list.appendChild(div);
  }
}

function playTake(t) {
  state.selectedTakeId = t.id;
  const video = $("mainVideo");
  const placeholder = $("playerPlaceholder");
  const dlBar = $("playerDownloadBar");
  const nextBox = $("nextCutBox");
  const matsBox = $("takeMaterialsBox");

  const srcName = t.video_preview || t.video_master;
  if (!srcName) return;
  const url = `/api/projects/${state.project.id}/outputs/${encodeURIComponent(srcName)}`;
  const title = `Cut #${t.cut_number} | seed ${t.seed} | ${t.resolved_model}`;
  const dlUrl = `${url}?download=1&name=${encodeURIComponent(`cut${t.cut_number}_s${t.seed}_preview.mp4`)}`;
  state.currentPlayer = { url, title, downloadUrl: dlUrl };
  video.src = url;
  video.classList.add("visible");
  placeholder.classList.add("hidden");
  $("btnPopupPlayer").classList.remove("hidden");
  $("playerMeta").textContent = title;
  $("playerMeta").className = "badge badge-accent";

  // Next cut default number = current cut number + 1
  $("nextCutNumInput").value = t.cut_number + 1;
  nextBox.classList.remove("hidden");

  // Downloads for generated outputs
  dlBar.innerHTML = "";
  dlBar.classList.remove("hidden");
  if (t.video_preview) {
    const u = `/api/projects/${state.project.id}/outputs/${encodeURIComponent(t.video_preview)}?download=1&name=${encodeURIComponent(`cut${t.cut_number}_s${t.seed}_preview.mp4`)}`;
    dlBar.innerHTML += `<a class="btn btn-xs btn-accent" href="${u}">⬇ 動画 (MP4)</a>`;
  }
  if (t.video_master) {
    const u = `/api/projects/${state.project.id}/outputs/${encodeURIComponent(t.video_master)}?download=1&name=${encodeURIComponent(`cut${t.cut_number}_s${t.seed}_master10bit.mp4`)}`;
    dlBar.innerHTML += `<a class="btn btn-xs" href="${u}">⬇ 原本 (10bit)</a>`;
  }
  if (t.audio_wav) {
    const u = `/api/projects/${state.project.id}/outputs/${encodeURIComponent(t.audio_wav)}?download=1&name=${encodeURIComponent(`cut${t.cut_number}_s${t.seed}.wav`)}`;
    dlBar.innerHTML += `<a class="btn btn-xs" href="${u}">⬇ 音声 (WAV)</a>`;
  }

  // Show downloadable materials used by this take
  const matItems = [];
  const pushMat = (label, aid) => {
    if (!aid) return;
    const meta = state.project.assets[aid];
    if (!meta) return;
    matItems.push({ label, aid, meta });
  };
  pushMat("開始キー", t.assets.first_key);
  pushMat("終了キー", t.assets.last_key);
  (t.assets.ref_images || []).forEach((aid, i) => pushMat(`参照画${i + 1}`, aid));
  (t.assets.ref_videos || []).forEach((aid, i) => pushMat(`参照動画${i + 1}`, aid));
  pushMat("音声", t.assets.audio);

  const ml = $("takeMaterialsList");
  ml.innerHTML = "";
  if (matItems.length) {
    matsBox.classList.remove("hidden");
    for (const item of matItems) {
      const url = `/api/projects/${state.project.id}/assets/${item.aid}`;
      const ext = (item.meta.ext || "").toLowerCase();
      const isImg = isImageExt(ext);
      const chip = document.createElement("div");
      chip.className = "mat-chip";
      chip.innerHTML = `
        <span class="mat-preview-trigger" title="クリックで拡大表示・再生">
          ${isImg ? `<img src="${url}" />` : `<span>${mediaIcon(ext)}</span>`}
          <span class="mat-name">${escapeHtml(item.label)}: ${escapeHtml(item.meta.orig_name)}</span>
        </span>
        <a href="${url}?download=1" title="ダウンロード">⬇</a>
      `;
      chip.querySelector(".mat-preview-trigger").addEventListener("click", () => {
        openMediaModal(url, `${item.label}: ${item.meta.orig_name}`, ext);
      });
      ml.appendChild(chip);
    }
  } else {
    matsBox.classList.add("hidden");
  }
  renderHistory();
}

function playRender(r) {
  state.selectedTakeId = null;
  const video = $("mainVideo");
  const placeholder = $("playerPlaceholder");
  const url = `/api/projects/${state.project.id}/renders/${encodeURIComponent(r.file_name)}`;
  const title = `${r.name} (${r.duration_sec}s)`;
  const dlUrl = `${url}?download=1&name=${encodeURIComponent(r.name + ".mp4")}`;
  state.currentPlayer = { url, title, downloadUrl: dlUrl };
  video.src = url;
  video.classList.add("visible");
  placeholder.classList.add("hidden");
  $("btnPopupPlayer").classList.remove("hidden");
  $("playerMeta").textContent = title;
  $("playerMeta").className = "badge badge-ok";
  $("nextCutBox").classList.add("hidden");
  $("takeMaterialsBox").classList.add("hidden");
  const dlBar = $("playerDownloadBar");
  dlBar.classList.remove("hidden");
  dlBar.innerHTML = `<a class="btn btn-xs btn-primary" href="${url}?download=1&name=${encodeURIComponent(r.name + '.mp4')}">⬇ 連続動画をダウンロード</a>`;
}

function loadTakeIntoForm(t) {
  state.selectedCutId = t.cut_id || null;
  $("cutNumberInput").value = t.cut_number;
  $("cutNameInput").value = t.cut_name || "";

  const resStr = `${t.width}x${t.height}`;
  if ([...$("resPreset").options].some((o) => o.value === resStr)) {
    $("resPreset").value = resStr;
    $("customResRow").classList.add("hidden");
  } else {
    $("resPreset").value = "custom";
    $("widthInput").value = t.width;
    $("heightInput").value = t.height;
    $("customResRow").classList.remove("hidden");
  }

  setDurationMode(t.duration_mode || "frames");
  $("framesInput").value = t.frames || t.aligned_frames || 124;
  $("secondsInput").value = t.duration_sec || 5.0;
  $("fpsInput").value = t.fps || 24;
  updateDurationDisplay();

  $("sysPromptSelect").value = t.system_prompt_id || "none";
  $("sysPromptText").value = t.system_prompt || "";
  $("promptText").value = t.prompt || "";
  $("negPromptText").value = t.negative_prompt || "";
  if (t.enhanced_prompt || t.enhanced_negative_prompt) {
    setEnhancedDisplay(t.enhanced_prompt, t.enhanced_negative_prompt, "履歴から復元");
    state.enhancedSourceKey = currentEnhanceSourceKey();
  } else {
    setEnhancedDisplay("", "", "");
    state.enhancedSourceKey = null;
  }
  $("cfgInput").value = t.cfg || 1.0;
  $("seedInput").value = t.seed || 42;
  if (t.gpu_pci_bus && [...$("gpuSelect").options].some((o) => o.value === t.gpu_pci_bus)) {
    $("gpuSelect").value = t.gpu_pci_bus;
  }
  $("audioModeSelect").value = t.audio_mode || "auto";

  setParamMode(t.param_mode || "auto");
  const pr = document.querySelector(`input[name="priority"][value="${t.priority || "balanced"}"]`);
  if (pr) {
    pr.checked = true;
    syncPriorityCardStyles();
  }
  if (t.manual_params && typeof t.manual_params === "object") {
    const mp = t.manual_params;
    if (mp.model) $("mModel").value = mp.model;
    if (mp.lora) $("mLora").value = mp.lora;
    if (mp.lora_strength !== undefined) $("mLoraStrength").value = mp.lora_strength;
    if (mp.lora_mode) $("mLoraMode").value = mp.lora_mode;
    if (mp.preset) $("mPreset").value = mp.preset;
    if (mp.steps) $("mSteps").value = mp.steps;
    if (mp.sampler) $("mSampler").value = mp.sampler;
    if (mp.scheduler) $("mScheduler").value = mp.scheduler;
    if (mp.attn) $("mAttn").value = mp.attn;
    if (mp.previz_scale) $("mPrevizScale").value = String(mp.previz_scale);
    if (mp.offload_layers !== undefined) $("mOffload").value = mp.offload_layers;
    if (mp.sigmas !== undefined) $("mSigmas").value = mp.sigmas;
    if (mp.video_vae_int8 !== undefined) $("mVaeInt8").checked = !!mp.video_vae_int8;
    if (mp.fl2va_mode !== undefined) $("mFl2vaMode").checked = !!mp.fl2va_mode;
  }

  // Reuse EXACT same asset IDs (zero file duplication!)
  state.assets = {
    first_key: t.assets.first_key || null,
    last_key: t.assets.last_key || null,
    ref_images: [...(t.assets.ref_images || [])],
    ref_videos: [...(t.assets.ref_videos || [])],
    audio: t.assets.audio || null,
    ref_audios: [...(t.assets.ref_audios || [])],
  };
  state.linkSource = t.link_source ? { ...t.link_source } : null;
  renderMaterialSlots();
  updateAdjacentKeyframeButtons();
  checkNegCfgHint();
  schedulePlanPreview();
}

function renderMaterialSlots() {
  if (!state.project) return;
  const renderOne = (slotEl, ids, isMulti, kindLabel) => {
    slotEl.innerHTML = "";
    const arr = (isMulti ? ids : ids ? [ids] : []).filter(Boolean);
    if (!arr.length) {
      slotEl.classList.add("empty");
      slotEl.textContent = t("mat_empty");
      return;
    }
    slotEl.classList.remove("empty");
    arr.forEach((aid, idx) => {
      const meta = state.project.assets[aid];
      const name = meta ? meta.orig_name : aid.slice(0, 8);
      const ext = meta ? (meta.ext || "").toLowerCase() : "";
      const isImg = isImageExt(ext);
      const url = `/api/projects/${state.project.id}/assets/${aid}`;
      const chip = document.createElement("div");
      chip.className = "mat-chip";
      const tag = isMulti ? `${kindLabel}${idx + 1}: ` : "";
      chip.innerHTML = `
        <span class="mat-preview-trigger" title="クリックで拡大表示・再生">
          ${isImg ? `<img src="${url}" />` : `<span>${mediaIcon(ext)}</span>`}
          <span class="mat-name">${escapeHtml(tag + name)}</span>
        </span>
        <a href="${url}?download=1" title="ダウンロード">⬇</a>
        <button type="button" title="外す">×</button>
      `;
      chip.querySelector(".mat-preview-trigger").addEventListener("click", () => {
        openMediaModal(url, tag + name, ext);
      });
      chip.querySelector("button").addEventListener("click", () => {
        if (slotEl.id === "slot_first_key") {
          state.assets.first_key = null;
          state.linkSource = null;
        } else if (slotEl.id === "slot_last_key") {
          state.assets.last_key = null;
        } else if (slotEl.id === "slot_audio") {
          state.assets.audio = null;
        } else if (slotEl.id === "slot_ref_images") {
          state.assets.ref_images.splice(idx, 1);
        } else if (slotEl.id === "slot_ref_videos") {
          state.assets.ref_videos.splice(idx, 1);
        }
        renderMaterialSlots();
        schedulePlanPreview();
      });
      slotEl.appendChild(chip);
    });
  };

  renderOne($("slot_first_key"), state.assets.first_key, false, "");
  renderOne($("slot_last_key"), state.assets.last_key, false, "");
  renderOne($("slot_ref_images"), state.assets.ref_images, true, "P");
  renderOne($("slot_ref_videos"), state.assets.ref_videos, true, "V");
  renderOne($("slot_audio"), state.assets.audio, false, "");

  const banner = $("linkSourceBanner");
  if (state.linkSource) {
    const ls = state.linkSource;
    $("linkSourceText").textContent = ls.is_last_frame
      ? `🔗 Cut #${ls.source_cut_number} の最終フレームをこのカットの開始キーに設定中`
      : `🔗 Cut #${ls.source_cut_number} の ${ls.point_sec.toFixed(2)}s (frame ${ls.point_frame}) から接続（連続レンダリング時に自動トリムされます）`;
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }
}

async function uploadFilesForSlot(slot, files) {
  if (!state.project || !files.length) return;
  const kindMap = {
    first_key: "keyframe",
    last_key: "keyframe",
    ref_images: "ref_image",
    ref_videos: "ref_video",
    audio: "audio",
  };
  for (const file of files) {
    try {
      const buf = await file.arrayBuffer();
      const res = await api(`/api/projects/${state.project.id}/assets`, {
        method: "POST",
        headers: {
          "X-Filename": encodeURIComponent(file.name),
          "X-Kind": kindMap[slot] || "file",
        },
        body: buf,
      });
      const asset = res.asset;
      state.project.assets[asset.id] = asset;
      if (slot === "first_key") {
        state.assets.first_key = asset.id;
        state.linkSource = null;
      } else if (slot === "last_key") {
        state.assets.last_key = asset.id;
      } else if (slot === "audio") {
        state.assets.audio = asset.id;
      } else if (slot === "ref_images") {
        if (state.assets.ref_images.length < 9) state.assets.ref_images.push(asset.id);
      } else if (slot === "ref_videos") {
        if (state.assets.ref_videos.length < 3) state.assets.ref_videos.push(asset.id);
      }
      showToast(res.deduplicated ? `既存マテリアルを再利用: ${file.name}` : `アップロード完了: ${file.name}`);
    } catch (e) {
      showToast(`アップロード失敗: ${e.message}`);
    }
  }
  renderMaterialSlots();
  schedulePlanPreview();
}

function collectRequestPayload() {
  const { width, height } = getWidthHeight();
  const priorityEl = document.querySelector('input[name="priority"]:checked');
  const cutNumVal = $("cutNumberInput").value.trim();
  const cutNum = cutNumVal === "" ? 0 : parseInt(cutNumVal, 10) || 0;
  return {
    cut_id: state.selectedCutId,
    cut_number: cutNum,
    cut_name: $("cutNameInput").value.trim(),
    gpu_pci_bus: $("gpuSelect").value || "",
    width,
    height,
    duration_mode: state.durationMode,
    frames: parseInt($("framesInput").value, 10) || 124,
    duration_sec: parseFloat($("secondsInput").value) || 5.0,
    fps: parseInt($("fpsInput").value, 10) || 24,
    seed: parseInt($("seedInput").value, 10) || 0,
    cfg: parseFloat($("cfgInput").value) || 1.0,
    system_prompt_id: $("sysPromptSelect").value || "none",
    system_prompt: $("sysPromptText").value || "",
    prompt: $("promptText").value || "",
    negative_prompt: $("negPromptText").value || "",
    auto_enhance: $("autoEnhanceCheck").checked,
    enhance_style: $("enhanceStyleSelect").value || "h3_enhance",
    enhanced_prompt:
      $("autoEnhanceCheck").checked &&
      state.enhancedSourceKey === currentEnhanceSourceKey() &&
      $("enhancedPromptText").value.trim()
        ? $("enhancedPromptText").value.trim()
        : null,
    enhanced_negative_prompt:
      $("autoEnhanceCheck").checked &&
      state.enhancedSourceKey === currentEnhanceSourceKey() &&
      $("enhancedNegPromptText").value.trim()
        ? $("enhancedNegPromptText").value.trim()
        : null,
    param_mode: state.paramMode,
    priority: priorityEl ? priorityEl.value : "balanced",
    audio_mode: $("audioModeSelect").value || "auto",
    keep_model: $("keepModelCheck").checked,
    assets: state.assets,
    link_source: state.linkSource,
    manual_params: {
      model: $("mModel").value,
      lora: $("mLora").value,
      lora_strength: parseFloat($("mLoraStrength").value) || 1.0,
      lora_mode: $("mLoraMode").value,
      preset: $("mPreset").value,
      steps: parseInt($("mSteps").value, 10) || 4,
      sampler: $("mSampler").value,
      scheduler: $("mScheduler").value,
      attn: $("mAttn").value,
      previz_scale: parseFloat($("mPrevizScale").value) || 0.5,
      offload_layers: parseInt($("mOffload").value, 10),
      sigmas: $("mSigmas").value.trim(),
      video_vae_int8: $("mVaeInt8").checked,
      fl2va_mode: $("mFl2vaMode").checked,
    },
  };
}

function schedulePlanPreview() {
  clearTimeout(state.planTimer);
  state.planTimer = setTimeout(updatePlanPreview, 120);
}

async function updatePlanPreview() {
  if (!state.project) return;
  try {
    const payload = collectRequestPayload();
    const res = await api(`/api/projects/${state.project.id}/preview-plan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    $("planSummary").textContent = t("plan_summary_fmt", {
      summary: res.summary,
      lora: res.lora,
      frames: res.aligned_frames,
      sec: res.aligned_sec,
    });
    const warnEl = $("planWarning");
    if (res.warning) {
      warnEl.textContent = "⚠ " + res.warning;
      warnEl.classList.remove("hidden");
    } else {
      warnEl.classList.add("hidden");
    }
  } catch (e) {
    $("planSummary").textContent = `プレビュー不可: ${e.message}`;
  }
}

function checkNegCfgHint() {
  const hasNeg = $("negPromptText").value.trim().length > 0;
  const cfg = parseFloat($("cfgInput").value) || 1.0;
  $("btnEnableCfgForNeg").classList.toggle("hidden", !(hasNeg && cfg <= 1.001));
}

function setDurationMode(mode) {
  state.durationMode = mode;
  document.querySelectorAll("[data-durmode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.durmode === mode);
  });
  $("framesField").classList.toggle("hidden", mode !== "frames");
  $("secondsField").classList.toggle("hidden", mode !== "seconds");
  updateDurationDisplay();
  schedulePlanPreview();
}

function setParamMode(mode) {
  state.paramMode = mode;
  document.querySelectorAll("[data-pmode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.pmode === mode);
  });
  $("autoModePanel").classList.toggle("hidden", mode !== "auto");
  $("manualModePanel").classList.toggle("hidden", mode !== "manual");
  schedulePlanPreview();
}

function syncPriorityCardStyles() {
  document.querySelectorAll(".prio-card").forEach((c) => {
    const inp = c.querySelector("input");
    c.classList.toggle("active", inp && inp.checked);
  });
}

function startJobPolling(jobId) {
  state.activeJobId = jobId;
  $("jobPanel").classList.remove("hidden");
  $("btnGenerate").disabled = true;
  $("btnCancelJob").classList.remove("hidden");
  clearInterval(state.jobTimer);
  const poll = async () => {
    try {
      const j = await api(`/api/jobs/${jobId}`);
      $("jobPhase").textContent = j.phase;
      $("jobElapsed").textContent = `${j.elapsed_sec}s`;
      $("jobProgressBar").style.width = `${j.progress_pct}%`;
      const logEl = $("jobLogs");
      logEl.textContent = (j.logs || []).join("\n");
      logEl.scrollTop = logEl.scrollHeight;
      if (j.status !== "running") {
        clearInterval(state.jobTimer);
        state.activeJobId = null;
        $("btnGenerate").disabled = false;
        $("btnCancelJob").classList.add("hidden");
        await loadProjects(j.project_id);
        try {
          const g = await api("/api/gpus");
          const curBus = $("gpuSelect").value;
          renderGpuSelect(g.gpus || []);
          if (curBus && [...$("gpuSelect").options].some((o) => o.value === curBus)) {
            $("gpuSelect").value = curBus;
          }
          updateWorkerResidencyUI(g.worker);
        } catch {}
        if (j.status === "done" && state.project) {
          const take = state.project.takes.find((t) => t.id === j.take_id);
          if (take) playTake(take);
          showToast(`生成完了 (${j.elapsed_sec}秒)`);
        } else if (j.status === "cancelled") {
          showToast("生成をキャンセルしました");
        } else {
          showToast(`生成失敗: ${j.error || "エラー"}`, 5000);
        }
      }
    } catch {
      clearInterval(state.jobTimer);
      $("btnGenerate").disabled = false;
      $("btnCancelJob").classList.add("hidden");
    }
  };
  poll();
  state.jobTimer = setInterval(poll, 1000);
}

function findAdjacentCutTake(direction) {
  if (!state.project) return null;
  const curRaw = parseInt($("cutNumberInput").value, 10);
  const curNum = Number.isNaN(curRaw) ? 0 : curRaw;
  const takes = state.project.takes || [];
  const cuts = state.project.cuts || [];

  const doneTakeForCut = (cut) => {
    if (cut.active_take_id) {
      const act = takes.find(
        (t) => t.id === cut.active_take_id && t.status === "done" && (t.video_master || t.video_preview)
      );
      if (act) return act;
    }
    for (let i = takes.length - 1; i >= 0; i--) {
      const t = takes[i];
      if (
        (t.cut_id === cut.id || t.cut_number === cut.number) &&
        t.status === "done" &&
        (t.video_master || t.video_preview)
      ) {
        return t;
      }
    }
    return null;
  };

  const byNum = new Map();
  for (const c of cuts) {
    const t = doneTakeForCut(c);
    if (t) byNum.set(c.number, { cut: c, take: t });
  }
  // Fallback: also include done takes whose cut entry was removed from the cut list
  for (let i = takes.length - 1; i >= 0; i--) {
    const t = takes[i];
    if (t.status === "done" && (t.video_master || t.video_preview) && !byNum.has(t.cut_number)) {
      byNum.set(t.cut_number, {
        cut: { id: t.cut_id, number: t.cut_number, name: t.cut_name || `Cut ${t.cut_number}` },
        take: t,
      });
    }
  }
  const candidates = [...byNum.values()].sort((a, b) => a.cut.number - b.cut.number);

  if (direction === "prev") {
    let best = null;
    for (const item of candidates) {
      if (item.cut.number < curNum) best = item;
    }
    return best;
  } else {
    for (const item of candidates) {
      if (item.cut.number > curNum) return item;
    }
    return null;
  }
}

function updateAdjacentKeyframeButtons() {
  const curRaw = parseInt($("cutNumberInput").value, 10);
  const curNum = Number.isNaN(curRaw) ? 0 : curRaw;
  const prevCand = findAdjacentCutTake("prev");
  const nextCand = findAdjacentCutTake("next");

  document.querySelectorAll(".btn-adj-key").forEach((btn) => {
    const dir = btn.dataset.adjDir;
    const cand = dir === "prev" ? prevCand : nextCand;
    btn.disabled = false;
    if (cand) {
      btn.classList.remove("btn-inactive");
      const cutName = cand.cut.name ? ` (${cand.cut.name})` : "";
      if (dir === "prev") {
        btn.textContent = t("adj_prev_cut", { num: cand.cut.number });
        btn.title = t("adj_prev_tip", { num: cand.cut.number, name: cutName });
      } else {
        btn.textContent = t("adj_next_cut", { num: cand.cut.number });
        btn.title = t("adj_next_tip", { num: cand.cut.number, name: cutName });
      }
    } else {
      btn.classList.add("btn-inactive");
      btn.textContent = dir === "prev" ? t("adj_prev_default") : t("adj_next_default");
      btn.title =
        dir === "prev"
          ? t("adj_prev_none_tip", { num: curNum })
          : t("adj_next_none_tip", { num: curNum });
    }
  });
}

async function pickAdjacentCutKeyframe(slot, direction, btn) {
  if (!state.project) return;
  const curRaw = parseInt($("cutNumberInput").value, 10);
  const curNum = Number.isNaN(curRaw) ? 0 : curRaw;
  const cand = findAdjacentCutTake(direction);
  if (!cand) {
    showToast(
      direction === "prev"
        ? t("adj_prev_none_toast", { num: curNum })
        : t("adj_next_none_toast", { num: curNum }),
      4500
    );
    $("cutNumberInput").focus();
    $("cutNumberInput").select();
    return;
  }
  const mode = direction === "prev" ? "last" : "first";
  const origText = btn ? btn.textContent : "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "抽出中...";
  }
  try {
    const res = await api(`/api/projects/${state.project.id}/extract-frame`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ take_id: cand.take.id, mode }),
    });
    state.project.assets[res.asset.id] = res.asset;
    state.assets[slot] = res.asset.id;
    if (slot === "first_key" && direction === "prev") {
      state.linkSource = res.link_source;
    }
    renderMaterialSlots();
    schedulePlanPreview();
    const slotLabel = slot === "first_key" ? "開始キーフレーム" : "終了キーフレーム";
    const posLabel = direction === "prev" ? "最終フレーム" : "先頭フレーム";
    showToast(`Cut #${cand.cut.number} の${posLabel}を${slotLabel}に設定しました`);
  } catch (e) {
    showToast(`フレーム抽出エラー: ${e.message}`);
  } finally {
    if (btn) btn.textContent = origText;
    updateAdjacentKeyframeButtons();
  }
}

async function extractAndLinkNextCut(mode, explicitSec = null) {
  if (!state.project || !state.selectedTakeId) return;
  try {
    const payload = { take_id: state.selectedTakeId, mode };
    if (mode === "time") payload.time_sec = explicitSec;
    const res = await api(`/api/projects/${state.project.id}/extract-frame`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.project.assets[res.asset.id] = res.asset;
    const nextNum = parseInt($("nextCutNumInput").value, 10);
    const targetNum = Number.isNaN(nextNum) ? 1 : nextNum;
    const existingCut = state.project.cuts.find((c) => c.number === targetNum);
    state.selectedCutId = existingCut ? existingCut.id : null;
    $("cutNumberInput").value = targetNum;
    $("cutNameInput").value = existingCut ? existingCut.name : `Cut ${targetNum}`;
    state.assets.first_key = res.asset.id;
    state.assets.last_key = null;
    state.linkSource = res.link_source;
    renderCuts();
    renderMaterialSlots();
    updateAdjacentKeyframeButtons();
    schedulePlanPreview();
    showToast(
      res.link_source.is_last_frame
        ? `最終フレームを Cut #${targetNum} の開始キーに設定しました`
        : `${res.link_source.point_sec.toFixed(2)}s のフレームを Cut #${targetNum} の開始キーに設定しました`
    );
  } catch (e) {
    showToast(`フレーム抽出エラー: ${e.message}`);
  }
}

function isImageExt(ext) {
  return ["png", "jpg", "jpeg", "webp", "bmp", "gif"].includes((ext || "").toLowerCase());
}

function isVideoExt(ext) {
  return ["mp4", "webm", "mov", "mkv", "avi"].includes((ext || "").toLowerCase());
}

function isAudioExt(ext) {
  return ["wav", "mp3", "flac", "ogg", "m4a", "aac"].includes((ext || "").toLowerCase());
}

function mediaIcon(ext) {
  if (isVideoExt(ext)) return "🎬";
  if (isAudioExt(ext)) return "🔊";
  return "📄";
}

function openTextModal(title, text) {
  const modal = $("mediaModal");
  const body = $("modalBody");
  $("modalTitle").textContent = title || "テキスト";
  $("modalDownloadBtn").classList.add("hidden");
  body.innerHTML = "";
  const pre = document.createElement("pre");
  pre.style.cssText = "margin:0;max-width:80vw;max-height:72vh;overflow:auto;white-space:pre-wrap;color:#e6ebf5;font-size:13px;line-height:1.6;";
  pre.textContent = text || "";
  body.appendChild(pre);
  modal.classList.remove("hidden");
}

function openPopupForCurrentPlayer(explicitStartSec = null) {
  if (!state.currentPlayer) return;
  const mainVid = $("mainVideo");
  const startTime =
    explicitStartSec !== null
      ? explicitStartSec
      : mainVid && !Number.isNaN(mainVid.currentTime)
        ? mainVid.currentTime
        : 0;
  if (mainVid && !mainVid.paused) {
    mainVid.pause();
  }
  openMediaModal(state.currentPlayer.url, state.currentPlayer.title, "mp4", {
    downloadUrl: state.currentPlayer.downloadUrl,
    startTime,
    syncBackToMain: true,
  });
}

let modalSyncBackToMain = false;

function openMediaModal(url, title, ext, opts = {}) {
  const modal = $("mediaModal");
  const body = $("modalBody");
  modalSyncBackToMain = !!opts.syncBackToMain;
  $("modalTitle").textContent = title || "Preview";
  $("modalDownloadBtn").classList.remove("hidden");
  $("modalDownloadBtn").href = opts.downloadUrl || `${url}?download=1`;
  body.innerHTML = "";
  if (isImageExt(ext)) {
    const img = document.createElement("img");
    img.src = url;
    img.alt = title || "";
    body.appendChild(img);
  } else if (isVideoExt(ext)) {
    const vid = document.createElement("video");
    vid.src = url;
    vid.controls = true;
    vid.autoplay = true;
    vid.playsInline = true;
    if (opts.startTime && opts.startTime > 0) {
      vid.addEventListener(
        "loadedmetadata",
        () => {
          try {
            vid.currentTime = Math.min(opts.startTime, vid.duration || opts.startTime);
          } catch {}
        },
        { once: true }
      );
    }
    body.appendChild(vid);
  } else if (isAudioExt(ext)) {
    const aud = document.createElement("audio");
    aud.src = url;
    aud.controls = true;
    aud.autoplay = true;
    body.appendChild(aud);
  } else {
    body.innerHTML = `<div class="hint">Preview not supported in browser. Use Download instead.</div>`;
  }
  modal.classList.remove("hidden");
}

function closeMediaModal() {
  const modal = $("mediaModal");
  const body = $("modalBody");
  const mainVid = $("mainVideo");
  body.querySelectorAll("video, audio").forEach((el) => {
    try {
      if (modalSyncBackToMain && el.tagName === "VIDEO" && mainVid && !Number.isNaN(el.currentTime)) {
        mainVid.currentTime = el.currentTime;
      }
      el.pause();
      el.src = "";
    } catch {}
  });
  modalSyncBackToMain = false;
  body.innerHTML = "";
  modal.classList.add("hidden");
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

let activeAppDialog = null;

function openAppDialog(opts) {
  return new Promise((resolve) => {
    if (activeAppDialog) {
      activeAppDialog.finish(null);
    }
    const modal = $("appDialogModal");
    $("appDialogTitle").textContent = opts.title || "確認";
    $("appDialogMessage").textContent = opts.message || "";

    const detailEl = $("appDialogDetail");
    if (opts.detail) {
      detailEl.textContent = opts.detail;
      detailEl.classList.remove("hidden");
    } else {
      detailEl.textContent = "";
      detailEl.classList.add("hidden");
    }

    const listEl = $("appDialogList");
    listEl.innerHTML = "";
    if (opts.items && opts.items.length) {
      for (const item of opts.items) {
        const li = document.createElement("li");
        li.textContent = item;
        listEl.appendChild(li);
      }
      listEl.classList.remove("hidden");
    } else {
      listEl.classList.add("hidden");
    }

    const fieldsEl = $("appDialogFields");
    fieldsEl.innerHTML = "";
    const inputMap = {};
    if (opts.fields && opts.fields.length) {
      for (const f of opts.fields) {
        const wrap = document.createElement("div");
        wrap.className = "field";
        wrap.style.marginBottom = "0";
        const lbl = document.createElement("label");
        lbl.textContent = f.label || f.key;
        const inp = document.createElement("input");
        inp.type = f.type || "text";
        inp.value = f.value != null ? String(f.value) : "";
        if (f.placeholder) inp.placeholder = f.placeholder;
        wrap.appendChild(lbl);
        wrap.appendChild(inp);
        fieldsEl.appendChild(wrap);
        inputMap[f.key] = inp;
      }
      fieldsEl.classList.remove("hidden");
    } else {
      fieldsEl.classList.add("hidden");
    }

    const btnCancel = $("btnAppDialogCancel");
    const btnConfirm = $("btnAppDialogConfirm");
    btnCancel.textContent = opts.cancelText || t("dlg_cancel");
    btnConfirm.textContent = opts.confirmText || t("dlg_ok");
    btnConfirm.className = opts.danger ? "btn btn-sm btn-danger" : "btn btn-sm btn-primary";

    const finish = (accepted) => {
      if (!activeAppDialog) return;
      activeAppDialog = null;
      modal.classList.add("hidden");
      if (!accepted) {
        resolve(opts.mode === "confirm" ? false : null);
      } else if (opts.mode === "confirm") {
        resolve(true);
      } else {
        const out = {};
        for (const [k, inp] of Object.entries(inputMap)) {
          out[k] = inp.value;
        }
        resolve(out);
      }
    };

    activeAppDialog = { finish, mode: opts.mode };
    modal.classList.remove("hidden");

    const firstInput = Object.values(inputMap)[0];
    if (firstInput) {
      firstInput.focus();
      firstInput.select();
    } else if (opts.danger) {
      btnCancel.focus();
    } else {
      btnConfirm.focus();
    }
  });
}

function showConfirmDialog(opts) {
  return openAppDialog({ ...opts, mode: "confirm" });
}

function showInputDialog(opts) {
  return openAppDialog({ ...opts, mode: "input" });
}

function bindEvents() {
  $("btnAppDialogCancel").addEventListener("click", () => activeAppDialog && activeAppDialog.finish(false));
  $("btnCloseAppDialog").addEventListener("click", () => activeAppDialog && activeAppDialog.finish(false));
  $("btnAppDialogConfirm").addEventListener("click", () => activeAppDialog && activeAppDialog.finish(true));
  $("appDialogModal").addEventListener("click", (e) => {
    if (e.target === $("appDialogModal") && activeAppDialog) activeAppDialog.finish(false);
  });
  $("appDialogFields").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && activeAppDialog) {
      e.preventDefault();
      activeAppDialog.finish(true);
    }
  });

  // Top-right Settings Gear & Language selector
  const gearBtn = $("btnSettingsGear");
  const settingsPop = $("settingsPopover");
  const closeSettingsMenu = () => {
    settingsPop.classList.add("hidden");
    gearBtn.setAttribute("aria-expanded", "false");
  };
  gearBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = settingsPop.classList.contains("hidden");
    settingsPop.classList.toggle("hidden", !open);
    gearBtn.setAttribute("aria-expanded", open ? "true" : "false");
    syncLangMenuUI();
  });
  settingsPop.addEventListener("click", (e) => e.stopPropagation());
  document.addEventListener("click", () => {
    if (!settingsPop.classList.contains("hidden")) closeSettingsMenu();
  });
  document.querySelectorAll(".lang-option").forEach((btn) => {
    btn.addEventListener("click", () => {
      const lang = btn.dataset.lang;
      if (window.H3I18N) {
        window.H3I18N.setLang(lang);
        refreshLocalizedUI();
        closeSettingsMenu();
        showToast(t("toast_lang_changed"));
      }
    });
  });

  $("projectSelect").addEventListener("change", (e) => loadProject(e.target.value));
  $("btnNewProject").addEventListener("click", async () => {
    const vals = await showInputDialog({
      title: t("dlg_new_proj_title"),
      message: t("dlg_new_proj_msg"),
      fields: [
        {
          key: "name",
          label: t("dlg_new_proj_field"),
          type: "text",
          value: t("dlg_new_proj_default"),
        },
      ],
      confirmText: t("dlg_create_btn"),
    });
    if (!vals || !vals.name.trim()) return;
    const p = await api("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: vals.name.trim() }),
    });
    await loadProjects(p.id);
    showToast(`プロジェクト「${p.name}」を作成しました`);
  });

  $("btnRefreshGpu").addEventListener("click", async () => {
    const d = await api("/api/gpus");
    const curBus = $("gpuSelect").value;
    renderGpuSelect(d.gpus || []);
    if (curBus && [...$("gpuSelect").options].some((o) => o.value === curBus)) {
      $("gpuSelect").value = curBus;
    }
    updateWorkerResidencyUI(d.worker);
    showToast("GPU 状況を更新しました");
  });

  $("gpuSelect").addEventListener("change", async () => {
    const nextBus = $("gpuSelect").value;
    if (state.worker && state.worker.alive && state.worker.gpu_pci_bus !== nextBus) {
      await unloadResidentWorker("GPU を切り替えたため前のモデルをアンロードしました");
    }
  });

  $("keepModelCheck").addEventListener("change", async () => {
    const keep = $("keepModelCheck").checked;
    localStorage.setItem("h3rust_keep_model", keep ? "1" : "0");
    if (!keep && state.worker && state.worker.alive) {
      await unloadResidentWorker("モデル維持を OFF にしたためアンロードしました");
    }
  });

  $("btnAddCut").addEventListener("click", async () => {
    if (!state.project) return;
    const maxNum = state.project.cuts.reduce((m, c) => Math.max(m, c.number), -1);
    const defaultNum = maxNum + 1;
    const vals = await showInputDialog({
      title: t("dlg_add_cut_title"),
      message: t("dlg_add_cut_msg"),
      fields: [
        { key: "number", label: t("dlg_cut_num_field"), type: "number", value: String(defaultNum) },
        { key: "name", label: t("dlg_cut_name_field"), type: "text", value: `Cut ${defaultNum}` },
      ],
      confirmText: t("dlg_add_btn"),
    });
    if (!vals) return;
    const num = parseInt(vals.number, 10);
    if (Number.isNaN(num)) return showToast("カット番号は数値を入力してください");
    const name = vals.name.trim() || `Cut ${num}`;
    const cut = await api(`/api/projects/${state.project.id}/cuts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ number: num, name }),
    });
    await loadProject(state.project.id);
    selectCut(cut);
  });

  $("cutNumberInput").addEventListener("input", updateAdjacentKeyframeButtons);
  $("cutNumberInput").addEventListener("change", updateAdjacentKeyframeButtons);
  document.querySelectorAll(".btn-adj-key").forEach((btn) => {
    btn.addEventListener("click", () =>
      pickAdjacentCutKeyframe(btn.dataset.keySlot, btn.dataset.adjDir, btn)
    );
  });

  $("resPreset").addEventListener("change", () => {
    $("customResRow").classList.toggle("hidden", $("resPreset").value !== "custom");
    schedulePlanPreview();
  });
  ["widthInput", "heightInput", "framesInput", "secondsInput", "fpsInput"].forEach((id) => {
    $(id).addEventListener("input", () => {
      updateDurationDisplay();
      schedulePlanPreview();
    });
  });

  document.querySelectorAll("[data-durmode]").forEach((b) => {
    b.addEventListener("click", () => setDurationMode(b.dataset.durmode));
  });
  document.querySelectorAll("[data-pmode]").forEach((b) => {
    b.addEventListener("click", () => setParamMode(b.dataset.pmode));
  });
  document.querySelectorAll('input[name="priority"]').forEach((r) => {
    r.addEventListener("change", () => {
      syncPriorityCardStyles();
      schedulePlanPreview();
    });
  });

  $("sysPromptSelect").addEventListener("change", (e) => {
    const opt = e.target.selectedOptions[0];
    $("sysPromptText").value = (opt && opt.dataset.text) || "";
  });

  $("negPromptText").addEventListener("input", () => {
    checkNegCfgHint();
    schedulePlanPreview();
  });
  $("cfgInput").addEventListener("input", () => {
    checkNegCfgHint();
    schedulePlanPreview();
  });
  $("btnEnableCfgForNeg").addEventListener("click", () => {
    $("cfgInput").value = "4.0";
    checkNegCfgHint();
    schedulePlanPreview();
  });

  $("btnRandomSeed").addEventListener("click", () => {
    $("seedInput").value = Math.floor(Math.random() * 2147483647);
  });

  // Manual inputs trigger preview update
  [
    "mModel", "mLora", "mLoraStrength", "mLoraMode", "mPreset", "mSteps",
    "mSampler", "mScheduler", "mAttn", "mPrevizScale", "mOffload", "mSigmas",
    "mVaeInt8", "mFl2vaMode", "audioModeSelect", "cutNumberInput", "cutNameInput"
  ].forEach((id) => {
    $(id).addEventListener("change", schedulePlanPreview);
  });

  $("cutNumberInput").addEventListener("change", () => {
    if (!state.project) return;
    const n = parseInt($("cutNumberInput").value, 10);
    if (!Number.isNaN(n)) {
      sessionStorage.setItem(`h3rust_cut_${state.project.id}`, String(n));
    }
    const found = state.project.cuts.find((c) => c.number === n);
    state.selectedCutId = found ? found.id : null;
    if (found && !$("cutNameInput").value.trim()) $("cutNameInput").value = found.name;
    renderCuts();
    updateAdjacentKeyframeButtons();
  });

  // File uploads & drag-and-drop on material slots
  document.querySelectorAll("input[data-upload]").forEach((inp) => {
    inp.addEventListener("change", async (e) => {
      const files = [...e.target.files];
      e.target.value = "";
      await uploadFilesForSlot(inp.dataset.upload, files);
    });
  });
  document.querySelectorAll(".mat-slot").forEach((slotEl) => {
    slotEl.addEventListener("dragover", (e) => {
      e.preventDefault();
      slotEl.classList.add("drag-over");
    });
    slotEl.addEventListener("dragleave", () => slotEl.classList.remove("drag-over"));
    slotEl.addEventListener("drop", async (e) => {
      e.preventDefault();
      slotEl.classList.remove("drag-over");
      const files = [...(e.dataTransfer.files || [])];
      await uploadFilesForSlot(slotEl.dataset.slot, files);
    });
  });

  $("btnClearLinkSource").addEventListener("click", () => {
    state.linkSource = null;
    renderMaterialSlots();
  });

  $("btnResetForm").addEventListener("click", () => {
    state.selectedCutId = null;
    state.assets = { first_key: null, last_key: null, ref_images: [], ref_videos: [], audio: null, ref_audios: [] };
    state.linkSource = null;
    $("cutNumberInput").value = "0";
    $("cutNameInput").value = "";
    $("promptText").value = "";
    $("negPromptText").value = "";
    setEnhancedDisplay("", "", "");
    state.enhancedSourceKey = null;
    $("cfgInput").value = "1.0";
    $("sysPromptSelect").value = "none";
    $("sysPromptText").value = "";
    renderMaterialSlots();
    updateAdjacentKeyframeButtons();
    checkNegCfgHint();
    schedulePlanPreview();
  });

  $("btnGenerate").addEventListener("click", async () => {
    if (!state.project) return;
    const btn = $("btnGenerate");
    const origText = btn.textContent;
    if ($("autoEnhanceCheck").checked) {
      btn.disabled = true;
      btn.textContent = "✨ プロンプト強化中...";
    }
    try {
      const payload = collectRequestPayload();
      const res = await api(`/api/projects/${state.project.id}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.take && (res.take.enhanced_prompt || res.take.enhanced_negative_prompt)) {
        setEnhancedDisplay(res.take.enhanced_prompt, res.take.enhanced_negative_prompt, "自動強化済");
        state.enhancedSourceKey = currentEnhanceSourceKey();
      }
      await loadProject(state.project.id);
      startJobPolling(res.job_id);
      showToast(payload.auto_enhance ? "プロンプトを強化して生成を開始しました" : "生成を開始しました");
    } catch (e) {
      btn.disabled = false;
      showToast(`生成開始エラー: ${e.message}`, 6000);
    } finally {
      btn.textContent = origText;
    }
  });

  // Mark enhanced preview stale when user edits original prompt/negative/style
  const markEnhancedStale = () => {
    if (state.enhancedSourceKey && state.enhancedSourceKey !== currentEnhanceSourceKey()) {
      $("enhancedMetaBadge").textContent = "元の入力を変更（生成時に再強化）";
      $("enhancedMetaBadge").className = "badge badge-warn";
    }
  };
  $("promptText").addEventListener("input", markEnhancedStale);
  $("negPromptText").addEventListener("input", markEnhancedStale);
  $("enhanceStyleSelect").addEventListener("change", markEnhancedStale);

  $("btnClearEnhanced").addEventListener("click", () => {
    setEnhancedDisplay("", "", "");
    state.enhancedSourceKey = null;
  });

  // Prompt Enhancer immediate preview into separate box (never overwrites original!)
  $("btnEnhanceNow").addEventListener("click", async () => {
    if (!state.project) return;
    const rawPrompt = $("promptText").value.trim();
    if (!rawPrompt) return showToast("プロンプトを入力してください");
    const btn = $("btnEnhanceNow");
    btn.disabled = true;
    btn.textContent = "✨ 強化中...";
    try {
      const payload = collectRequestPayload();
      const res = await api(`/api/projects/${state.project.id}/enhance-prompt`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      setEnhancedDisplay(res.enhanced_prompt, res.enhanced_negative || "", `強化済 (${res.model_used})`);
      state.enhancedSourceKey = currentEnhanceSourceKey();
      $("autoEnhanceCheck").checked = true;
      showToast(`プロンプト強化完了 (${res.model_used}) — 下の別枠に表示しました`);
    } catch (e) {
      showToast(`プロンプト強化失敗: ${e.message}`, 6000);
    } finally {
      btn.disabled = false;
      btn.textContent = "✨ 事前確認";
    }
  });

  // Enhancer settings modal
  const openEnhModal = () => {
    populateEnhancerForm(state.enhancer);
    $("enhProbeStatus").textContent = "";
    $("enhModelList").classList.add("hidden");
    $("enhancerModal").classList.remove("hidden");
  };
  const closeEnh = () => $("enhancerModal").classList.add("hidden");
  $("btnEnhancerSettings").addEventListener("click", openEnhModal);
  $("enhancerStatus").addEventListener("click", openEnhModal);
  $("btnCloseEnhModal").addEventListener("click", closeEnh);
  $("enhancerModal").addEventListener("click", (e) => {
    if (e.target === $("enhancerModal")) closeEnh();
  });

  const ENH_PRESETS = {
    lmstudio: { provider: "openai_compat", url: "http://127.0.0.1:1234/v1/chat/completions", model: "" },
    ollama: { provider: "openai_compat", url: "http://127.0.0.1:11434/v1/chat/completions", model: "" },
    llamacpp: { provider: "openai_compat", url: "http://127.0.0.1:8080/v1/chat/completions", model: "" },
    gemini: { provider: "gemini", url: "", model: "gemini-2.5-flash" },
    openai: { provider: "openai_compat", url: "https://api.openai.com/v1/chat/completions", model: "gpt-4o-mini" },
    anthropic: { provider: "anthropic", url: "https://api.anthropic.com/v1/messages", model: "claude-sonnet-4-20250514" },
  };
  document.querySelectorAll("[data-enh-preset]").forEach((b) => {
    b.addEventListener("click", () => {
      const p = ENH_PRESETS[b.dataset.enhPreset];
      if (!p) return;
      $("enhProvider").value = p.provider;
      $("enhApiUrl").value = p.url;
      $("enhModel").value = p.model;
      $("enhProbeStatus").textContent = "プリセットを反映しました。「接続テスト＆一覧」または「設定を保存」を押してください。";
    });
  });

  $("enhEditStyleSelect").addEventListener("change", (e) => {
    loadEnhSysEditorFor(e.target.value);
  });
  $("enhSysPromptEditor").addEventListener("input", () => {
    const key = $("enhEditStyleSelect").value;
    const val = $("enhSysPromptEditor").value;
    state.enhDraftPrompts[key] = val;
    updateEnhSysBadge(key, val);
  });
  $("btnResetEnhSysPrompt").addEventListener("click", () => {
    const key = $("enhEditStyleSelect").value;
    const defs = (state.enhancer && state.enhancer.default_system_prompts) || {};
    const defText = defs[key] || "";
    delete state.enhDraftPrompts[key];
    $("enhSysPromptEditor").value = defText;
    updateEnhSysBadge(key, defText);
    showToast("選択中テンプレートを既定に戻しました（保存で確定）");
  });

  const readEnhForm = () => {
    const curKey = $("enhEditStyleSelect").value;
    state.enhDraftPrompts[curKey] = $("enhSysPromptEditor").value;
    const rawTemp = parseFloat($("enhTemp").value);
    const rawTopP = $("enhTopP").value.trim();
    const rawTopK = $("enhTopK").value.trim();
    const parsedTopP = rawTopP === "" ? null : parseFloat(rawTopP);
    const parsedTopK = rawTopK === "" ? null : parseInt(rawTopK, 10);
    return {
      provider: $("enhProvider").value,
      api_url: $("enhApiUrl").value.trim(),
      model: $("enhModel").value.trim(),
      api_key: $("enhApiKey").value.trim(),
      temperature: Number.isFinite(rawTemp) ? rawTemp : 0.4,
      top_p: Number.isFinite(parsedTopP) ? parsedTopP : null,
      top_k: Number.isFinite(parsedTopK) ? parsedTopK : null,
      send_vision: $("enhVision").checked,
      enabled_by_default: $("enhDefaultOn").checked,
      default_style: $("enhDefaultStyle").value || "h3_enhance",
      custom_system_prompts: state.enhDraftPrompts,
    };
  };

  $("btnProbeEnhancer").addEventListener("click", async () => {
    $("enhProbeStatus").textContent = "接続確認中...";
    try {
      const res = await api("/api/enhancer/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readEnhForm()),
      });
      const models = res.models || [];
      if (models.length) {
        const sel = $("enhModelList");
        sel.innerHTML = `<option value="">取得モデルから選択 (${models.length}件)</option>`;
        for (const m of models) {
          const opt = document.createElement("option");
          opt.value = m;
          opt.textContent = m;
          sel.appendChild(opt);
        }
        sel.classList.remove("hidden");
        if (!$("enhModel").value.trim()) $("enhModel").value = models[0];
        $("enhProbeStatus").textContent = `接続OK: ${models.length} 件のモデルを検出しました。`;
      } else {
        $("enhProbeStatus").textContent = "接続OK（モデル一覧が空です。LM Studio 等でモデルをロードしてください）";
      }
    } catch (e) {
      $("enhProbeStatus").textContent = `接続失敗: ${e.message}`;
    }
  });

  $("enhModelList").addEventListener("change", (e) => {
    if (e.target.value) $("enhModel").value = e.target.value;
  });

  $("btnSaveEnhancer").addEventListener("click", async () => {
    try {
      state.enhancer = await api("/api/enhancer/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readEnhForm()),
      });
      $("autoEnhanceCheck").checked = !!(state.enhancer.configured && state.enhancer.enabled_by_default);
      if (state.enhancer.default_style) {
        $("enhanceStyleSelect").value = state.enhancer.default_style;
      }
      closeEnh();
      refreshEnhancerStatusBadge();
      showToast("エンハンサー設定を保存しました");
    } catch (e) {
      $("enhProbeStatus").textContent = `保存失敗: ${e.message}`;
    }
  });

  $("btnCancelJob").addEventListener("click", async () => {
    if (!state.activeJobId) return;
    await api(`/api/jobs/${state.activeJobId}/cancel`, { method: "POST" });
    showToast("キャンセル要求を送信しました");
  });

  // Wide prompt editor modal
  const PROMPT_EDITOR_FIELDS = [
    { id: "promptText", tabKey: "pe_tab_prompt", titleKey: "pe_title_prompt", hintKey: "prompt_ph" },
    { id: "negPromptText", tabKey: "pe_tab_neg", titleKey: "pe_title_neg", hintKey: "neg_prompt_ph" },
    { id: "enhancedPromptText", tabKey: "pe_tab_enh_prompt", titleKey: "pe_title_enh_prompt", hintKey: "enhanced_prompt_ph" },
    { id: "enhancedNegPromptText", tabKey: "pe_tab_enh_neg", titleKey: "pe_title_enh_neg", hintKey: "enhanced_neg_ph" },
    { id: "sysPromptText", tabKey: "pe_tab_sys", titleKey: "pe_title_sys", hintKey: "sys_prompt_ph" },
  ];
  let promptEditorActiveId = null;
  let promptEditorSnapshots = {};

  function updatePromptEditorStats() {
    const val = $("promptEditorTextarea").value || "";
    const chars = val.length;
    const lines = val ? val.split(/\r?\n/).length : 1;
    const words = val.trim() ? val.trim().split(/\s+/).length : 0;
    $("promptEditorStats").textContent = t("pe_stats", { chars, lines, words });
  }

  function commitPromptEditorCurrent() {
    if (!promptEditorActiveId) return;
    const target = $(promptEditorActiveId);
    if (!target) return;
    const nextVal = $("promptEditorTextarea").value;
    if (target.value !== nextVal) {
      target.value = nextVal;
      target.dispatchEvent(new Event("input", { bubbles: true }));
      if (
        (promptEditorActiveId === "enhancedPromptText" || promptEditorActiveId === "enhancedNegPromptText") &&
        nextVal.trim()
      ) {
        $("enhancedResultBox").classList.remove("hidden");
      }
    }
  }

  function switchPromptEditorTab(targetId) {
    commitPromptEditorCurrent();
    const meta = PROMPT_EDITOR_FIELDS.find((f) => f.id === targetId) || PROMPT_EDITOR_FIELDS[0];
    promptEditorActiveId = meta.id;
    const target = $(meta.id);
    if (!(meta.id in promptEditorSnapshots)) {
      promptEditorSnapshots[meta.id] = target ? target.value : "";
    }
    $("promptEditorTitle").textContent = t(meta.titleKey);
    $("promptEditorHint").textContent = t(meta.hintKey);
    const ta = $("promptEditorTextarea");
    ta.value = target ? target.value : "";
    ta.placeholder = target ? target.placeholder || "" : "";
    updatePromptEditorStats();

    const tabsEl = $("promptEditorTabs");
    tabsEl.innerHTML = "";
    const showEnhanced =
      !$("enhancedResultBox").classList.contains("hidden") ||
      meta.id === "enhancedPromptText" ||
      meta.id === "enhancedNegPromptText";
    for (const f of PROMPT_EDITOR_FIELDS) {
      if (f.id === "sysPromptText" && meta.id !== "sysPromptText" && !$("sysPromptText").value.trim()) {
        continue;
      }
      if ((f.id === "enhancedPromptText" || f.id === "enhancedNegPromptText") && !showEnhanced) {
        continue;
      }
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "prompt-editor-tab" + (f.id === meta.id ? " active" : "");
      btn.textContent = t(f.tabKey);
      btn.addEventListener("click", () => switchPromptEditorTab(f.id));
      tabsEl.appendChild(btn);
    }
    ta.focus();
    ta.setSelectionRange(ta.value.length, ta.value.length);
  }

  function openPromptEditor(targetId) {
    promptEditorSnapshots = {};
    promptEditorActiveId = null;
    $("promptEditorModal").classList.remove("hidden");
    switchPromptEditorTab(targetId);
  }

  function closePromptEditor(apply) {
    if (apply) {
      commitPromptEditorCurrent();
    } else {
      for (const [id, orig] of Object.entries(promptEditorSnapshots)) {
        const el = $(id);
        if (el && el.value !== orig) {
          el.value = orig;
          el.dispatchEvent(new Event("input", { bubbles: true }));
        }
      }
    }
    promptEditorActiveId = null;
    promptEditorSnapshots = {};
    $("promptEditorModal").classList.add("hidden");
  }

  document.querySelectorAll(".btn-expand-prompt").forEach((btn) => {
    btn.addEventListener("click", () => openPromptEditor(btn.dataset.expandTarget));
  });
  $("promptEditorTextarea").addEventListener("input", updatePromptEditorStats);
  $("promptEditorTextarea").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      closePromptEditor(true);
    }
  });
  $("btnApplyPromptEditor").addEventListener("click", () => closePromptEditor(true));
  $("btnClosePromptEditor").addEventListener("click", () => closePromptEditor(true));
  $("btnCancelPromptEditor").addEventListener("click", () => closePromptEditor(false));
  $("promptEditorModal").addEventListener("click", (e) => {
    if (e.target === $("promptEditorModal")) closePromptEditor(true);
  });

  // Media lightbox modal close handlers
  $("btnPopupPlayer").addEventListener("click", () => openPopupForCurrentPlayer(null));
  $("btnCloseModal").addEventListener("click", closeMediaModal);
  $("mediaModal").addEventListener("click", (e) => {
    if (e.target === $("mediaModal")) closeMediaModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!settingsPop.classList.contains("hidden")) {
        closeSettingsMenu();
      } else if (activeAppDialog) {
        activeAppDialog.finish(false);
      } else if (!$("promptEditorModal").classList.contains("hidden")) {
        closePromptEditor(true);
      } else if (!$("mediaModal").classList.contains("hidden")) {
        closeMediaModal();
      }
    }
  });

  // Video time tracking for frame extraction
  $("mainVideo").addEventListener("timeupdate", () => {
    const t = $("mainVideo").currentTime || 0;
    $("curPlayTime").textContent = t.toFixed(2);
    $("extractSecInput").value = t.toFixed(2);
  });
  $("btnLinkLastFrame").addEventListener("click", () => extractAndLinkNextCut("last"));
  $("btnLinkCurrentTime").addEventListener("click", () =>
    extractAndLinkNextCut("time", $("mainVideo").currentTime || 0)
  );
  $("btnLinkExactSec").addEventListener("click", () =>
    extractAndLinkNextCut("time", parseFloat($("extractSecInput").value) || 0)
  );

  // History filter & batch delete
  $("historyFilterCut").addEventListener("change", renderHistory);
  $("btnDeleteSelected").addEventListener("click", async () => {
    if (!state.project) return;
    const ids = [...document.querySelectorAll(".hist-check:checked")].map((c) => c.value);
    if (!ids.length) return showToast("削除する履歴を選択してください");
    const takeById = new Map((state.project.takes || []).map((t) => [t.id, t]));
    const previewItems = ids.slice(0, 6).map((id) => {
      const t = takeById.get(id);
      if (!t) return id;
      const p = (t.prompt || t.enhanced_prompt || "(プロンプトなし)").replace(/\s+/g, " ").trim();
      return `Cut #${t.cut_number} (${t.width}x${t.height} ${t.frames}f) — ${p.slice(0, 48)}${p.length > 48 ? "…" : ""}`;
    });
    if (ids.length > 6) {
      previewItems.push(`… ほか ${ids.length - 6} 件`);
    }
    const ok = await showConfirmDialog({
      title: t("dlg_del_takes_title"),
      message: t("dlg_del_takes_msg", { n: ids.length }),
      detail: t("dlg_del_takes_detail"),
      items: previewItems,
      confirmText: t("dlg_del_takes_btn", { n: ids.length }),
      danger: true,
    });
    if (!ok) return;
    const res = await api(`/api/projects/${state.project.id}/takes/delete`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ take_ids: ids }),
    });
    await loadProjects(state.project.id);
    showToast(`${res.deleted} 件の履歴を削除しました`);
  });

  // Sequence rendering
  $("btnRenderSeq").addEventListener("click", async () => {
    if (!state.project) return;
    const start_cut = parseInt($("renderStartCut").value, 10) || 0;
    const end_cut = parseInt($("renderEndCut").value, 10) || 0;
    const name = $("renderName").value.trim();
    const stEl = $("renderStatus");
    stEl.textContent = "FFmpeg で連続レンダリング中...";
    $("btnRenderSeq").disabled = true;
    try {
      const res = await api(`/api/projects/${state.project.id}/render-sequence`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ start_cut, end_cut, name }),
      });
      await loadProject(state.project.id);
      playRender(res.render);
      stEl.textContent = `完了: ${res.render.name} (${res.render.duration_sec}秒)`;
      showToast("連続レンダリングが完了しました！");
    } catch (e) {
      stEl.textContent = `エラー: ${e.message}`;
      showToast(`レンダリング失敗: ${e.message}`, 5000);
    } finally {
      $("btnRenderSeq").disabled = false;
    }
  });
}

async function init() {
  if (window.H3I18N) {
    window.H3I18N.applyDomI18n();
  }
  syncLangMenuUI();
  bindEvents();
  updateDurationDisplay();
  try {
    state.system = await api("/api/system");
    populateSystemUI();
    await loadProjects();
  } catch (e) {
    showToast(`Init error: ${e.message}`, 6000);
  }
}

init();
