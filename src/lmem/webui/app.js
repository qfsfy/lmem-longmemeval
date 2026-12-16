// LMem 桌面版前端逻辑：与本地 desktop.py JSON API 对接。
//
// 监听页 v2：总开关/来源开关/每 N 轮来自 /api/listen；渠道行只表达可证实的
// 事实（§5.5 状态映射）；agents/sessions/history 均有稳定数据键，未变化不重建。

import { wireTheme, wireDialogs, closeDialog, flashDone, scramble } from './fx.js';
import { drawDial } from './dial.js';

const $ = (s) => document.querySelector(s);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};

const KIND_CN = { profile: '画像', atom: '原子', fact: '事实', note: '笔记' };
const PAGE_KEYS = ['overview', 'records', 'link', 'agents', 'listen', 'config'];
const PAGE_LABELS = { overview: '总览', records: '记忆库', link: '连接',
  agents: '接入', listen: '监听', config: '配置' };
const SOURCE_CN = {
  'claude-code': 'Claude Code', 'claude-desktop': 'Claude 桌面版', 'codex': 'Codex CLI',
  'cursor': 'Cursor', 'opencode': 'OpenCode', 'trae': 'Trae', 'zcode': 'ZCode',
  'custom': '自定义 MCP / REST',
};

let state = null;          // /api/state 的最新快照
let listenData = null;     // /api/listen 的最新快照
let editingProfile = null; // 正在编辑的配置档原名（null=新建）
let startingInFlight = false;
let lastDialKey = '';
let lastProfilesKey = '';
let lastRecordsKey = '';
let lastAgentsKey = '';
let lastListenAgentsKey = '';
let lastListenSessionsKey = '';
let lastListenHistoryKey = '';
let lastListenOkAt = 0;    // 最近一次成功刷新（状态行"可能不是最新"提示）
// P3 批次 toast：null=尚未建基线（首次加载只建基线不补播旧历史）
let lastSeenBatchId = null;
let toastHideTimer = null;
let embedDirty = false;
let lastConnectionOptions = '';
const modelRequests = { pf: null, em: null };
let configView = null;
let configDirty = false;
let fallbackDirty = false;
let sourceDirty = false;
let sourceRecallPreference = true;
let budgetDirty = false;
let resilienceDirty = false;
let configBusy = false;
let spacesView = null;
let spaceViewGeneration = 0;
let activePage = null;
let statusUntil = 0;

function currentSpace() { return state?.space || 'default'; }

function clearSpaceViews() {
  spaceViewGeneration += 1;
  clearFactGroups();
  lastRecordsKey = lastRecordsRender = '';
  lastRecordsCache = { rows: [] };
  forgetPlan = null;
  listenData = null;
  lastListenAgentsKey = lastListenSessionsKey = lastListenHistoryKey = '';
  lastSeenBatchId = null;
  for (const selector of ['#records', '#record-detail', '#note-notice', '#forget-preview', '#forget-audit',
                          '#listen-sessions', '#listen-history', '#ingest-toast-body']) {
    const node = $(selector);
    if (node) node.replaceChildren();
  }
  $('#record-detail').hidden = $('#forget-preview').hidden = true;
  $('#records-count').textContent = '显示 0 │ 共 0 张';
  $('#records-empty').hidden = false;
  $('#listen-sessions-empty').hidden = $('#listen-history-empty').hidden = false;
  for (const selector of ['#search-q', '#note-text', '#ingest-text', '#forget-request']) $(selector).value = '';
  notice('#records-notice', '');
  notice('#note-notice', '');
  clearAssistantStatus();
  hideIngestToast();
}

// ---------------------------------------------------------------- 请求
async function api(path, body, signal, expectedView = state?.memory_revision) {
  const generation = spaceViewGeneration;
  const memoryRequest = /^\/api\/(records|session|forget|ask|ingest|note|demo|reset|onboarding)(?:\/|\?|$)/.test(path);
  if (memoryRequest && body !== undefined && !expectedView) {
    throw new Error('请等待系统状态读取后再操作');
  }
  const opt = body === undefined
    ? {}
    : { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body) };
  if ((memoryRequest || path === '/api/listen') && expectedView) {
    opt.headers = { ...(opt.headers || {}), 'X-LMem-View': expectedView };
  }
  const r = await fetch(path, { ...opt, signal });
  const data = await r.json().catch(() => ({}));
  const producedCurrentRevision = data.memory_revision === state?.memory_revision;
  const appliedToCurrentView = producedCurrentRevision && (
    (path === '/api/onboarding/apply' && body?.space === state?.configured_space) ||
    (path === '/api/note' && data.space === currentSpace()));
  if (generation !== spaceViewGeneration && !appliedToCurrentView &&
      (memoryRequest || path === '/api/listen')) {
    throw new Error('记忆空间已切换，请重新操作');
  }
  if (!r.ok || data.error) {
    throw new Error(data.error || `${r.status} ${r.statusText}`);
  }
  return data;
}

function setStatus(text, busy = false) {
  document.body.dataset.busy = busy ? '1' : '0';
  statusUntil = Date.now() + 8000;
  $('#status-text').textContent = text + (busy ? ' …' : '');
  $('#cmdbar-status').textContent = busy ? '忙碌' : (state?.running ? '运行中' : '未启动');
}

function renderPageStatus() {
  if (!state || document.body.dataset.busy === '1' || Date.now() < statusUntil) return;
  $('#status-text').textContent = activePage === 'overview' && state.running
    ? `记忆卡 ${state.cards} 张 · ${state.active} 活跃 · 就绪`
    : `${PAGE_LABELS[activePage] || 'LMem'} · ${state.running ? '就绪' : '系统未启动'}`;
}

function notice(id, text) {
  const n = $(id);
  if (!text) { n.hidden = true; return; }
  n.textContent = text;
  n.hidden = false;
}

function todayField() {
  const d = new Date();
  const p = (x) => String(x).padStart(2, '0');
  return `${d.getFullYear()}.${p(d.getMonth() + 1)}.${p(d.getDate())}`;
}

// 原生 <dialog> 确认框：打开后聚焦安全操作，Esc/遮罩取消，焦点归还触发者。
function uiConfirm(text, { danger = false, title = '确认' } = {}) {
  return new Promise((resolve) => {
    const dlg = $('#dlg');
    const okBtn = $('#dlg-ok');
    const cancelBtn = $('#dlg-cancel');
    const opener = document.activeElement;
    $('#dlg-title').textContent = title;
    $('#dlg-text').textContent = text;
    okBtn.className = `ef-btn ${danger ? 'danger' : 'go'}`;
    let value = false;
    let settled = false;
    const done = (v) => {
      if (settled) return;
      settled = true;
      okBtn.onclick = cancelBtn.onclick = dlg.onclose = null;
      resolve(v);
      if (opener && typeof opener.focus === 'function') opener.focus();
    };
    okBtn.onclick = () => { value = true; closeDialog(dlg); };
    cancelBtn.onclick = () => { value = false; closeDialog(dlg); };
    // Esc（cancel 事件由 fx.js 拦截转 closeDialog）/ 遮罩点击都会走到这里
    dlg.onclose = () => done(value);
    dlg.showModal();
    (danger ? cancelBtn : okBtn).focus();
  });
}

// ---------------------------------------------------------------- 路由
function route() {
  const key = (location.hash || '#/overview').replace('#/', '');
  const page = PAGE_KEYS.includes(key) ? key : 'overview';
  const changed = activePage !== page;
  activePage = page;
  for (const k of PAGE_KEYS) {
    const section = $(`#page-${k}`);
    section.hidden = k !== page;
    section.inert = k !== page;
  }
  document.querySelectorAll('.ef-cmdbar nav a').forEach((a) => {
    if (a.getAttribute('href') === `#/${page}`) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  document.title = `${PAGE_LABELS[page]} · LMem`;
  if (changed) {
    statusUntil = 0;
    notice('#offline-trial-result', '');
    window.scrollTo(0, 0);
  }
  renderPageStatus();
  if (page === 'overview' && state) renderOverview(state);
  if (page === 'agents') { refreshAgents(); refreshAssistant(); }
  if (page === 'records') loadRecords($('#search-q').value.trim(), changed);
  else if (changed) clearFactGroups();
  if (page === 'listen') refreshListen();
  if (page === 'config' && !configBusy) {
    if (!configHasDraft()) readConfig();
    else readSpaces();
  }
}
window.addEventListener('hashchange', route);

function renderConfigMeta(out) {
  $('#config-path').textContent = out.path;
  $('#config-meta').textContent = `来源 ${out.source} │ ${out.valid ? '配置有效' : '配置无效，已离线降级'}${out.restart_required ? ' │ 重新启动系统后应用新配置' : ''}`;
}

const RESILIENCE_INPUTS = {
  llm_timeout_s: '#rs-llm-timeout', llm_cooldown_s: '#rs-llm-cooldown',
  operation_timeout_s: '#rs-operation-timeout',
  embedding_timeout_s: '#rs-embedding-timeout', embedding_cooldown_s: '#rs-embedding-cooldown',
  index_wait_s: '#rs-index-wait', index_retry_min_s: '#rs-index-retry-min',
  index_retry_max_s: '#rs-index-retry-max',
};

function configHasDraft() { return configDirty || fallbackDirty || sourceDirty || budgetDirty || resilienceDirty; }

function renderSourceOptions() {
  const memory = configView?.document?.memory;
  const derived = memory?.derived_only === true;
  const disabled = configBusy || !configView?.valid || !memory || derived;
  const mode = $('#source-retention-mode');
  const timed = !derived && mode.value === 'timed';
  const canRecall = !derived && mode.value !== 'immediate';
  mode.disabled = disabled;
  $('#btn-source-save').disabled = disabled;
  $('#source-duration').hidden = !timed;
  $('#source-retention-minutes').disabled = disabled || !timed;
  $('#source-mode-note').hidden = timed;
  $('#source-mode-note').textContent = derived
    ? '已启用仅存事实模式，记忆库不会保存原文。'
    : canRecall ? '原文不设到期时间，可按会话手动清除。' : '抽取成功后只保留记忆事实。';
  $('#source-retry').hidden = derived;
  $('#source-retry').textContent = mode.value === 'indefinite'
    ? '抽取失败的原文也不设到期时间。开启回查后，相关历史归档也可能用于问答。'
    : '抽取失败时，原文最多暂存 24 小时供重试。无到期时间的历史归档不参与自动回查。';
  $('#source-excerpts-note').hidden = !memory?.source_excerpts;
  $('#source-recall').disabled = disabled || !canRecall;
  $('#source-recall').checked = canRecall && sourceRecallPreference;
  $('#source-recall-help').textContent = canRecall
    ? '仅在模型明确缺少细节且已有相关事实时，才将未过期的相关原文片段发给问答模型。离线规则不回查。'
    : '当前保留方式不支持回查原文。';
}

function renderConfigForms(out) {
  const doc = out.document || {};
  if (!sourceDirty || doc.memory?.derived_only) {
    sourceDirty = false;
    const { source_retention_minutes: minutes = 30, source_recall: recall = true } = doc.memory || {};
    $('#source-retention-mode').value = doc.memory?.derived_only ? 'derived' :
      minutes === 0 ? 'immediate' : minutes === null ? 'indefinite' : 'timed';
    $('#source-retention-minutes').value = minutes || 30;
    sourceRecallPreference = recall;
  }
  renderSourceOptions();
  if (!fallbackDirty) {
    const fallback = doc.fallback || {};
    $('#fallback-enabled').checked = fallback.enabled === true;
    $('#fb-protocol').value = fallback.protocol || 'openai';
    $('#fb-url').value = fallback.base_url || '';
    $('#fb-model').value = fallback.model || '';
    $('#fb-key').value = '';
    $('#fb-clear-key').checked = false;
  }
  if (!budgetDirty) {
    $('#typed-memory').checked = doc.memory?.typed_memory === true;
    $('#adaptive-retrieval').checked = doc.memory?.adaptive_retrieval === true;
    $('#answer-max-tokens').value = doc.memory?.answer_max_tokens ?? '';
    $('#evidence-tokens').value = doc.memory?.evidence_tokens ?? '';
    $('#answer-timeout').value = doc.memory?.answer_timeout_s ?? '';
  }
  if (!resilienceDirty) {
    const resilience = doc.resilience || {};
    for (const [key, selector] of Object.entries(RESILIENCE_INPUTS)) {
      $(selector).value = resilience[key] ?? '';
    }
  }
}

function showConfig(out) {
  configView = out;
  configDirty = false;
  $('#config-document').value = JSON.stringify(out.document, null, 2);
  renderConfigMeta(out);
  renderConfigForms(out);
  $('#config-repair-field').hidden = out.valid;
  $('#config-repair').checked = false;
  if (!out.valid) $('#config-advanced').open = true;
  notice('#config-notice', (out.diagnostics || []).join('\n'));
  if (state) renderFallbackChain(state);
}

async function configAction(action, target = '#config-notice') {
  if (configBusy) return;
  configBusy = true;
  const controls = [...$('#page-config').querySelectorAll('button, input, select, textarea')];
  const previouslyDisabled = controls.map(control => control.disabled);
  controls.forEach(control => { control.disabled = true; });
  try { await action(); }
  catch (err) { notice(target, err.message); }
  finally {
    controls.forEach((control, index) => { control.disabled = previouslyDisabled[index]; });
    configBusy = false;
    renderSourceOptions();
  }
}

async function readConfig() {
  if (configHasDraft() && !(await uiConfirm('重新读取会放弃表单和 JSON 编辑器中尚未保存的修改，继续？'))) return;
  fallbackDirty = sourceDirty = budgetDirty = resilienceDirty = false;
  await configAction(async () => {
    showConfig(await api('/api/config'));
    await readSpaces();
  });
}

function structuredDocument(update) {
  if (!configView) throw new Error('请先读取共享配置');
  if (!configView.valid) throw new Error('共享配置无效，请先在高级 JSON 中修复');
  if (configDirty) throw new Error('JSON 编辑器有未保存修改，请先保存或重新读取');
  const draft = JSON.parse(JSON.stringify(configView.document));
  update(draft);
  return draft;
}

async function saveStructuredConfig(kind, document, successText) {
  const target = `#${kind}-notice`;
  await configAction(async () => {
    const out = await api('/api/config', { document, revision: configView.revision });
    if (kind === 'fallback') fallbackDirty = false;
    else if (kind === 'source') sourceDirty = false;
    else if (kind === 'budget') budgetDirty = false;
    else resilienceDirty = false;
    showConfig(out);
    await readSpaces({ preserveNotice: true });
    notice(target, successText);
    await refresh();
  }, target);
}

function renderFallbackChain(st) {
  const fallback = configView?.document?.fallback || {};
  const configured = !!(fallback.enabled && (fallback.protocol === 'mock' || (fallback.base_url && fallback.model)));
  const degraded = st?.degraded_to || '';
  $('#chain-primary-detail').textContent = st?.running
    ? `${st.active_profile || '未选择连接'} │ ${st.llm || '—'}` : '系统尚未启动';
  $('#chain-primary-state').textContent = !st?.running ? '未启动'
    : degraded ? '已降级' : st.llm === 'mock' ? '离线规则' : '主链路';
  $('#chain-fallback-detail').textContent = fallback.protocol === 'mock' ? '离线规则' : fallback.model
    ? `${fallback.protocol || 'openai'} │ ${fallback.model}` : '尚未填写备用连接';
  $('#chain-fallback-state').textContent = degraded === 'fallback' ? '使用中'
    : configured ? '已配置' : fallback.enabled ? '待补充' : '未启用';
  $('#chain-local-state').textContent = degraded === 'rules' ? '规则写入中'
    : degraded === 'evidence' ? '证据返回中' : '始终可用';
  $('#fallback-config-state').textContent = configured ? '已启用' : fallback.enabled ? '配置不完整' : '未启用';
  document.querySelectorAll('[data-chain-step]').forEach(step => {
    const name = step.dataset.chainStep;
    const current = (name === 'primary' && st?.running && !degraded) ||
      (name === 'fallback' && degraded === 'fallback') ||
      (name === 'local' && ['rules', 'evidence'].includes(degraded));
    step.classList.toggle('is-current', current);
  });
  const degradationText = {
    fallback: '当前正在使用备用模型。', rules: '当前写入已降级为本地规则。',
    evidence: '当前回答仅返回检索证据。',
  }[degraded] || '主链路可用时不会调用备用模型。';
  const embedText = st?.embed_status && st.embed_status !== 'ok'
    ? ` 嵌入当前退回 BM25（${st.embed_status}）。` : ' 嵌入不可用时自动退回 BM25。';
  $('#fallback-runtime-note').textContent = degradationText + embedText;
}

async function readSpaces({ preserveNotice = false } = {}) {
  try {
    const out = await api('/api/spaces');
    spacesView = out;
    $('#space-name').value = out.selected;
    $('#space-options').replaceChildren(...out.spaces.map(name => {
      const option = el('option'); option.value = name; return option;
    }));
    $('#space-status').textContent = `当前运行：${out.running || '未启动'} · 配置选中：${out.selected}` +
      (out.override ? ` · 本次启动固定：${out.override}` : '') +
      (out.restart_required ? ' · 重启系统后切换' : '');
    $('#space-store').textContent = out.store_path === ':memory:'
      ? '临时内存模式：配置身份无法确认或显式使用临时库，退出后数据不保留。'
      : `下次启动使用的数据库：${out.store_path}`;
    if (!preserveNotice) notice('#space-notice', '');
  } catch (err) { notice('#space-notice', err.message); }
}

function downloadJson(name, document) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(document, null, 2) + '\n'],
    { type: 'application/json;charset=utf-8' }));
  const link = el('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function bindConfig() {
  $('#space-name').addEventListener('input', event => {
    event.currentTarget.removeAttribute('aria-invalid');
    notice('#space-notice', '');
  });
  $('#btn-space-save').onclick = async () => {
    if (configHasDraft()) {
      notice('#space-notice', '配置表单或 JSON 有未保存修改，请先保存或重新读取，再选择空间。'); return;
    }
    const button = $('#btn-space-save');
    button.disabled = true;
    try {
      if (!spacesView) throw new Error('请先重新读取配置');
      const input = $('#space-name');
      const selectedSpace = input.value.trim();
      if (!/^[a-z0-9][a-z0-9_-]{0,63}$/.test(selectedSpace)) {
        input.setAttribute('aria-invalid', 'true');
        input.focus();
        throw new Error('空间名需以小写字母或数字开头，只能包含小写字母、数字、下划线或短横线，长度 1–64 位');
      }
      input.removeAttribute('aria-invalid');
      const out = await api('/api/spaces', { space: selectedSpace,
                                            revision: spacesView.revision });
      showConfig(await api('/api/config'));
      await readSpaces();
      notice('#space-notice', `已保存空间 ${out.selected}。点击旁边的「启动系统」或「重启并应用」生效。`);
      await refresh();
    } catch (err) { notice('#space-notice', err.message); }
    finally { button.disabled = false; }
  };
  $('#config-document').addEventListener('input', () => { configDirty = true; });
  $('#btn-config-reload').onclick = readConfig;
  $('#btn-config-import').onclick = () => $('#config-import').click();
  $('#config-import').onchange = async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    if (configDirty && !(await uiConfirm('导入会替换编辑器中尚未保存的内容，继续？'))) {
      event.target.value = ''; return;
    }
    await configAction(async () => {
      if (file.size > 1024 * 1024) throw new Error('配置文件上限为 1 MB');
      const documentText = (await file.text()).replace(/^\uFEFF/, '');
      await api('/api/config/validate', { document_text: documentText });
      $('#config-document').value = documentText;
      $('#config-advanced').open = true;
      configDirty = true;
      notice('#config-notice', '已导入并校验，通过「保存配置」写入共享文件。');
    });
    event.target.value = '';
  };
  $('#btn-config-validate').onclick = () => configAction(async () => {
    await api('/api/config/validate', { document_text: $('#config-document').value });
    notice('#config-notice', '校验通过。配置尚未保存。');
  });
  $('#btn-config-save').onclick = () => configAction(async () => {
    if (!configView) throw new Error('请先重新读取配置');
    const out = await api('/api/config', {
      document_text: $('#config-document').value, revision: configView.revision,
      replace_invalid: $('#config-repair').checked,
    });
    showConfig(out);
    await readSpaces();
    notice('#config-notice', '已保存共享 JSON。模型与存储配置在重新启动系统后生效；CLI / MCP 在下次启动时读取。');
    await refresh();
  });
  $('#btn-config-export').onclick = () => configAction(async () => {
    const out = await api('/api/config/validate', { document_text: $('#config-document').value });
    downloadJson('lmem.json', out.document);
    notice('#config-notice', '已导出脱敏 JSON。占位符只可在原配置中保留密钥；迁移到新机器时请填入密钥或 ENV:变量名。');
  });
  $('#btn-config-schema').onclick = () => configAction(async () => {
    downloadJson('lmem.schema.json', await api('/api/config/schema'));
  });

  for (const selector of ['#fallback-enabled', '#fb-protocol', '#fb-url', '#fb-model', '#fb-key', '#fb-clear-key']) {
    $(selector).addEventListener('input', () => { fallbackDirty = true; notice('#fallback-notice', ''); });
    $(selector).addEventListener('change', () => { fallbackDirty = true; });
  }
  $('#form-fallback').onsubmit = async (event) => {
    event.preventDefault();
    const enabled = $('#fallback-enabled').checked;
    const baseUrl = $('#fb-url').value.trim();
    const model = $('#fb-model').value.trim();
    if (enabled && $('#fb-protocol').value !== 'mock' && (!baseUrl || !model)) {
      notice('#fallback-notice', '启用备用模型前，请填写备用 Base URL 和模型名。'); return;
    }
    const apiKey = $('#fb-key').value.trim();
    if (apiKey && $('#fb-clear-key').checked) {
      notice('#fallback-notice', '填写新密钥与清除已存密钥不能同时选择。'); return;
    }
    let document;
    try {
      document = structuredDocument(draft => {
        const prior = draft.fallback;
        const protocol = $('#fb-protocol').value;
        const same = protocol === prior.protocol && baseUrl.replace(/\/+$/, '') === prior.base_url.replace(/\/+$/, '');
        draft.fallback = {
          enabled, protocol, base_url: baseUrl, model,
          api_key: $('#fb-clear-key').checked ? '' : apiKey || (same ? prior.api_key : ''),
          extra_body: same ? prior.extra_body : {},
        };
      });
    } catch (error) { notice('#fallback-notice', error.message); return; }
    await saveStructuredConfig('fallback', document,
      '备用模型配置已保存。重新启动系统后生效；此处的“已配置”不代表备用端点已通过网络探测。');
  };

  $('#form-source').oninput = event => {
    sourceDirty = true;
    notice('#source-notice', '');
    if (event.target.id === 'source-recall') sourceRecallPreference = event.target.checked;
    renderSourceOptions();
  };
  $('#form-source').onsubmit = async event => {
    event.preventDefault();
    if ($('#btn-source-save').disabled || !event.currentTarget.reportValidity()) return;
    const mode = $('#source-retention-mode').value;
    let document;
    try {
      document = structuredDocument(draft => {
        draft.memory.source_retention_minutes = mode === 'immediate' ? 0 :
          mode === 'indefinite' ? null : $('#source-retention-minutes').valueAsNumber;
        draft.memory.source_recall = sourceRecallPreference;
      });
    } catch (error) { notice('#source-notice', error.message); return; }
    await saveStructuredConfig('source', document, '原文设置已保存。启动或重启系统后应用于新写入的内容。');
  };

  $('#form-budget').oninput = () => { budgetDirty = true; notice('#budget-notice', ''); };
  $('#form-budget').onsubmit = async (event) => {
    event.preventDefault();
    const timeout = $('#answer-timeout');
    if (timeout.value && timeout.valueAsNumber <= 0) {
      notice('#budget-notice', '回答超时必须大于 0 秒，或留空。');
      timeout.focus();
      return;
    }
    let document;
    try {
      document = structuredDocument(draft => {
        draft.memory.typed_memory = $('#typed-memory').checked;
        draft.memory.adaptive_retrieval = $('#adaptive-retrieval').checked;
        draft.memory.answer_max_tokens = $('#answer-max-tokens').valueAsNumber;
        draft.memory.evidence_tokens = $('#evidence-tokens').valueAsNumber;
        draft.memory.answer_timeout_s = timeout.value ? timeout.valueAsNumber : null;
      });
    } catch (error) { notice('#budget-notice', error.message); return; }
    await saveStructuredConfig('budget', document, '检索与预算已保存。重新启动系统后生效。');
  };

  for (const selector of Object.values(RESILIENCE_INPUTS)) {
    $(selector).addEventListener('input', () => { resilienceDirty = true; notice('#resilience-notice', ''); });
  }
  $('#form-resilience').onsubmit = async (event) => {
    event.preventDefault();
    if (!event.currentTarget.reportValidity()) return;
    const values = Object.fromEntries(Object.entries(RESILIENCE_INPUTS)
      .map(([key, selector]) => [key, Number($(selector).value)]));
    if (values.index_retry_max_s < values.index_retry_min_s) {
      notice('#resilience-notice', '最长重试间隔不能小于最短重试间隔。');
      $('#rs-index-retry-max').focus(); return;
    }
    let document;
    try {
      document = structuredDocument(draft => { draft.resilience = values; });
    } catch (error) { notice('#resilience-notice', error.message); return; }
    await saveStructuredConfig('resilience', document,
      '故障恢复参数已保存。重新启动系统后生效；监听策略不受影响。');
  };
}

// ---------------------------------------------------------------- 渲染
function fig(id, value) {
  const n = $(id);
  if (n.textContent !== String(value)) {
    n.textContent = value;
    scramble(n);
  }
}

function renderListenBrief(listen) {
  // 命令栏「监听」字段与总览 ledger 行：只反映 /api/state.listen 的真实事实
  const field = $('#cmdbar-listen');
  const overview = $('#fig-listen');
  if (!listen) {
    field.textContent = '监听 关闭';
    field.classList.remove('is-alert');
    overview.textContent = '关闭';
    return;
  }
  const sel = listen.selected_sources || [];
  const attention = listen.attention || [];
  let text;
  if (attention.length) {
    text = '注意';
  } else if (!listen.enabled) {
    text = '关闭';
  } else if (!sel.length) {
    text = '待选择';
  } else {
    text = `已选 ${sel.length} 个 │ 缓冲 ${listen.buffered ?? 0} 轮`;
  }
  field.textContent = `监听 ${text}`;
  field.classList.toggle('is-alert', attention.length > 0);
  field.title = attention.length ? (attention[0].message || '') : '';
  overview.textContent = attention.length
    ? `注意 · ${attention[0].kind}`
    : listen.enabled
      ? (sel.length ? `已选 ${sel.length} 个 │ 缓冲 ${listen.buffered ?? 0} 轮` : '待选择 Agent')
      : '关闭';
}

// ---------------------------------------------------------------- P3 批次 toast
function noticeIngestBatch(latest) {
  // 权威源 state.history；id 变化才提示一次，同 id 不重复；首次加载只建基线
  if (!latest || !latest.batch_id) return;
  if (lastSeenBatchId === null) { lastSeenBatchId = latest.batch_id; return; }
  if (latest.batch_id === lastSeenBatchId) return;
  lastSeenBatchId = latest.batch_id;
  if (document.hidden) return;   // 后台页不堆叠 toast；history 仍是权威记录
  const toast = $('#ingest-toast');
  if (!toast) return;
  const flag = $('#ingest-toast-flag');
  const body = $('#ingest-toast-body');
  const tag = $('#ingest-toast-tag');
  flag.textContent = latest.level === 'warning' ? '有提醒' : '入库';
  body.textContent = latest.summary || latest.batch_id;
  tag.hidden = latest.llm !== 'mock';
  toast.hidden = false;
  toast.onclick = (e) => {
    if (e.target.closest('#ingest-toast-close')) return;
    location.hash = '#/listen';
    hideIngestToast();
  };
  clearTimeout(toastHideTimer);
  toastHideTimer = setTimeout(hideIngestToast, 8000);
}

function hideIngestToast() {
  clearTimeout(toastHideTimer);
  const toast = $('#ingest-toast');
  if (toast) toast.hidden = true;
}

// 旧 history 的 ⚠ 前缀归一（P4-4）：后端新文本不带前导 ⚠，前端统一加一次
function warnText(w) {
  const s = String(w || '').replace(/^⚠\s*/, '');
  return s ? `⚠ ${s}` : '';
}

function renderApiReport(r) {
  const box = $('#apistatus-log');
  const grid = el('div', 'api-report-grid');
  const addRow = (number, title, detail, status, attention = false) => {
    const row = el('section', `api-status-row${attention ? ' is-attention' : ''}`);
    row.append(el('span', 'chain-number', number));
    const content = el('div');
    content.append(el('b', '', title), el('p', '', detail || '—'));
    row.append(content, el('span', 'ef-state', status));
    grid.append(row);
  };
  const fallback = r.fallback || {};
  const degraded = r.degraded_to || '';
  const healthLabel = {
    ok: '可用', rate_limited: '限流中', insufficient_balance: '余额不足',
    auth_error: '密钥无效', model_error: '模型或参数错误',
    network_error: '网络不通', not_configured: '未配置',
  }[r.llm?.status] || '需检查';
  const mainConnection = [r.llm?.backend, r.llm?.model]
    .filter((value, index, values) => value && values.indexOf(value) === index).join(' │ ');
  const llmAttention = !!degraded || !['ok', 'not_configured'].includes(r.llm?.status || 'ok');
  addRow('01', '主模型', `${healthLabel}${mainConnection ? ` │ ${mainConnection}` : ''}`,
    degraded ? '已降级' : r.llm?.status === 'ok' ? '可用' : '需检查', llmAttention);
  const fallbackDetail = fallback.enabled
    ? `${fallback.protocol || 'openai'} │ ${fallback.model || '未填写模型'}${fallback.available ? ' │ 已配置，未单独探测' : ' │ 配置不完整'}`
    : '未启用；主模型失败后直接进入本地兜底';
  addRow('02', '备用模型', fallbackDetail,
    degraded === 'fallback' ? '使用中' : fallback.available ? '已配置' : '未启用', degraded === 'fallback');
  const localText = degraded === 'rules' ? '当前使用本地规则写入记忆'
    : degraded === 'evidence' ? '当前仅返回检索证据，不声称模型生成成功'
      : '主模型与备用模型不可用时，规则写入 / 证据返回';
  addRow('03', '本地兜底', localText,
    ['rules', 'evidence'].includes(degraded) ? '使用中' : '始终可用', ['rules', 'evidence'].includes(degraded));
  addRow('04', '检索降级', r.embed_summary || 'BM25 词法检索始终可用',
    r.embed_summary?.includes('ok') ? '可用' : 'BM25 可用');
  const notes = el('div', 'api-report-notes');
  if (degraded) {
    const label = { fallback: '备用模型', rules: '本地规则', evidence: '检索证据' }[degraded] || degraded;
    notes.append(el('p', 'ef-notice', `当前降级：${label}${r.llm_status ? ` │ ${String(r.llm_status).slice(0, 100)}` : ''}`));
  }
  const tip = {
    rate_limited: '限流中：等待重置；期间写入自动走备用模型或本地规则。',
    insufficient_balance: '余额不足：请充值或更换密钥。',
    auth_error: '密钥无效：请检查连接配置中的密钥。',
    network_error: '网络不通：检查代理或防火墙；写入会自动降级。',
    model_error: '模型名错误：在编辑连接中查询并选择模型。',
    not_configured: '配置不完整：填写服务地址与模型，或选择离线规则。',
  }[r.llm?.status];
  if (tip) notes.append(el('p', 'api-report-tip', tip));
  box.replaceChildren(grid, notes);
}

function renderOverview(st) {
  $('#page-overview').dataset.running = String(st.running);
  fig('#fig-cards', st.cards);
  fig('#fig-active', st.active);
  fig('#fig-sessions', st.sessions);
  fig('#fig-qa', st.qa);
  fig('#fig-ingest', st.ingest);
  const profile = st.profiles.find(p => p.active);
  const protocol = st.running ? st.llm : profile?.protocol;
  const tier = st.running ? st.embed : st.embed_tier;
  $('#fig-llm').textContent = ({
    mock: 'Mock 本地规则', openai: 'OpenAI Chat', openai_responses: 'OpenAI Responses',
    anthropic: 'Anthropic', gemini: 'Gemini', ollama: 'Ollama',
  })[protocol] || protocol || '—';
  $('#fig-embed').textContent = tier?.startsWith('none') ? 'BM25 词法检索' : tier || '—';
  $('#fig-profile').textContent = st.active_profile;
  $('#fig-space').textContent = currentSpace();
  const srv = document.getElementById('li-embedsrv');
  if (st.embed_server === null || st.embed_server === undefined) {
    srv.hidden = true;
  } else {
    srv.hidden = false;
    $('#fig-embedsrv').textContent = st.embed_server
      ? '在线' : '离线（启动时自动拉起）';
  }
  notice('#overview-notice', st.notice_overview || '系统运行中，可在当前空间记录、检索和管理记忆。');
  drawDialIfNeeded(st);
}

function renderState(st) {
  if (state && (currentSpace() !== (st.space || 'default') ||
      state.memory_revision !== st.memory_revision)) clearSpaceViews();
  state = st;
  if (activePage === 'overview') renderOverview(st);
  const pendingSpace = st.running && st.configured_space !== currentSpace();
  $('#cmdbar-space').textContent = currentSpace();
  document.body.dataset.running = String(st.running);
  $('#cmdbar-space').title = pendingSpace
    ? `当前运行 ${currentSpace()}；已保存 ${st.configured_space}，重启后切换`
    : `当前空间：${currentSpace()}。点击管理空间。`;
  $('#records-space').textContent = `当前空间：${currentSpace()}` +
    (pendingSpace ? ` · 已保存 ${st.configured_space}，重启后切换` : '');
  $('#records-start-help').hidden = st.running;
  $('#records-start-help').querySelector('span').textContent = st.derived_only
    ? '启动当前空间后可导入会话并检索派生事实。'
    : '保存笔记会启动当前空间，也可直接启动查看已有记忆。';
  $('#panel-note').hidden = st.derived_only;
  $('#panel-overview').hidden = !st.running;
  if (!st.running) clearFactGroups();
  const minutes = st.source_retention_minutes;
  const retention = st.derived_only ? '仅存事实' : minutes === 0 ? '立即清除' :
    minutes === null ? '长期保留' : Number.isInteger(minutes) ? `暂存 ${minutes} 分钟` : '读取中';
  const recall = minutes === 0 ? '' : !st.source_recall ? ' · 回查关闭' :
    st.running && st.llm === 'mock' ? ' · 离线不回查' : ' · 按需回查';
  $('#source-runtime').textContent = `${st.running ? '当前运行' : '已配置'} · ${retention}${recall}`;
  $('#records-policy').textContent = '这里仅展示提炼后的事实。' + storageNotice(st);
  $('#listen-archive-policy').textContent = archiveNotice() + '清理监听暂存不会删除已入库的内容。';
  $('#active-profile').textContent = `已保存连接 │ ${st.active_profile || '未选择'}`;
  renderConnectionOptions(st);
  renderFallbackChain(st);
  document.querySelectorAll('[data-act="add-record"] span').forEach(label => {
    label.textContent = st.derived_only ? '导入会话' : '记录一条记忆';
  });
  $('#btn-start').classList.toggle('go', !st.running);
  $('#btn-start').classList.toggle('record-button', st.running);
  $('#btn-first-record').classList.toggle('record-button', !st.running);
  $('#btn-first-record').classList.toggle('go', st.running);
  $('#btn-start span').textContent = st.running ? '重启系统' : '启动系统';
  $('#btn-start-link').textContent = st.running ? '重启系统' : '启动系统';
  $('#btn-start-config').textContent = st.running ? '重启并应用' : '启动系统';
  const dataKey = JSON.stringify([st.space, st.running, st.cards, st.active, st.sessions]);
  if (dataKey !== lastRecordsKey) {
    lastRecordsKey = dataKey;
    if (location.hash === '#/records') loadRecords($('#search-q').value.trim());
  }
  $('#cmdbar-status').textContent = document.body.dataset.busy === '1' ? '忙碌' : (st.running ? '运行中' : '未启动');
  renderPageStatus();
  renderListenBrief(st.listen);
  if (st.listen && st.listen.latest_batch) noticeIngestBatch(st.listen.latest_batch);
  renderProfiles(st);
}

function drawDialIfNeeded(st) {
  const counts = { profile: 0, atom: 0, fact: 0, note: 0, ...st.by_kind };
  const key = JSON.stringify([st.running, st.cards, st.active, counts]);
  if (key === lastDialKey) return;
  lastDialKey = key;
  const entries = Object.entries(counts).map(([kind, count], i) => ({
    kind, count, color: 'var(--kind-' + (i % 4) + ')',
  }));
  drawDial($('#segments'), entries, st.cards);
  const list = $('#breakdown');
  list.replaceChildren();
  $('#active-share').textContent = st.cards ? Math.round(100 * st.active / st.cards) + '%' : '—';
  for (const { kind, count, color } of entries) {
    const percent = st.cards ? 100 * count / st.cards : 0;
    const li = el('li');
    const button = el('button');
    button.type = 'button';
    button.style.setProperty('--swatch', color);
    button.append(el('span', '', KIND_CN[kind] || kind), el('b', '', count + ' 张'),
      el('span', 'kind-share', st.cards ? parseFloat(percent.toFixed(1)) + '%' : '—'));
    button.disabled = !count || !Object.hasOwn(KIND_CN, kind);
    button.addEventListener('click', () => {
      $('#sel-kind').value = kind;
      $('#search-q').value = '';
      location.hash = '#/records';
    });
    li.append(button);
    list.append(li);
  }
}

function renderProfiles(st) {
  const key = JSON.stringify(st.profiles);
  if (key === lastProfilesKey) return;
  lastProfilesKey = key;
  const ul = $('#profiles');
  ul.replaceChildren();
  st.profiles.forEach((p, i) => {
    const li = el('li');
    const main = el('div');
    const title = el('div');
    title.append(
      el('b', 'ef-field', `No.${String(i + 1).padStart(3, '0')}`),
      el('strong', '', p.name));
    if (p.active) title.append(el('span', 'ef-state', '当前'));
    main.append(title);
    const meta = el('div', 'meta');
    meta.append(el('span', 'ef-field', p.describe));
    meta.append(el('span', 'ef-field', p.key_source));
    if (p.note) meta.append(el('span', 'ef-field', p.note));
    main.append(meta);
    li.append(main);
    const acts = el('div', 'acts');
    const use = el('button', 'ef-btn small', p.active ? '使用中' : '设为当前');
    use.disabled = p.active;
    use.dataset.act = 'profile-use'; use.dataset.name = p.name;
    const edit = el('button', 'ef-btn small', '编辑');
    edit.dataset.act = 'profile-edit'; edit.dataset.name = p.name;
    const del = el('button', 'ef-btn small danger', '删除');
    del.dataset.act = 'profile-del'; del.dataset.name = p.name;
    acts.append(use, edit, del);
    li.append(acts);
    ul.append(li);
  });
}

function openEditor(p, originalName) {
  resetModelQuery('pf');
  editingProfile = p ? (originalName !== undefined ? originalName : p.name) : null;
  $('#panel-editor').hidden = false;
  $('#editor-title').textContent = editingProfile ? '编辑连接' : '新建连接';
  $('#pf-name').value = p ? p.name : '';
  $('#pf-protocol').value = p ? p.protocol : 'openai';
  $('#pf-url').value = p ? p.base_url : '';
  $('#pf-model').value = p ? p.model : '';
  $('#pf-key').value = '';
  $('#pf-clear-key').checked = false;
  updateProfileProtocol();
  const cm = $('#pf-check-msg'); cm.hidden = true; cm.textContent = '';
  $('#panel-editor').scrollIntoView({ block: 'nearest' });
  $('#pf-name').focus({ preventScroll: true });
}

function closeEditor() {
  resetModelQuery('pf');
  editingProfile = null;
  $('#pf-key').value = '';
  $('#panel-editor').hidden = true;
}

const apiEmbeddingProtocols = ['openai', 'gemini', 'ollama'];

function renderConnectionOptions(st) {
  const key = JSON.stringify([st.presets, st.embed_presets]);
  if (key !== lastConnectionOptions) {
    lastConnectionOptions = key;
    for (const [id, templates, action, title] of [
      ['#presets', st.presets, 'preset', '连接模板'],
      ['#embed-presets', st.embed_presets, 'embed-preset', '嵌入模板'],
    ]) {
      const list = $(id);
      list.replaceChildren(el('span', 'ef-field', title));
      for (const template of templates || []) {
        const button = el('button', 'ef-chip', template.name);
        button.type = 'button'; button.dataset.act = action;
        button.title = template.note || '';
        list.append(button);
      }
    }
  }
  if (!embedDirty) {
    const tier = $('#embed-tier');
    tier.querySelectorAll('[data-legacy]').forEach(option => option.remove());
    const legacy = st.embed_tier !== 'none' && !apiEmbeddingProtocols.includes(st.embed_tier);
    if (legacy) {
      const option = el('option', '', `已保存的旧配置：${st.embed_tier}`);
      option.value = st.embed_tier; option.dataset.legacy = 'true';
      tier.append(option);
    }
    tier.value = st.embed_tier;
    $('#em-url').value = st.embedding?.base_url || '';
    $('#em-model').value = st.embedding?.model || '';
    $('#embed-api-fields').hidden = !apiEmbeddingProtocols.includes(tier.value);
    $('#em-url').placeholder = endpointHint(tier.value);
    notice('#embed-legacy-notice', legacy
      ? '当前保留旧版配置。可选择通用嵌入 API 填写自己的服务，或切换 BM25；保存后再启动生效。' : '');
  }
}

function modelDraft(kind) {
  return {
    protocol: kind === 'pf' ? $('#pf-protocol').value : $('#embed-tier').value,
    base_url: $(`#${kind}-url`).value.trim(),
    api_key: $(`#${kind}-key`).value.trim(),
    clear_api_key: $(`#${kind}-clear-key`).checked,
    original: kind === 'pf' ? editingProfile : null,
    purpose: kind === 'em' ? 'embedding' : 'llm',
  };
}

function resetModelQuery(kind) {
  modelRequests[kind]?.abort();
  modelRequests[kind] = null;
  $(kind === 'pf' ? '#btn-list-models' : '#btn-list-embed-models').disabled = false;
  $(kind === 'pf' ? '#btn-list-models' : '#btn-list-embed-models').removeAttribute('aria-busy');
  $(kind === 'pf' ? '#dl-models' : '#em-models').replaceChildren();
  $(`#${kind}-model-choice`).replaceChildren();
  $(`#${kind}-model-choice-field`).hidden = true;
  $(`#${kind}-models-msg`).textContent = kind === 'pf'
    ? '无需知道模型名；填写地址和密钥后点击「查询模型」。'
    : '查询无需模型名。服务可能同时返回聊天模型，请选择支持嵌入的模型。';
}

// The text field is the value used by Save and Test, including datalist picks.
// A stale selection would prevent re-selecting the same model after a manual edit.
function syncModelChoice(kind) {
  const select = $(`#${kind}-model-choice`);
  select.value = $(`#${kind}-model`).value.trim();
  if (select.selectedIndex < 0) select.selectedIndex = 0;
}

// Examples appear only as hints after selecting a protocol. The user supplies the endpoint.
function endpointHint(protocol) {
  if (protocol === 'gemini') return 'https://generativelanguage.googleapis.com/v1beta';
  if (protocol === 'ollama') return 'http://localhost:11434';
  return 'https://your-service.example/v1';
}

function updateProfileProtocol() {
  $('#pf-url').placeholder = endpointHint($('#pf-protocol').value);
  const offline = $('#pf-protocol').value === 'mock';
  for (const id of ['pf-url', 'pf-key', 'pf-model', 'pf-clear-key', 'btn-list-models'])
    $(`#${id}`).disabled = offline;
  if (offline) $('#pf-models-msg').textContent = '离线规则无需模型名、服务地址或密钥。';
}

async function queryModels(kind) {
  if (modelRequests[kind]) return;
  resetModelQuery(kind);
  const draft = modelDraft(kind);
  if (draft.protocol === 'mock') { updateProfileProtocol(); return; }
  const controller = new AbortController();
  modelRequests[kind] = controller;
  const button = $(kind === 'pf' ? '#btn-list-models' : '#btn-list-embed-models');
  const msg = $(`#${kind}-models-msg`);
  const trigger = document.activeElement;
  button.disabled = true; button.setAttribute('aria-busy', 'true');
  msg.textContent = '正在查询服务提供的模型列表…';
  try {
    const out = await api('/api/profiles/models', { draft }, controller.signal);
    if (modelRequests[kind] !== controller || JSON.stringify(modelDraft(kind)) !== JSON.stringify(draft)) return;
    msg.textContent = out.message || '查询未返回模型，可手动输入模型名。';
    if (out.detail) msg.textContent += ` ${out.detail}`;
    if (out.ok && out.models?.length) {
      const list = $(kind === 'pf' ? '#dl-models' : '#em-models');
      const select = $(`#${kind}-model-choice`);
      const prompt = el('option', '', '请选择一个模型');
      prompt.value = ''; prompt.disabled = true;
      select.append(prompt);
      for (const name of out.models) {
        const option = el('option', '', name); option.value = name;
        select.append(option);
        list.append(option.cloneNode(true));
      }
      syncModelChoice(kind);
      $(`#${kind}-model-choice-field`).hidden = false;
      if (kind === 'em') msg.textContent += ' 请确认所选模型支持嵌入；列表也可能包含聊天模型。';
      // Disabling a clicked button can return focus to the document. Don't
      // steal focus if the user moved to another field while awaiting the list.
      if (document.activeElement === trigger || document.activeElement === document.body) select.focus();
    }
  } catch (error) {
    if (error.name !== 'AbortError' && modelRequests[kind] === controller)
      msg.textContent = `查询失败：${error.message}。可修正后重试，或手动输入模型名。`;
  } finally {
    if (modelRequests[kind] === controller) {
      modelRequests[kind] = null;
      button.disabled = false; button.removeAttribute('aria-busy');
    }
  }
}

// ---------------------------------------------------------------- 动作
async function refresh() {
  const generation = spaceViewGeneration;
  try {
    const snapshot = await api('/api/state');
    if (generation !== spaceViewGeneration) return;
    renderState(snapshot);
    lastListenOkAt = Date.now();
  } catch (e) { /* 轮询失败静默，下一轮重试 */ }
}

async function startSystem() {
  if (startingInFlight) return;
  startingInFlight = true;
  const buttons = [...document.querySelectorAll('[data-act="start"]')];
  buttons.forEach(button => { button.disabled = true; button.setAttribute('aria-busy', 'true'); });
  try {
    if (configHasDraft()) {
      if (configDirty) $('#config-advanced').open = true;
      notice('#config-notice', '配置表单或 JSON 编辑器有未保存的修改。请先保存或重新读取，再启动系统。');
      setStatus('配置有未保存修改，请先到配置页保存或重新读取');
      return;
    }
    if (state?.running &&
        !(await uiConfirm(`当前空间 ${currentSpace()}，重启后使用 ${state.configured_space || currentSpace()}。确认应用新配置？`))) return;
    clearSpaceViews();
    setStatus('启动中', true);
    const out = await api('/api/start', {});
    notice('#overview-notice',
      `空间 ${out.space || 'default'} 已就绪（${out.llm} / ${out.embed}，记忆卡 ${out.cards} 张）。` +
      '在「记忆库」中记录或搜索。');
    setStatus(`空间 ${out.space || 'default'} 已就绪`);
    notice('#link-notice', `系统已启动：${out.llm} / ${out.embed}。`);
    notice('#space-notice', `空间 ${out.space || 'default'} 已启动。`);
  } catch (e) {
    notice('#overview-notice', `启动失败：${e.message}`);
    notice('#link-notice', `启动失败：${e.message}`);
    notice('#space-notice', `启动失败：${e.message}`);
    setStatus('启动失败');
  } finally {
    startingInFlight = false;
    buttons.forEach(button => { button.disabled = false; button.removeAttribute('aria-busy'); });
    await refresh();
    if (configView) {
      try {
        const out = await api('/api/config');
        // A draft keeps its original revision for conflict detection.
        if (configDirty) renderConfigMeta(out);
        else showConfig(out);
      } catch (e) { notice('#config-notice', `配置状态读取失败：${e.message}`); }
      await readSpaces({ preserveNotice: true });
    }
  }
}

function openRecordForm() {
  if (activePage !== 'records') {
    window.addEventListener('hashchange', openRecordForm, { once: true });
    location.hash = '#/records';
    return;
  }
  clearNoteNotice();
  const derived = state?.derived_only;
  $(derived ? '#panel-import' : '#panel-note').open = true;
  $(derived ? '#ingest-text' : '#note-text').focus();
}

function clearNoteNotice() {
  $('#note-notice').replaceChildren();
  notice('#note-notice', '');
}

async function saveNote(event) {
  event.preventDefault();
  const input = $('#note-text');
  const text = input.value;
  if (!text.trim()) {
    notice('#note-notice', '请填写笔记内容。');
    return;
  }
  if (!state?.running && configHasDraft()) {
    notice('#note-notice', '请先保存或重新读取未保存的配置。');
    return;
  }
  const button = $('#btn-save-note');
  if (button.disabled) return;
  button.disabled = input.disabled = true;
  button.setAttribute('aria-busy', 'true');
  notice('#records-notice', '');
  notice('#note-notice', '正在保存笔记…');
  try {
    const out = await api('/api/note', { text });
    await refresh();
    if (out.space !== currentSpace() || out.memory_revision !== state?.memory_revision) return;
    if (out.status === 'skipped_tombstone') {
      notice('#note-notice', '这条笔记已遗忘。可在记忆库查看并恢复已有笔记。');
      input.value = text;
      return;
    }
    input.value = '';
    const storage = out.persistent ? '' : '当前空间为临时内存，退出后数据会丢失。';
    if (out.status === 'archived_only') {
      if (state.source_retention_minutes === 0 || state.derived_only) {
        input.value = text;
        notice('#note-notice', '未提炼出可靠事实，未保存笔记或原文。可修改内容后重试。');
        return;
      }
      const minutes = state.source_retention_minutes;
      const kept = minutes === null ? '原文不设到期时间。' : `原文暂存 ${minutes} 分钟。`;
      notice('#note-notice', '未提炼出可靠事实，未生成记忆卡。' + kept +
        '可改写为简短事实，或配置模型后使用「导入」。' + storage);
      if (out.session_id) {
        const purge = el('button', 'ef-btn small danger', '清除此笔记归档…');
        purge.type = 'button';
        purge.dataset.act = 'session-purge';
        purge.dataset.sessionId = out.session_id;
        purge.dataset.view = out.memory_revision;
        $('#note-notice').append(' ', purge);
      }
      return;
    }
    notice('#note-notice', '');
    const status = out.status === 'already_saved' ? '这条笔记已保存过。' : '已保存提炼后的记忆。' + storageNotice(state);
    notice('#records-notice', `${status}${storage}可在上方按关键词搜索。`);
    $('#search-q').value = '';
    $('#sel-kind').value = '';
    await loadRecords('', true);
    if (activePage === 'records') $('#search-q').focus();
  } catch (error) {
    notice('#note-notice', `保存失败：${error.message}`);
  } finally {
    button.disabled = input.disabled = false;
    button.removeAttribute('aria-busy');
  }
}

let factsView = null;
let factsRequest = 0;
function clearFactGroups() {
  factsRequest++;
  factsView = null;
  $('#fact-groups').replaceChildren();
  $('#fact-caption').textContent = '';
}

function renderFactGroups() {
  if (!factsView) return;
  const view = $('#fact-views [aria-pressed="true"]').dataset.view;
  const groups = factsView[view];
  const descriptions = {
    profile: '仅展示当前有效的个人语义事实，相同事实合并展示。',
    changes: '仅展示有明确替代关系的历史事实和后续事实。',
    related: '同一条消息中的事实，每组最多显示 8 条。'
  };
  const count = factsView.counts[view];
  $('#fact-caption').textContent = descriptions[view] + (count ? ` 共 ${count} 组` : ' 暂无记录');
  const list = $('#fact-groups');
  list.replaceChildren();
  for (const group of groups) {
    const row = el('li');
    for (const item of (view === 'profile' ? [group] : group)) {
      const block = el('div', 'fact-node');
      const label = view === 'profile' ? `${item.cards} 张卡 · ${item.sources} 条来源` :
        view === 'changes' ? (item.status === 'superseded' ? '已替换' : '有效') : item.memory_type_label;
      block.append(el('small', '', [item.date, label].filter(Boolean).join('　')), el('span', '', item.content));
      row.append(block);
    }
    list.append(row);
  }
}

async function loadFactGroups() {
  if (!state?.running || !$('#panel-overview').open || activePage !== 'records') return;
  const request = ++factsRequest;
  try {
    const view = await api('/api/records/overview');
    if (request !== factsRequest) return;
    factsView = view;
    renderFactGroups();
  } catch (error) {
    if (request !== factsRequest) return;
    clearFactGroups();
    $('#fact-caption').textContent = `读取失败：${error.message}`;
  }
}

let lastRecordsRender = '';
async function loadRecords(query, force) {
  try {
    const kind = $('#sel-kind') ? $('#sel-kind').value : '';
    const params = new URLSearchParams();
    if (query) params.set('q', query);
    if (kind) params.set('kind', kind);
    const out = await api(`/api/records${params.toString() ? '?' + params : ''}`);
    if (out.space && out.space !== currentSpace()) return;
    const rk = JSON.stringify([query, kind, state?.running, out.total, out.rows]);
    if (!force && rk === lastRecordsRender) return;
    loadFactGroups();
    lastRecordsRender = rk;
    lastRecordsCache.rows = out.rows;
    $('#record-detail').hidden = true;
    $('#record-detail').replaceChildren();
    $('#records-count').textContent = `显示 ${out.rows.length} │ 共 ${out.total} 张`;
    $('#records-empty').hidden = !state?.running || out.rows.length > 0;
    $('#records-empty').textContent = query || kind ? '没有匹配的记忆。请更换关键词或选择其他类型。' : '保存笔记或导入会话后，可在这里查看记忆。';
    const ul = $('#records');
    ul.replaceChildren();
    out.rows.forEach((r, i) => {
      const li = el('li');
      // 可点区域用原生 button（Enter/Space 与可见焦点），不用 onclick div
      const btn = el('button', 'row-open');
      const title = el('div');
      const st = r.status || (r.expired ? 'superseded' : 'active');
      title.append(
        el('span', 'ef-tag', `No.${String(i + 1).padStart(3, '0')}`),
        el('span', 'ef-state', KIND_CN[r.kind] || r.kind));
      if (st !== 'active') title.append(el('span', 'ef-tag', STATUS_CN[st] || st));
      btn.append(title);
      const meta = el('div', 'meta');
      meta.append(el('span', 'ef-field',
        [r.memory_type_label, (r.date || '无日期').replaceAll('-', '.')].filter(Boolean).join(' · ')));
      btn.append(meta);
      btn.append(el('div', '', r.content));
      btn.dataset.act = 'record-open';
      btn.dataset.id = r.id;
      li.append(btn);
      ul.append(li);
    });
  } catch (e) { notice('#records-notice', `读取失败：${e.message}`); }
}

const STATUS_CN = { active: '有效', scheduled: '尚未生效', superseded: '已超替', corrected: '已更正', manual_invalid: '手动失效', forgotten: '已遗忘' };

function showRecordDetail(r) {
  const d = $('#record-detail');
  d.hidden = false;
  const status = r.status || (r.expired ? 'superseded' : 'active');
  const f = el('span', 'ef-field',
    `编号 ${r.id} │ ${r.memory_type_label} · ${KIND_CN[r.kind] || r.kind} │ 日期 ${(r.date || '').replaceAll('-', '.') || '—'} │ 状态 ${STATUS_CN[status] || status}` +
    (typeof r.access_count === 'number' ? ` │ 引用 ${r.access_count} 次` : ''));
  const body = el('div', '', r.content);
  const acts = el('p', 'ef-actions');
  if (status === 'forgotten') {
    const btnR = el('button', 'ef-btn small', '恢复（清除遗忘标记）');
    btnR.dataset.act = 'record-restore';
    btnR.dataset.id = r.id;
    acts.append(btnR);
  } else {
    const restore = status !== 'active' && status !== 'scheduled';
    const btnV = el('button', 'ef-btn small',
                    restore ? '恢复生效' : '标记失效（保留历史）');
    btnV.dataset.act = 'record-validity';
    btnV.dataset.id = r.id;
    btnV.dataset.active = restore ? '1' : '';
    if (status === 'superseded' || status === 'corrected') {
      btnV.disabled = true;   // 超替卡保留历史，禁止复活为并存 current
      btnV.title = '超替卡保留历史版本；恢复生效请先处理新卡';
    }
    acts.append(btnV);
  }
  const btnD = el('button', 'ef-btn small danger', '删除');
  btnD.dataset.act = 'record-delete';
  btnD.dataset.id = r.id;
  acts.append(btnD);
  if (r.session_id) {
    const btnP = el('button', 'ef-btn small danger', '清除来源会话…');
    btnP.dataset.act = 'session-purge';
    btnP.dataset.sessionId = r.session_id;
    acts.append(btnP);
  }
  d.replaceChildren(f, body, acts);
  d.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ------------------------------------------------------------ 自然语言遗忘
let forgetPlan = null;

async function submitForgetPreview(e) {
  e.preventDefault();
  const req = $('#forget-request').value.trim();
  if (!req) { notice('#records-notice', '遗忘请求不能为空。'); return; }
  const box = $('#forget-preview');
  box.hidden = false;
  box.replaceChildren(el('div', '', '正在定位候选记忆并圈定范围…'));
  try {
    const out = await api('/api/forget/preview',
      { request: req, request_type: $('#forget-type').value });
    renderForgetPreview(out);
  } catch (err) {
    box.replaceChildren(el('div', '', `预览失败：${err.message || err}`));
  }
}

function renderForgetPreview(out) {
  const box = $('#forget-preview');
  box.hidden = false;
  if (out.status === 'dry_run' || out.status === 'needs_confirmation') {
    forgetPlan = out;
    const head = el('div', 'ef-field',
      `空间 ${currentSpace()}：匹配 ${out.selected.length} 张卡（候选 ${out.n_candidates || '—'}，置信度 ${out.confidence ?? '—'}）。确认后软失效，可随时恢复：`);
    const list = el('div');
    (out.selected || []).forEach(s => {
      const row = el('div');
      const cb = el('input');
      cb.type = 'checkbox'; cb.checked = true; cb.dataset.fid = s.id;
      row.append(cb, el('span', 'ef-tag', s.id),
        el('span', 'ef-state', STATUS_CN[s.status] || s.status),
        el('span', '', s.content || '该记忆已不可用'));
      list.append(row);
    });
    for (const s of out.dependents || []) {
      const row = el('div');
      row.append(el('span', 'ef-tag', s.id), el('span', 'ef-state', '随来源一同遗忘'),
        el('span', '', s.content || '该记忆已不可用'));
      const update = () => {
        row.hidden = ![...list.querySelectorAll('input[data-fid]:checked')]
          .some(cb => s.parent_ids.includes(cb.dataset.fid));
      };
      list.addEventListener('change', update);
      list.append(row);
    }
    const acts = el('p', 'ef-actions');
    const btnC = el('button', 'ef-btn go', `确认遗忘（token 5 分钟内有效）`);
    btnC.dataset.act = 'forget-confirm';
    acts.append(btnC);
    box.replaceChildren(head, list, acts);
  } else {
    forgetPlan = null;
    const msg = {
      no_match: '没有找到与请求匹配的记忆（宁可不执行，不扩大范围）。',
      already_forgotten: '目标记忆此前已被遗忘（幂等，本次未改动）。',
      broad_request: '请求范围过宽（如「忘掉所有记忆」）：请改窄，例如「忘掉我的住址」。',
      failed: `执行失败：${out.error_class || '未知'}（未做任何改动）`,
    }[out.status] || `状态：${out.status}`;
    box.replaceChildren(el('div', '', msg));
  }
  loadForgetAudit();
}

async function forgetApprovalHash(plan, ids) {
  if (ids.length === plan.selected.length) return plan.approval_hash;
  // Mirror approval_hash in memory/forget.py when only a subset is checked.
  const encoder = new TextEncoder();
  const digest = plan.plan_hash.match(/../g).map(byte => parseInt(byte, 16));
  const bytes = new Uint8Array([...encoder.encode('lmem-approval-v1'), 0, ...digest,
    ...encoder.encode(JSON.stringify([...ids].sort()))]);
  const hash = await crypto.subtle.digest('SHA-256', bytes);
  return [...new Uint8Array(hash)].map(b => b.toString(16).padStart(2, '0')).join('');
}

async function confirmForget() {
  if (!forgetPlan) return;
  const plan = forgetPlan;
  const view = state?.memory_revision;
  const ids = [...document.querySelectorAll('#forget-preview input[data-fid]')]
    .filter(cb => cb.checked).map(cb => cb.dataset.fid);
  if (!ids.length) { notice('#records-notice', '请至少勾选一张卡。'); return; }
  const linked = s => s.parent_ids?.some(id => ids.includes(id));
  if (plan.selected.some(s => !ids.includes(s.id) && linked(s))) {
    notice('#records-notice', '请同时勾选依赖该来源的记忆卡，或取消勾选对应来源。');
    return;
  }
  const extra = (plan.dependents || []).filter(linked).length;
  const detail = extra ? `，其中 ${extra} 张依赖所选事实` : '';
  if (!(await uiConfirm(`在空间 ${currentSpace()} 中软失效 ${ids.length + extra} 张记忆卡${detail}？（可从记忆库列表恢复）`, { danger: true }))) return;
  try {
    const out = await api('/api/forget/confirm',
      { token: plan.token, approved_ids: ids, approval_hash: await forgetApprovalHash(plan, ids) }, undefined, view);
    const box = $('#forget-preview');
    box.hidden = false;
    box.replaceChildren(el('div', '',
      out.status === 'executed' ? `已遗忘 ${out.count ?? (out.forgotten || []).length} 张卡（request ${out.request_id}）。` :
      `未执行：${out.status}${out.reason_code ? '（' + out.reason_code + '）' : ''}`));
    forgetPlan = null;
    loadRecords($('#search-q').value.trim(), true); refresh(); loadForgetAudit();
  } catch (e) { notice('#records-notice', e.message); }
}

async function loadForgetAudit() {
  const box = $('#forget-audit');
  if (!box) return;
  try {
    const out = await api('/api/forget/audit', {});
    const rows = out.rows || [];
    if (!rows.length) { box.replaceChildren(); return; }
    const head = el('p', 'ef-field', '最近遗忘审计（#hash8 · 类型 · 状态 · N）：');
    const list = el('div');
    rows.slice(0, 8).forEach(r => {
      list.append(el('div', '',
        `#${r.request_sha8} · ${r.request_type} · ${r.status} · ${r.n_selected}`));
    });
    box.replaceChildren(head, list);
  } catch (e) { /* 审计失败不打扰主流程 */ }
}

async function activateProfile(name) {
  try {
    await api('/api/profiles/activate', { name });
    notice('#link-notice', `当前连接：${name}。「启动系统」后生效。`);
    refresh();
  } catch (e) { notice('#link-notice', e.message); }
}

async function deleteProfile(p) {
  if (!(await uiConfirm(`删除连接「${p.name}」？`, { danger: true }))) return;
  try {
    await api('/api/profiles/delete', { name: p.name });
    if (editingProfile === p.name) closeEditor();
    notice('#link-notice', `已删除「${p.name}」。`);
    refresh();
  } catch (e) { notice('#link-notice', e.message); }
}

let assistantBusy = false;
let assistantRequest = 0;

function clearAssistantStatus() {
  assistantRequest++;
  $('#assistant-status').replaceChildren();
  $('#assistant-next').hidden = $('#assistant-probe-result').hidden = true;
  notice('#assistant-result', '');
}

function assistantSelection() {
  return { agent: $('#assistant-name').value, mode: $('#assistant-mode').value,
           space: state?.configured_space || currentSpace() };
}

function renderAssistantControls() {
  const auto = $('#assistant-mode').querySelector('[value="automatic"]');
  auto.disabled = !!(state?.configured_derived_only ?? state?.derived_only);
  if (auto.disabled) $('#assistant-mode').value = 'on-demand';
  const { agent, mode, space } = assistantSelection();
  const local = agent !== 'chatgpt';
  $('#assistant-space').textContent = '当前记忆空间 · ' + space;
  $('#assistant-mode-field').hidden = $('#assistant-actions').hidden = !local;
  $('#assistant-chatgpt').hidden = local;
  $('#assistant-permission').hidden = !local;
  $('#assistant-permission').textContent = mode === 'automatic'
    ? '应用后允许记录这个助手的对话，并在后续会话中提供相关记忆。' +
      archiveNotice() +
      '抽取使用空间配置的本地或远程模型。助手启动本地记忆服务后可关闭桌面版。'
    : (auto.disabled ? '此空间仅保存派生记忆，可按需保存或查找。'
      : '助手可按请求保存或查找记忆。切换到此方式会关闭这个助手的自动记录和回忆。');
  $('#assistant-apply').textContent = mode === 'automatic' ? '开启自动记忆' : '启用按需记忆';
  $('#assistant-name').disabled = $('#assistant-mode').disabled = assistantBusy;
  $('#assistant-apply').disabled = $('#assistant-check').disabled = assistantBusy || !state;
}

async function refreshAssistant() {
  renderAssistantControls();
  const { agent, space } = assistantSelection();
  const request = ++assistantRequest;
  if (agent === 'chatgpt' || !state) return;
  try {
    const data = await api('/api/onboarding/status?' + new URLSearchParams({ agent, space }));
    if (request !== assistantRequest) return;
    const labelTime = (ts) => typeof ts === 'number'
      ? new Date(ts * 1000).toLocaleString() : String(ts || '').replace('T', ' ');
    const latest = (...values) => {
      const stamp = (v) => typeof v === 'number' ? v * 1000 : Date.parse(v);
      return values.filter(Boolean).sort((a, b) => stamp(b) - stamp(a))[0];
    };
    const row = (name, value) => [el('dt', '', name), el('dd', '', value)];
    const event = latest(data.last_event, data.last_mcp_write_at, data.last_mcp_read_at);
    const written = latest(data.last_hook_write_at, data.last_mcp_write_at);
    const recall = data.last_recall_at;
    const outcome = { returned: '已返回相关证据', no_evidence: '没有匹配证据',
      timeout: '检索超时', unavailable: '服务暂不可用' };
    $('#assistant-status').replaceChildren(
      ...row('空间配置', data.configured
        ? (data.automatic ? '自动记忆已配置' : (data.capture ? '监听已开启，自动回忆待配置' : '按需记忆已配置'))
        : '尚未绑定当前空间'),
      ...row('助手活动', event ? labelTime(event) : '尚未观察到助手事件或工具调用'),
      ...row('最近写入', written ? labelTime(written)
        : (data.buffered_rounds ? `等待入库 · ${data.buffered_rounds} 轮` : '尚未观察到写入')),
      ...(data.last_lookup_at ? row('最近检索', labelTime(data.last_lookup_at) + ' · ' +
        (outcome[data.last_lookup_result] || data.last_lookup_result)) : []),
      ...row('最近自动回忆', recall ? `${labelTime(recall)} · 返回 ${data.returned_cards} 张证据` : '尚未返回相关证据'),
      ...(data.last_error ? row('监听异常', data.last_error) : []));
    const next = $('#assistant-next');
    next.hidden = !data.configured && !data.disabled_hint;
    next.textContent = data.disabled_hint || (data.automatic ? (data.review_hint || '') + ' ' : '') +
      '改动生效前请完全退出并重新打开助手。可以先告诉它一条偏好，再开一个新会话询问。';
  } catch (err) {
    if (request === assistantRequest) {
      $('#assistant-next').hidden = true;
      $('#assistant-status').replaceChildren(el('dt', '', '状态读取失败'), el('dd', '', err.message));
    }
  }
}

function bindAssistant() {
  $('#assistant-name').onchange = () => { clearAssistantStatus(); refreshAssistant(); };
  $('#assistant-mode').onchange = () => { clearAssistantStatus(); refreshAssistant(); };
  async function run(apply) {
    if (assistantBusy || !state) return;
    const selected = assistantSelection();
    if (selected.agent === 'chatgpt') return;
    assistantBusy = true;
    $('#assistant-probe-result').hidden = true;
    renderAssistantControls();
    try {
      if (apply) {
        notice('#assistant-result', '正在配置助手…');
        const out = await api('/api/onboarding/apply', selected);
        await refresh();
        const completed = out.steps.map(s => s.step + (s.path ? ' · ' + s.path : '') +
          (s.backup ? '（备份 ' + s.backup + '）' : '')).join('\n');
        notice('#assistant-result', (out.ok ? '已应用设置' : `${out.failed_step}失败 · ${out.message}`) +
          (completed ? '\n' + completed : ''));
        if (!out.ok) return;
      }
      const result = $('#assistant-probe-result');
      result.hidden = false;
      result.textContent = '正在验证本机记忆服务…';
      const probe = await api('/api/onboarding/probe', selected);
      result.textContent = probe.message;
    } catch (err) {
      $('#assistant-probe-result').hidden = true;
      notice('#assistant-result', err.message);
    } finally {
      assistantBusy = false;
      refreshAgents();
      await refreshAssistant();
    }
  }
  $('#assistant-form').onsubmit = (event) => { event.preventDefault(); run(true); };
  $('#assistant-check').onclick = () => run(false);
}

async function refreshAgents() {
  try {
    const out = await api('/api/agents');
    $('#agents-count').textContent = `已写入配置 ${out.configured} / ${out.agents.length}`;
    const badge = $('#nav-agents-count');
    badge.hidden = !out.configured;
    badge.textContent = out.configured;
    const key = JSON.stringify(out.agents);
    if (key === lastAgentsKey) return;
    lastAgentsKey = key;
    const ul = $('#agents');
    ul.replaceChildren();
    out.agents.forEach((a, i) => {
      const li = el('li');
      const main = el('div');
      const title = el('div');
      title.append(
        el('b', 'ef-field', `No.${String(i + 1).padStart(2, '0')}`),
        el('strong', '', a.name.toUpperCase()),
        el('span', 'ef-field', a.cn));
      let stateCls = 'is-hidden';
      let stateText = '未检测到';
      if (a.configured) {
        stateCls = '';
        stateText = '已写入配置';
      } else if (a.config_exists) {
        stateCls = 'is-draft';
        stateText = '未接入（配置文件存在）';
      }
      title.append(el('span', `ef-state ${stateCls}`.trim(), stateText));
      main.append(title);
      const meta = el('div', 'meta');
      meta.append(el('span', 'ef-field', a.config_path));
      main.append(meta);
      li.append(main);
      const acts = el('div', 'acts');
      const link = el('button', 'ef-btn small', '接入');
      link.onclick = () => connectAgent(a.agent);
      const del = el('button', 'ef-btn small', '移除');
      del.onclick = () => disconnectAgent(a.agent);
      acts.append(link, del);
      li.append(acts);
      ul.append(li);
    });
  } catch (e) { notice('#agents-notice', e.message); }
}

async function connectAgent(agent) {
  try {
    const out = await api('/api/agents/connect', { agent });
    notice('#agents-notice', `${out.name} 已写入配置 ${out.config_path}（备份 ${out.backup || '新文件'}）。请完全退出并重新打开 ${out.name} 后生效。`);
    logSelfcheck(`[OK] ${out.name} -> ${out.config_path}`);
  } catch (e) { notice('#agents-notice', `${agent} 接入失败：${e.message}`); }
  refreshAgents(); refresh();
}

async function disconnectAgent(agent) {
  try {
    const out = await api('/api/agents/disconnect', { agent });
    notice('#agents-notice', out.note || '已移除。');
  } catch (e) { notice('#agents-notice', `移除失败：${e.message}`); }
  refreshAgents(); refresh();
}

function logSelfcheck(text) {
  const pre = $('#selfcheck-log');
  pre.hidden = false;
  pre.textContent += text + '\n';
  pre.scrollTop = pre.scrollHeight;
}

// ---------------------------------------------------------------- 主动监听
function tsShort(ts) {
  return String(ts || '').replace('T', ' ').slice(5, 16);
}

async function refreshListen() {
  try {
    renderListen(await api('/api/listen'));
    lastListenOkAt = Date.now();
    return true;
  } catch (e) {
    // P3（§4.1）：刷新失败写常驻提醒区，不占用一次性操作反馈节点
    renderListenAttention([{ kind: 'refresh_failed', message: `监听状态刷新失败：${e.message}` }]);
    return false;
  }
}

// 常驻提醒区（§4.1）：仅 /api/listen 渲染周期可写；后端已排序，前端不猜；
// 不被操作动作清空
const ATTENTION_CN = {
  ingest_error: '入库失败', state_write_error: '状态写入异常',
  consumer_stalled: '消费者停滞', memory_not_ready: '记忆系统未启动',
  hook_reinstall: 'Hook 需重装', mcp_reconnect: 'MCP 需重接',
  migration_required: '配置需迁移', config_unsupported: '配置不可用',
  mock_backend: 'Mock 演示', refresh_failed: '刷新失败',
};

function renderListenAttention(items) {
  const ul = $('#listen-attention');
  if (!ul) return;
  if (!items || !items.length) { ul.replaceChildren(); return; }
  ul.replaceChildren(...items.map((it) => {
    const li = el('li', `listen-attention-item ${it.kind === 'mock_backend' ? 'is-config' : ''}`.trim());
    li.append(el('span', 'ef-tag', ATTENTION_CN[it.kind] || it.kind));
    li.append(el('span', 'ef-field', it.message || ''));
    return li;
  }));
}

const PRIVACY_CONFIRM = {
  derived: '记忆库不保存原文。',
  immediate: '抽取成功后立即清除原文。',
  indefinite: '已选择长期保留，抽取成功或失败的原文均不设到期时间。',
};
function storageNotice(st) {
  if (st?.derived_only) return PRIVACY_CONFIRM.derived;
  const minutes = st?.source_retention_minutes;
  if (minutes === 0) return PRIVACY_CONFIRM.immediate;
  if (minutes === null) return PRIVACY_CONFIRM.indefinite;
  return Number.isInteger(minutes) ? `抽取成功后，原文暂存 ${minutes} 分钟。` : '原文按当前空间的设置处理。';
}
function archiveNotice() {
  const indefinite = state?.source_retention_minutes === null;
  const retry = state?.derived_only || indefinite ? '' : '抽取失败时，原文最多暂存 24 小时供重试。';
  const recall = state?.source_recall && state.llm !== 'mock'
    ? '仅在相关事实缺少必要细节时，才会将未过期的相关原文片段发给问答模型。' +
      (indefinite ? '相关历史归档也可能用于问答。' : '') : '';
  return storageNotice(state) + retry + recall;
}

const privacyConfirm = () => [
  '开启后，被允许来源的 Agent 对话原文会暂存到当前空间的本机监听目录；',
  '达到入库条件时，对话内容会发送给当前连接的模型服务用于抽取记忆。',
  archiveNotice(),
  '默认所有来源关闭；关闭总开关立即停止新增原文（已有缓冲保留）。',
  '来源开关只是记录偏好，不是调用方认证。确定开启？',
].join('\n');

// 渠道主状态推导（§5.5 状态映射表）——只表达可证实的事实
function channelStatus(a, cfg) {
  const enabled = !!cfg.sources?.[a.agent];
  const allowed = !!cfg.enabled && enabled;
  const hasEvent = !!a.last_event;
  if (a.needs_reinstall) {
    return { cls: 'is-alert', text: '需要重装 Hook',
             sub: diagText(a, 'hook') || 'hook 路径/结构异常' };
  }
  if (a.mcp_needs_reconnect) {
    return { cls: 'is-alert', text: '需要重新接入 MCP',
             sub: diagText(a, 'mcp') || 'MCP env/root 漂移' };
  }
  if (a.update_available) {
    return { cls: 'is-draft', text: '可更新 Hook', sub: '现有 hook 仍健康，可继续使用' };
  }
  if (!enabled) return { cls: 'is-hidden', text: '未启用', sub: '' };
  if (!cfg.enabled) return { cls: 'is-hidden', text: '已选择', sub: '总开关关闭，不会记录' };
  if (a.supported && !a.present && !hasEvent) {
    return { cls: 'is-alert', text: '待安装 Hook', sub: '安装后完全重启 Agent 生效' };
  }
  if (a.supported && a.installed && !hasEvent) {
    return { cls: 'is-hidden', text: '已配置 / 待验证', sub: '完全重启 Agent 后发起一轮对话' };
  }
  if (!a.supported && !hasEvent) {
    return { cls: 'is-hidden', text: '等待主动上报',
             sub: 'MCP 工具 listen_turn 或 REST /api/listen/turn' };
  }
  return { cls: '', text: '已收到事件', sub: '' };
}

function diagText(a, channel) {
  const d = (a.diagnostics || []).find((x) => x.channel === channel);
  if (!d) return '';
  const kindCN = {
    missing_python: 'python 路径不存在', missing_script: 'hook 脚本不存在',
    root_mismatch: '监听目录不一致', incomplete: '事件不齐全',
    malformed: '配置结构不可解析', agent_mismatch: 'LMEM_AGENT 不一致',
  };
  let t = kindCN[d.kind] || d.kind;
  if (d.kind === 'root_mismatch' && d.actual_root) t += `（旧 ${d.actual_root}）`;
  return t;
}

function renderListen(out) {
  listenData = out;
  const cfg = out.config || {};
  const rt = out.runtime || {};

  // 页头状态
  const sel = Object.entries(cfg.sources || {}).filter(([, v]) => v).map(([k]) => k);
  $('#listen-state').textContent = !cfg.enabled ? '未开启'
    : (sel.length ? `已选 ${sel.length} 个 │ 每 ${cfg.rounds_per_store} 轮入库` : '待选择 Agent');

  // 设置区：开关与轮数输入不被轮询覆盖（输入焦点时不回写）
  const sw = $('#listen-enabled');
  if (document.activeElement !== sw) sw.checked = !!cfg.enabled;
  const offline = $('#listen-while-closed');
  if (!offline.disabled) offline.checked = cfg.require_consumer_alive === false;
  const roundsInput = $('#listen-rounds');
  if (document.activeElement !== roundsInput &&
      String(cfg.rounds_per_store || 5) !== roundsInput.value)
    roundsInput.value = cfg.rounds_per_store || 5;

  const facts = [
    `已选来源 ${sel.length} / 8`,
    `缓冲 ${out.total_buffered ?? 0} 轮`,
    `活动会话 ${(out.sessions || []).length}`,
    rt.consumer_alive ? '消费者 运行中' : '消费者 未运行',
  ];
  if (rt.pending_batches > 1) facts.push(`待回填 ${rt.pending_batches} 批`);
  $('#listen-facts').replaceChildren(...facts.map((t) => el('span', null, t)));
  $('#listen-buffered').textContent = `缓冲 ${out.total_buffered ?? 0} 轮（可入库 ${rt.actionable_buffered ?? 0}）`;

  // 常驻提醒（P3 §4.1）：attention（后端排序）+ 迁移/schema 通知都写
  // #listen-attention；#listen-notice 只留给一次性操作反馈，poll 不写
  renderListenAttention([
    ...(out.attention || []),
    ...(out.migration_notices || []).map((n) =>
      ({ kind: 'migration_required', message: n })),
    rt.schema_status === 'unsupported'
      ? { kind: 'config_unsupported',
          message: '监听配置为未知新版本：捕获保持关闭，请升级 LMem。' } : null,
  ].filter(Boolean));

  // 入库中横幅（心跳新鲜是正常工作状态，不报警）
  const banner = $('#listen-ingest-banner');
  const prog = rt.ingest_in_progress;
  if (prog && prog.batch_id) {
    banner.hidden = false;
    banner.textContent = `正在入库 │ ${prog.batch_id} │ attempt ${String(prog.attempt_id || '').slice(-6)} │ 开始 ${tsShort(new Date((prog.started_at || 0) * 1000).toISOString())}`;
  } else {
    banner.hidden = true;
  }

  // 渠道列表（稳定键）
  const akey = JSON.stringify(out.agents);
  if (akey !== lastListenAgentsKey) {
    lastListenAgentsKey = akey;
    const ul = $('#listen-agents');
    ul.replaceChildren();
    (out.agents || []).forEach((a) => {
      const st = channelStatus(a, cfg);
      const li = el('li');
      const main = el('div');
      const title = el('div');
      title.append(el('strong', '', SOURCE_CN[a.agent] || a.agent));
      title.append(el('span', `ef-state ${st.cls}`.trim(), st.text));
      // 次级状态：入库待重试（可与捕获主状态并列）
      if (a.error_sessions > 0 && cfg.sources?.[a.agent]) {
        title.append(el('span', 'ef-state is-draft', '入库待重试'));
      }
      main.append(title);
      const meta = el('div', 'meta');
      const way = a.supported ? 'hook（UserPromptSubmit + Stop）'
        : a.agent === 'custom' ? 'MCP listen_turn / REST /api/listen/turn'
        : 'MCP listen_turn（主动上报）';
      meta.append(el('span', 'ef-field', way));
      if (a.supported) {
        const ev = a.events || {};
        meta.append(el('span', 'ef-field',
          `hook: ${ev.UserPromptSubmit ? '✓' : '—'} UserPromptSubmit │ ${ev.Stop ? '✓' : '—'} Stop` +
          (a.config_path ? ` │ ${a.config_path}` : '')));
      }
      if (a.hook_installed_at) {
        meta.append(el('span', 'ef-field',
          `hook 安装于 ${tsShort(new Date(a.hook_installed_at * 1000).toISOString())}`));
      }
      if (a.last_event) {
        meta.append(el('span', 'ef-field', `最近事件 ${tsShort(a.last_event)}（${a.last_channel || '—'}）`));
      }
      if (st.sub) meta.append(el('span', 'ef-field', st.sub));
      if (a.error_sessions > 0 && cfg.sources?.[a.agent] && a.last_error) {
        meta.append(el('span', 'ef-field', `入库错误：${a.last_error}`));
      }
      if (a.agent === 'custom') {
        meta.append(el('span', 'ef-field',
          'REST 上报服务端强制归入 custom；未知 MCP 来源同样归入 custom'));
      }
      main.append(meta);
      li.append(main);
      const acts = el('div', 'acts');
      // 来源开关（与 hook 操作相互独立）
      const src = el('button', `ef-btn small${cfg.sources?.[a.agent] ? '' : ' ghost'}`,
                     cfg.sources?.[a.agent] ? '暂停来源' : '允许来源');
      src.dataset.act = 'listen-source';
      src.dataset.agent = a.agent;
      src.dataset.enable = cfg.sources?.[a.agent] ? '' : '1';
      acts.append(src);
      if (a.supported) {
        if (a.needs_reinstall || !a.present) {
          const inst = el('button', 'ef-btn small',
                          a.needs_reinstall ? '重新安装监听 hook' : '安装监听 hook');
          inst.dataset.act = 'listen-install';
          inst.dataset.agent = a.agent;
          acts.append(inst);
        } else if (a.update_available) {
          const upd = el('button', 'ef-btn small', '更新 Hook');
          upd.dataset.act = 'listen-install';
          upd.dataset.agent = a.agent;
          acts.append(upd);
        } else {
          const inst = el('button', 'ef-btn small', '重装 Hook');
          inst.dataset.act = 'listen-install';
          inst.dataset.agent = a.agent;
          acts.append(inst);
        }
        const del = el('button', 'ef-btn small', '移除 Hook');
        del.dataset.act = 'listen-uninstall';
        del.dataset.agent = a.agent;
        acts.append(del);
      }
      if (a.mcp_needs_reconnect) {
        const re = el('button', 'ef-btn small', '重新接入 MCP');
        re.dataset.act = 'mcp-reconnect';
        re.dataset.agent = a.agent;
        acts.append(re);
      }
      li.append(acts);
      ul.append(li);
    });
  }

  // 会话（稳定键 + 保留滚动/焦点）
  const sessions = out.sessions || [];
  const skey = JSON.stringify(sessions);
  if (skey !== lastListenSessionsKey) {
    lastListenSessionsKey = skey;
    const sul = $('#listen-sessions');
    const scroll = sul.scrollTop;
    $('#listen-sessions-empty').hidden = sessions.length > 0;
    $('#listen-sessions-empty').textContent = !(cfg.sources && sel.length)
      ? '尚未选择任何来源：在上方「监听渠道」允许至少一个 Agent。'
      : '已选择来源，但还没有收到会话事件。';
    sul.replaceChildren();
    sessions.forEach((s) => {
      const li = el('li');
      const main = el('div');
      const title = el('div');
      title.append(el('span', 'ef-tag', s.agent),
        el('span', 'ef-field', `会话 ${String(s.session_id).slice(0, 12)}`));
      if (!s.source_enabled) title.append(el('span', 'ef-state is-hidden', '来源已暂停'));
      main.append(title);
      const meta = el('div', 'meta');
      meta.append(el('span', 'ef-field',
        `缓冲 ${s.buffered_rounds}/${cfg.rounds_per_store} │ 已入库 ${s.stored_rounds} 轮`));
      meta.append(el('span', 'ef-field', `最近事件 ${tsShort(s.last_event) || '—'}`));
      main.append(meta);
      if (s.last_error) {
        const err = el('p', 'ef-notice');
        err.dataset.flag = '错误';
        err.textContent = `${s.last_error}（冷却后自动重试）`;
        main.append(err);
      }
      li.append(main);
      sul.append(li);
    });
    sul.scrollTop = scroll;
  }

  // 入库历史（稳定键）
  const hist = out.history || [];
  if (hist.length) noticeIngestBatch(out.latest_batch || hist[0]);
  const hkey = JSON.stringify(hist);
  if (hkey !== lastListenHistoryKey) {
    lastListenHistoryKey = hkey;
    const hul = $('#listen-history');
    const scroll = hul.scrollTop;
    $('#listen-history-empty').hidden = hist.length > 0;
    hul.replaceChildren();
    hist.forEach((h) => {
      const li = el('li');
      const main = el('div');
      const title = el('div');
      title.append(el('span', 'ef-tag', h.agent || '—'),
        el('span', 'ef-field', `${tsShort(h.ts)}`),
        el('span', 'ef-field', `${h.rounds} 轮${h.final ? '（收尾）' : ''}`));
      if (h.notice_level === 'warning') title.append(el('span', 'ef-state is-draft', '有提醒'));
      else if (h.notice_level === 'info') title.append(el('span', 'ef-state is-hidden', '提示'));
      main.append(title);
      const meta = el('div', 'meta');
      // P2：主展示落库口径 atoms_added（atoms 是抽取数）；附规则卡/笔记/原因
      const atomsAdded = Number.isFinite(+h.atoms_added) ? +h.atoms_added : h.atoms;
      meta.append(el('span', 'ef-field',
        `落库 atoms +${atomsAdded}（抽取 ${h.atoms_extracted ?? h.atoms ?? 0}）` +
        ` │ 规则卡 +${h.rule_cards_added ?? 0} │ 笔记 +${h.note_cards_added ?? 0}` +
        ` │ 库存 ${h.cards_after} 卡`));
      const tags = [];
      if (h.llm) tags.push(`llm=${h.llm}`);
      if (h.degraded_to) tags.push(`降级→${h.degraded_to}`);
      if (h.extract_status) tags.push(`extract=${h.extract_status}`);
      if (h.missing_assistant_rounds) tags.push(`assistant 空 ${h.missing_assistant_rounds} 轮`);
      if (tags.length) meta.append(el('span', 'ef-field', tags.join(' │ ')));
      if (h.info) meta.append(el('span', 'ef-field', h.info));
      main.append(meta);
      const warn = warnText(h.warning);
      if (warn) {
        const w = el('div', 'ef-field history-warning');
        w.textContent = warn;
        main.append(w);
      }
      li.append(main);
      hul.append(li);
    });
    hul.scrollTop = scroll;
  }
}

async function saveListenSettings() {
  const btn = $('#btn-listen-save');
  btn.setAttribute('aria-busy', 'true');
  try {
    const rounds = parseInt($('#listen-rounds').value, 10);
    if (!Number.isFinite(rounds) || rounds < 1 || rounds > 50) {
      notice('#listen-notice', '轮数需在 1–50 之间（未保存）。');
      return;
    }
    await api('/api/listen/config', { rounds });
    flashDone(btn, '已保存');
    notice('#listen-notice', `已设为每 ${rounds} 轮自动入库。`);
    await refreshListen();
  } catch (e) {
    notice('#listen-notice', `保存失败：${e.message}`);
    await refreshListen();   // 回滚到服务端快照
  } finally {
    btn.removeAttribute('aria-busy');
  }
}

async function toggleListenEnabled(next) {
  if (next) {
    const okBtn = $('#listen-enabled');
    okBtn.setAttribute('aria-busy', 'true');
    const ok = await uiConfirm(privacyConfirm(), { title: '开启主动监听' });
    if (!ok) {
      okBtn.checked = false;           // 取消：不改后端，视觉回滚
      okBtn.removeAttribute('aria-busy');
      return;
    }
    try {
      await api('/api/listen/config', { enabled: true });
      notice('#listen-notice', '主动监听已开启：与被允许 Agent 的对话将自动记录，攒够轮数即入库。');
    } catch (e) {
      okBtn.checked = false;
      notice('#listen-notice', `开启失败：${e.message}`);
    } finally {
      okBtn.removeAttribute('aria-busy');
    }
  } else {
    try {
      await api('/api/listen/config', { enabled: false });
      notice('#listen-notice', '主动监听已关闭：不再新增原文，已有缓冲保留，可随时再开。');
    } catch (e) {
      notice('#listen-notice', `关闭失败：${e.message}`);
    }
  }
  await refreshListen();
  refresh();
}

async function toggleListenSource(agent, enable) {
  try {
    await api('/api/listen/source', { agent, enabled: !!enable });
    notice('#listen-notice',
      `${SOURCE_CN[agent] || agent} 来源已${enable ? '允许' : '暂停'}${enable ? '' : '（已有缓冲保留）'}。`);
    await refreshListen();
  } catch (e) { notice('#listen-notice', e.message); }
}

async function installListen(agent) {
  try {
    const out = await api('/api/listen/install', { agent });
    if (out.installed) {
      notice('#listen-notice', `${out.cn || agent} hook 已写入（${out.config_path}，备份 ${out.backup || '新文件'}）。` +
        '安装不改变开关；完全退出并重新打开该 Agent 后生效。');
    } else {
      notice('#listen-notice', out.note || '该 Agent 暂不支持被动监听。');
    }
  } catch (e) { notice('#listen-notice', `安装失败：${e.message}`); }
  refreshListen();
}

async function uninstallListen(agent) {
  if (!(await uiConfirm(`移除 ${SOURCE_CN[agent] || agent} 的监听 hook？其他配置不动，可随时重装。`)))
    return;
  try {
    const out = await api('/api/listen/uninstall', { agent });
    notice('#listen-notice', out.note || '已移除。');
  } catch (e) { notice('#listen-notice', `移除失败：${e.message}`); }
  refreshListen();
}

async function reconnectMcp(agent) {
  try {
    const out = await api('/api/agents/connect', { agent });
    notice('#listen-notice', `${out.name} MCP 已按当前监听目录重新接入（备份 ${out.backup || '新文件'}）。请完全重启该 Agent。`);
  } catch (e) { notice('#listen-notice', `重新接入失败：${e.message}`); }
  refreshListen(); refresh();
}

// ---------------------------------------------------------------- 绑定
function bind() {
  $('#panel-overview').ontoggle = (event) => {
    if (event.target.open) loadFactGroups();
    else clearFactGroups();
  };
  $('#fact-views').onclick = (event) => {
    const selected = event.target.closest('button');
    if (!selected) return;
    for (const button of $('#fact-views').children) button.setAttribute('aria-pressed', String(button === selected));
    renderFactGroups();
  };
  bindConfig();
  bindAssistant();

  // D8 根治：document 级事件委托——所有交互经单一 listener 按 data-act 分发。
  const ACTIONS = {
    start: startSystem,
    'add-record': openRecordForm,
    async 'try-offline'(button) {
      button.disabled = true;
      button.setAttribute('aria-busy', 'true');
      notice('#offline-trial-result', '正在试用离线检索…');
      try {
        const out = await api('/api/try-offline', {});
        notice('#offline-trial-result', `离线试用完成。在临时空间搜索「${out.query}」，找回「${out.result}」`);
      } catch (error) {
        notice('#offline-trial-result', `试用失败：${error.message}`);
      } finally {
        button.disabled = false;
        button.removeAttribute('aria-busy');
      }
    },
    async demo(btn) {
      btn.setAttribute('aria-busy', 'true');
      try {
        if (!state?.running) await startSystem();
        if (!state?.running) return;
        const out = await api('/api/demo', {});
        notice('#records-notice', `示例记忆已载入（共 ${out.cards} 张卡）。可搜索查看，或通过「接入」页的 Agent 直接提问。`);
        loadRecords(); refresh();
      } catch (e) { notice('#records-notice', `载入失败：${e.message}`); }
      finally { btn.removeAttribute('aria-busy'); }
    },
    async reset() {
      const view = state?.memory_revision;
      if (!(await uiConfirm(`将删除空间 ${currentSpace()} 的全部记忆卡与会话，无法恢复。确定清空？`,
                            { danger: true, title: '清空记忆库' }))) return;
      try {
        await api('/api/reset', {}, undefined, view);
        clearNoteNotice();
        notice('#records-notice', '记忆库已清空。');
        loadRecords(); refresh();
      } catch (e) { notice('#records-notice', e.message); }
    },
    async test(btn) {
      btn.setAttribute('aria-busy', 'true');
      setStatus('测试连接', true);
      try {
        const out = await api('/api/test', {});
        notice('#link-notice', out.ok ? out.message : `失败：${out.message}`);
      } catch (e) { notice('#link-notice', e.message); }
      finally { btn.removeAttribute('aria-busy'); setStatus('连接测试完成'); }
    },
    'refresh-agents': refreshAgents,
    'listen-refresh': refreshListen,
    'listen-save': () => saveListenSettings(),
    'listen-source': (btn) => toggleListenSource(btn.dataset.agent, btn.dataset.enable === '1'),
    'listen-install': (btn) => installListen(btn.dataset.agent),
    'listen-uninstall': (btn) => uninstallListen(btn.dataset.agent),
    'mcp-reconnect': (btn) => reconnectMcp(btn.dataset.agent),
    'record-open': (btn) => {
      const rows = (lastRecordsCache.rows || []);
      const r = rows.find((x) => x.id === btn.dataset.id);
      if (r) showRecordDetail(r);
    },
    async selfcheck(btn) {
      btn.setAttribute('aria-busy', 'true');
      setStatus('自检运行中（约十几秒）', true);
      try {
        const out = await api('/api/selfcheck', {});
        logSelfcheck(out.text);
        setStatus('自检完成');
      } catch (e) { logSelfcheck(`[FAIL] ${e.message}`); setStatus('自检失败'); }
      finally { btn.removeAttribute('aria-busy'); }
    },
    'new-profile': () => openEditor(null),
    'cancel-edit': closeEditor,
    'list-models': () => queryModels('pf'),
    'list-embed-models': () => queryModels('em'),
    'profile-use': (btn) => activateProfile(btn.dataset.name),
    'profile-edit': (btn) => {
      const p = (state?.profiles || []).find(x => x.name === btn.dataset.name);
      if (p) openEditor(p);
    },
    'profile-del': (btn) => {
      const p = (state?.profiles || []).find(x => x.name === btn.dataset.name);
      if (p) deleteProfile(p);
    },
    async 'check-draft'() {
      const cm = $('#pf-check-msg');
      cm.hidden = false; cm.textContent = '测试中…'; cm.dataset.flag = '结果';
      try {
        const out = await api('/api/profiles/check', { draft: {
          ...modelDraft('pf'),
          protocol: $('#pf-protocol').value,
          base_url: $('#pf-url').value.trim(),
          api_key: $('#pf-key').value.trim(),
          model: $('#pf-model').value.trim(),
        } });
        cm.dataset.flag = out.status === 'ok' ? '成功' : '失败';
        cm.textContent = out.summary + (out.status === 'ok' ? '' :
          `（HTTP ${out.http_code ?? '—'}${out.detail ? ' · ' + out.detail.slice(0, 80) : ''}）`);
      } catch (e) {
        cm.dataset.flag = '失败';
        cm.textContent = `测试失败：${e.message || e}`;
      }
    },
    async 'api-status'() {
      const log = $('#apistatus-log');
      log.hidden = false; log.textContent = '探测中…';
      setStatus('探测 API 状态…', true);
      try {
        const r = await api('/api/status', {});
        renderApiReport(r);
        setStatus(r.llm?.status === 'ok' ? 'API：主连接可用' : 'API：请检查主连接');
      } catch (e) {
        log.textContent = `探测失败：${e.message || e}`;
        setStatus('API 状态探测失败');
      }
    },
    async 'record-validity'(btn) {
      const id = btn.dataset.id;
      const active = btn.dataset.active === '1';
      try {
        const out = await api('/api/records/validity', { id, active });
        if (out.ok) {
          notice('#records-notice', active ? `已恢复 ${id}` : `已失效 ${id}（历史保留，as-of 仍可查）`);
          loadRecords($('#search-q').value.trim(), true); refresh();
          $('#record-detail').hidden = true;
        } else notice('#records-notice', '操作失败：未找到该卡');
      } catch (e) { notice('#records-notice', e.message); }
    },
    async 'session-purge'(btn) {
      const session_id = btn.dataset.sessionId;
      const view = btn.dataset.view || state?.memory_revision;
      const note = !!btn.closest('#note-notice');
      const current = () => btn.isConnected && view === state?.memory_revision;
      if (!current() || btn.hasAttribute('aria-busy')) return;
      btn.setAttribute('aria-busy', 'true');
      try {
        const preview = await api('/api/session/purge', { session_id }, undefined, view);
        if (!current()) return;
        const counts = preview.counts || {};
        const target = note ? '本次笔记的归档原文' : `会话 ${session_id}`;
        const confirmed = await uiConfirm(
          `在空间 ${currentSpace()} 清除${target}？将移除 ${counts.source_messages || 0} 条原始消息、` +
          `${counts.source_spans || 0} 个来源片段、${counts.cards || 0} 张依赖记忆卡` +
          `（包含引用该来源的跨会话卡）。此操作不可恢复；现有备份不会同步删除。`,
          { danger: true });
        if (!confirmed || !current()) return;
        const result = await api('/api/session/purge', { session_id, execute: true }, undefined, view);
        if (note && current()) notice('#note-notice', '已清除本次笔记的归档原文。');
        if (!note) notice('#records-notice', `已清除来源会话 ${session_id}，移除 ${result.count || 0} 张依赖卡。`);
        loadRecords($('#search-q').value.trim(), true); refresh();
        $('#record-detail').hidden = true;
      } catch (e) { notice('#records-notice', e.message); }
      finally { btn.removeAttribute('aria-busy'); }
    },
    async 'record-delete'(btn) {
      const id = btn.dataset.id;
      const view = state?.memory_revision;
      const retained = state?.derived_only ? '' : '此操作不会清除仍在保留期内的原文。';
      if (!(await uiConfirm(`删除空间 ${currentSpace()} 的记忆卡 ${id} 及其证据链接？${retained}`, { danger: true }))) return;
      try {
        const out = await api('/api/records/delete', { id }, undefined, view);
        if (out.ok) {
          notice('#records-notice', `已删除 ${id}。`);
          loadRecords($('#search-q').value.trim(), true); refresh();
          $('#record-detail').hidden = true;
        } else notice('#records-notice', '删除失败：未找到该卡');
      } catch (e) { notice('#records-notice', e.message); }
    },
    async 'record-restore'(btn) {
      const id = btn.dataset.id;
      try {
        const out = await api('/api/forget/restore', { card_id: id });
        if (out.status === 'restored') {
          notice('#records-notice', `已恢复 ${out.restored.length} 张遗忘卡（request ${out.request_id}）`);
          loadRecords($('#search-q').value.trim(), true); refresh(); loadForgetAudit();
          $('#record-detail').hidden = true;
        } else notice('#records-notice', `恢复未执行：${out.status}（${out.reason_code || ''}）`);
      } catch (e) { notice('#records-notice', e.message); }
    },
    async 'forget-confirm'() {
      await confirmForget();
    },
    preset(chip) {
      const preset = (state?.presets || []).find((p) => p.name === chip.textContent);
      if (!preset) return;
      openEditor({ name: preset.name, protocol: preset.protocol,
                   base_url: preset.base_url, model: preset.model }, null);
    },
    'embed-preset'(chip) {
      const preset = (state?.embed_presets || []).find(p => p.name === chip.textContent);
      if (!preset) return;
      embedDirty = true;
      resetModelQuery('em');
      $('#embed-tier').value = preset.tier;
      $('#em-url').placeholder = endpointHint(preset.tier);
      $('#em-url').value = preset.base_url;
      $('#em-model').value = preset.model;
      $('#em-key').value = '';
      $('#em-clear-key').checked = false;
      $('#embed-api-fields').hidden = false;
      notice('#embed-legacy-notice', '');
    },
  };

  document.addEventListener('click', (e) => {
    const t = e.target.closest('[data-act], .ef-chip');
    if (!t) return;
    const act = t.dataset.act || (t.classList.contains('ef-chip') ? 'preset' : '');
    const fn = ACTIONS[act];
    if (fn) { e.preventDefault(); fn(t); }
  });

  $('#form-search').onsubmit = (e) => {
    e.preventDefault();
    loadRecords($('#search-q').value.trim());
  };
  $('#form-note').onsubmit = saveNote;
  $('#note-text').addEventListener('input', clearNoteNotice);
  $('#sel-kind').addEventListener('change', () =>
    loadRecords($('#search-q').value.trim(), true));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && e.target && e.target.id === 'search-q') {
      e.preventDefault();
      loadRecords($('#search-q').value.trim());
    }
  });


  $('#form-ingest').onsubmit = async (e) => {
    e.preventDefault();
    const text = $('#ingest-text').value.trim();
    if (!text) { notice('#records-notice', '导入内容为空：请粘贴会话文本后再点导入。'); return; }
    const btn = $('#btn-ingest');
    btn.setAttribute('aria-busy', 'true');
    try {
      const out = await api('/api/ingest', { text });
      if (!out.requires_resubmission && $('#ingest-text').value.trim() === text) {
        $('#ingest-text').value = '';
      }
      // P2-9：导入结果同时展示 info/warning（不再只显示会话数）
      let msg = `已导入 ${out.sessions} 个会话，新增 ${out.cards_added ?? 0} 张记忆卡，现有 ${out.cards} 张`;
      if (out.info) msg += `；${out.info}`;
      notice('#records-notice', msg);
      if (out.warning) notice('#records-notice', `${msg}\n${warnText(out.warning)}`);
      loadRecords($('#search-q').value.trim());
      refresh();
    } catch (err) { notice('#records-notice', `导入失败：${err.message}`); }
    finally { btn.removeAttribute('aria-busy'); }
  };

  // —— 自然语言遗忘：预览优先（design §8.1 桌面永远先预览再确认）——
  const formForget = $('#form-forget');
  if (formForget) {
    formForget.onsubmit = submitForgetPreview;
    loadForgetAudit();
  }


  // Explicit queries allow credentials to be entered before sending a request.
  for (const kind of ['pf', 'em']) {
    for (const suffix of ['url', 'key', 'clear-key']) {
      $(`#${kind}-${suffix}`).addEventListener('input', () => {
        resetModelQuery(kind);
        if (kind === 'em') embedDirty = true;
      });
    }
    const model = $(`#${kind}-model`);
    for (const suffix of ['url', 'key']) {
      $(`#${kind}-${suffix}`).addEventListener('keydown', event => {
        if (event.key !== 'Enter' || event.isComposing) return;
        if (suffix === 'key' && model.value.trim()) return;
        event.preventDefault();
        queryModels(kind);
      });
    }
    model.addEventListener('input', () => {
      syncModelChoice(kind);
      if (kind === 'em') embedDirty = true;
    });
    $(`#${kind}-model-choice`).addEventListener('change', event => {
      if (event.target.value) model.value = event.target.value;
      if (kind === 'em') embedDirty = true;
    });
  }
  $('#pf-protocol').addEventListener('change', () => {
    resetModelQuery('pf'); updateProfileProtocol();
  });


  $('#form-profile').onsubmit = async (e) => {
    e.preventDefault();
    try {
      await api('/api/profiles', {
        original: editingProfile,
        profile: {
          name: $('#pf-name').value.trim(),
          protocol: $('#pf-protocol').value,
          base_url: $('#pf-url').value.trim(),
          model: $('#pf-model').value.trim(),
          api_key: $('#pf-key').value.trim(),
          clear_api_key: $('#pf-clear-key').checked,
        },
      });
      closeEditor();
      notice('#link-notice', '连接已保存。「启动系统」后生效。');
      refresh();
    } catch (err) { notice('#pf-check-msg', err.message); }
  };

  $('#embed-tier').onchange = () => {
    embedDirty = true;
    resetModelQuery('em');
    $('#embed-api-fields').hidden = !apiEmbeddingProtocols.includes($('#embed-tier').value);
    $('#em-url').placeholder = endpointHint($('#embed-tier').value);
    notice('#embed-legacy-notice', '');
  };
  $('#form-embed').onsubmit = async (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    resetModelQuery('em');
    const controls = [...form.querySelectorAll('input, select, button'),
      ...$('#embed-presets').querySelectorAll('button')];
    const previouslyDisabled = controls.map(control => control.disabled);
    const payload = {
      tier: $('#embed-tier').value,
      config: {
        base_url: $('#em-url').value.trim(), model: $('#em-model').value.trim(),
        api_key: $('#em-key').value.trim(), clear_api_key: $('#em-clear-key').checked,
      },
    };
    controls.forEach(control => { control.disabled = true; });
    form.setAttribute('aria-busy', 'true');
    try {
      await api('/api/embed', payload);
      embedDirty = false;
      $('#em-key').value = '';
      $('#em-clear-key').checked = false;
      notice('#link-notice', '检索配置已保存。「启动系统」后生效。');
      refresh();
    } catch (err) { notice('#link-notice', err.message); }
    finally {
      controls.forEach((control, i) => { control.disabled = previouslyDisabled[i]; });
      form.removeAttribute('aria-busy');
    }
  };

  $('#form-listen').onsubmit = (e) => e.preventDefault();
  $('#listen-enabled').addEventListener('change', (e) => {
    toggleListenEnabled(e.target.checked);
  });
  $('#listen-while-closed').addEventListener('change', async (e) => {
    const input = e.target;
    const checked = input.checked;
    input.disabled = true;
    try {
      await api('/api/listen/config', { require_consumer_alive: !checked });
    } catch (err) {
      input.checked = !checked;
      notice('#listen-notice', `保存失败：${err.message}`);
    } finally {
      input.disabled = false;
    }
  });

  $('#form-custom').onsubmit = async (e) => {
    e.preventDefault();
    const path = $('#custom-path').value.trim();
    if (!path) return;
    try {
      const out = await api('/api/agents/custom', { path });
      notice('#agents-notice', `已写入 ${out.config_path}。`);
      logSelfcheck(`[OK] custom -> ${out.config_path}`);
    } catch (err) { notice('#agents-notice', `接入失败：${err.message}`); }
  };

}

// ---------------------------------------------------------------- 启动
let pollInFlight = false;
let lastRecordsCache = { rows: [] };

async function boot() {
  wireTheme();
  wireDialogs();
  const toastClose = $('#ingest-toast-close');
  if (toastClose) toastClose.addEventListener('click', hideIngestToast);
  bind();
  $('#status-date').textContent = todayField();
  route();
  await refresh();
  setInterval(async () => {
    if (pollInFlight || document.hidden) return;  // 未返回不叠加；后台页暂停轮询
    pollInFlight = true;
    try {
      await refresh();
      if (location.hash === '#/agents' && !assistantBusy) await refreshAssistant();
      if (location.hash === '#/listen') {
        const okFlag = await refreshListen();
        // 状态行：显示最近成功刷新时间；失败时明示"可能不是最新"
        if (okFlag) {
          const t = new Date(lastListenOkAt);
          const p = (x) => String(x).padStart(2, '0');
          $('#status-text').textContent =
            `监听状态 ${p(t.getHours())}:${p(t.getMinutes())}:${p(t.getSeconds())} 刷新`;
        } else {
          $('#status-text').textContent = '状态可能不是最新（刷新失败）';
        }
      }
    } finally { pollInFlight = false; }
  }, 6000);
}

boot();
