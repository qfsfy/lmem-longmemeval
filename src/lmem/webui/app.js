// LMem 桌面版前端逻辑：与本地 desktop.py JSON API 对接。
// 视觉规则（颜色/切角/字距/动效）全部由 endfield.css 承担，这里只做数据与交互。
//
// 监听页 v2：总开关/来源开关/每 N 轮来自 /api/listen；渠道行只表达可证实的
// 事实（§5.5 状态映射）；agents/sessions/history 均有稳定数据键，未变化不重建。

import { wireReadouts, wireTheme, wireDialogs, closeDialog, flashDone, scramble } from './fx.js';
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
const SOURCE_CN = {
  'zcode': 'ZCode（智谱）', 'claude-code': 'Claude Code',
  'claude-desktop': 'Claude 桌面版', 'cursor': 'Cursor', 'codex': 'Codex CLI',
  'opencode': 'OpenCode', 'trae': 'Trae', 'custom': '自定义 MCP / REST',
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
let configBusy = false;

// ---------------------------------------------------------------- 请求
async function api(path, body, signal) {
  const opt = body === undefined
    ? {}
    : { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body) };
  const r = await fetch(path, { ...opt, signal });
  const data = await r.json().catch(() => ({}));
  if (!r.ok || data.error) {
    throw new Error(data.error || `${r.status} ${r.statusText}`);
  }
  return data;
}

function setStatus(text, busy = false) {
  $('#status-text').textContent = text + (busy ? ' …' : '');
  $('#cmdbar-status').textContent = busy ? '忙碌' : (state?.running ? '运行中' : '未启动');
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
    okBtn.focus();
  });
}

// ---------------------------------------------------------------- 路由
function route() {
  const key = (location.hash || '#/overview').replace('#/', '');
  const page = PAGE_KEYS.includes(key) ? key : 'overview';
  for (const k of PAGE_KEYS) $(`#page-${k}`).hidden = k !== page;
  document.querySelectorAll('.ef-cmdbar nav a').forEach((a) => {
    a.toggleAttribute('aria-current', a.getAttribute('href') === `#/${page}`);
  });
  if (page === 'agents') refreshAgents();
  if (page === 'records') loadRecords();
  if (page === 'listen') refreshListen();
  if (page === 'config' && !configView && !configBusy) readConfig();
}
window.addEventListener('hashchange', route);

function showConfig(out) {
  configView = out;
  configDirty = false;
  $('#config-document').value = JSON.stringify(out.document, null, 2);
  $('#config-path').textContent = out.path;
  $('#config-meta').textContent = `来源 ${out.source} · ${out.valid ? '配置有效' : '配置无效，已离线降级'}${out.restart_required ? ' · 重新启动系统后应用新配置' : ''}`;
  $('#config-repair-field').hidden = out.valid;
  $('#config-repair').checked = false;
  notice('#config-notice', (out.diagnostics || []).join('\n'));
}

async function configAction(action) {
  if (configBusy) return;
  configBusy = true;
  const controls = [...$('#page-config').querySelectorAll('button, input, textarea')];
  controls.forEach(control => { control.disabled = true; });
  try { await action(); }
  catch (err) { notice('#config-notice', err.message); }
  finally {
    controls.forEach(control => { control.disabled = false; });
    configBusy = false;
  }
}

async function readConfig() {
  if (configDirty && !(await uiConfirm('重新读取会放弃编辑器中尚未保存的修改，继续？'))) return;
  await configAction(async () => showConfig(await api('/api/config')));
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
  $('#config-document').addEventListener('input', () => { configDirty = true; });
  $('#btn-config-reload').onclick = readConfig;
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

function renderState(st) {
  state = st;
  fig('#fig-cards', st.cards);
  fig('#fig-active', st.active);
  fig('#fig-sessions', st.sessions);
  fig('#fig-qa', st.qa);
  fig('#fig-ingest', st.ingest);
  $('#fig-llm').textContent = st.running ? st.llm : '未启动';
  $('#fig-embed').textContent = st.running ? st.embed : '未启动';
  $('#fig-profile').textContent = st.active_profile;
  const srv = document.getElementById('li-embedsrv');
  if (st.embed_server === null || st.embed_server === undefined) {
    srv.hidden = true;
  } else {
    srv.hidden = false;
    $('#fig-embedsrv').textContent = st.embed_server
      ? '在线' : '离线（启动时自动拉起）';
  }
  $('#fig-start-hint').textContent = `连接 ${st.active_profile} │ 档位 ${st.embed_tier}`;
  $('#active-profile').textContent = `当前连接 │ ${st.active_profile}`;
  renderConnectionOptions(st);
  $('#btn-start').textContent = st.running ? '重启系统' : '启动系统';
  $('#btn-start-link').textContent = st.running ? '重启系统' : '启动系统';
  const dataKey = JSON.stringify([st.running, st.cards, st.active, st.sessions]);
  if (dataKey !== lastRecordsKey) {
    lastRecordsKey = dataKey;
    if (location.hash === '#/records') loadRecords($('#search-q').value.trim());
  }
  $('#cmdbar-status').textContent = st.running ? '运行中' : '未启动';
  if (st.running && document.body.dataset.busy !== '1')
    $('#status-text').textContent = `记忆卡 ${st.cards} 张 · ${st.active} 活跃 · 就绪`;
  notice('#overview-notice', st.notice_overview || '');
  renderListenBrief(st.listen);
  if (st.listen && st.listen.latest_batch) noticeIngestBatch(st.listen.latest_batch);
  drawDialIfNeeded(st);
  renderProfiles(st);
}

function drawDialIfNeeded(st) {
  const byKind = st.by_kind || {};
  const entries = Object.entries(byKind).filter(([, v]) => v > 0);
  const total = entries.reduce((s, [, v]) => s + v, 0);
  const key = JSON.stringify([st.running, total, st.active, entries]);
  if (key === lastDialKey) return;
  lastDialKey = key;
  const sections = entries.map(([k, v]) => ({
    zh: KIND_CN[k] || k, en: k === 'profile' ? 'Profile' : k === 'atom' ? 'Atoms'
      : k === 'fact' ? 'Facts' : 'Notes',
    href: '#/records', big: v, unit: '张',
    sub: total && v / total > 0.85 ? '占比过高' : '',
    alert: !!(total && v / total > 0.85),
  }));
  drawDial($('#dial'), {
    idle: {
      label: st.running ? (total ? '记忆构成' : '暂无记忆') : '记忆构成',
      big: st.running ? total : '—',
      unit: st.running && total ? '张' : '',
      sub: st.running ? `活跃 ${st.active}` : '启动系统后这里显示构成',
    },
    gauges: st.running && total
      ? [{ label: '活跃', share: Math.min(1, st.active / total) }] : [],
    sections: sections.length ? sections : [{
      zh: '总览', en: 'Overview', href: '#/overview',
      big: st.running ? total : '—', unit: '张', here: true,
    }],
  });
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
  $('#panel-editor').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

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
    const legacy = !['none', 'openai'].includes(st.embed_tier);
    if (legacy) {
      const option = el('option', '', `已保存的旧配置：${st.embed_tier}`);
      option.value = st.embed_tier; option.dataset.legacy = 'true';
      tier.append(option);
    }
    tier.value = st.embed_tier;
    $('#em-url').value = st.embedding?.base_url || '';
    $('#em-model').value = st.embedding?.model || '';
    $('#embed-api-fields').hidden = tier.value !== 'openai';
    notice('#embed-legacy-notice', legacy
      ? '当前保留旧版配置。可选择通用嵌入 API 填写自己的服务，或切换 BM25；保存后再启动生效。' : '');
  }
}

function modelDraft(kind) {
  return {
    protocol: kind === 'pf' ? $('#pf-protocol').value : 'openai',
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

function updateProfileProtocol() {
  const offline = $('#pf-protocol').value === 'mock';
  for (const id of ['pf-url', 'pf-key', 'pf-model', 'pf-clear-key', 'btn-list-models'])
    $(`#${id}`).disabled = offline;
  if (offline) $('#pf-models-msg').textContent = '离线规则无需模型名、服务地址或密钥。';
}

async function queryModels(kind) {
  resetModelQuery(kind);
  const draft = modelDraft(kind);
  if (draft.protocol === 'mock') { updateProfileProtocol(); return; }
  const controller = new AbortController();
  modelRequests[kind] = controller;
  const button = $(kind === 'pf' ? '#btn-list-models' : '#btn-list-embed-models');
  const msg = $(`#${kind}-models-msg`);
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
      const prompt = el('option', '', '请选择一个模型'); prompt.value = '';
      select.append(prompt);
      for (const name of out.models) {
        const option = el('option', '', name); option.value = name;
        select.append(option);
        list.append(option.cloneNode(true));
      }
      select.value = out.models.includes($(`#${kind}-model`).value) ? $(`#${kind}-model`).value : '';
      $(`#${kind}-model-choice-field`).hidden = false;
      if (kind === 'em') msg.textContent += ' 请确认所选模型支持嵌入；列表也可能包含聊天模型。';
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
  try {
    renderState(await api('/api/state'));
    lastListenOkAt = Date.now();
  } catch (e) { /* 轮询失败静默，下一轮重试 */ }
}

async function startSystem() {
  if (startingInFlight) return;
  if (state?.running &&
      !(await uiConfirm('系统已在运行，重启以应用新配置？'))) return;
  startingInFlight = true;
  const buttons = [$('#btn-start'), $('#btn-start-link')];
  buttons.forEach(button => { button.disabled = true; button.setAttribute('aria-busy', 'true'); });
  setStatus('启动中', true);
  try {
    const out = await api('/api/start', {});
    notice('#overview-notice',
      `系统就绪（${out.llm} / ${out.embed}，记忆卡 ${out.cards} 张）。` +
      '到「记忆库」页导入记忆；对话请通过接入的 Agent 进行（「接入」页）。');
    setStatus(`记忆卡 ${out.cards} 张 · 就绪`);
    notice('#link-notice', `系统已启动：${out.llm} / ${out.embed}。`);
  } catch (e) {
    notice('#overview-notice', `启动失败：${e.message}`);
    notice('#link-notice', `启动失败：${e.message}`);
    setStatus('启动失败');
  } finally {
    startingInFlight = false;
    buttons.forEach(button => { button.disabled = false; button.removeAttribute('aria-busy'); });
    refresh();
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
    const rk = JSON.stringify([query, out.total, out.rows.length,
      out.rows[0] && out.rows[0].id,
      out.rows[out.rows.length - 1] && out.rows[out.rows.length - 1].id]);
    if (!force && rk === lastRecordsRender) return;
    lastRecordsRender = rk;
    lastRecordsCache.rows = out.rows;
    $('#records-count').textContent = `显示 ${out.rows.length} │ 共 ${out.total} 张`;
    $('#records-empty').hidden = out.rows.length > 0;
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
      meta.append(el('span', 'ef-field', (r.date || '无日期').replaceAll('-', '.')));
      btn.append(meta);
      btn.append(el('div', '', String(r.content).slice(0, 120)));
      btn.dataset.act = 'record-open';
      btn.dataset.id = r.id;
      li.append(btn);
      ul.append(li);
    });
  } catch (e) { notice('#records-notice', `读取失败：${e.message}`); }
}

const STATUS_CN = { active: '有效', superseded: '已超替', manual_invalid: '手动失效', forgotten: '已遗忘' };

function showRecordDetail(r) {
  const d = $('#record-detail');
  d.hidden = false;
  const status = r.status || (r.expired ? 'superseded' : 'active');
  const f = el('span', 'ef-field',
    `编号 ${r.id} │ 类型 ${KIND_CN[r.kind] || r.kind} │ 日期 ${(r.date || '').replaceAll('-', '.') || '—'} │ 状态 ${STATUS_CN[status] || status}` +
    (typeof r.access_count === 'number' ? ` │ 引用 ${r.access_count} 次` : ''));
  const body = el('div', '', r.content);
  const acts = el('p', 'ef-actions');
  if (status === 'forgotten') {
    const btnR = el('button', 'ef-btn small', '恢复（清除遗忘标记）');
    btnR.dataset.act = 'record-restore';
    btnR.dataset.id = r.id;
    acts.append(btnR);
  } else {
    const btnV = el('button', 'ef-btn small',
                    (status !== 'active') ? '恢复生效' : '标记失效（保留历史）');
    btnV.dataset.act = 'record-validity';
    btnV.dataset.id = r.id;
    btnV.dataset.active = (status !== 'active') ? '1' : '';
    if (status === 'superseded') {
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
      `匹配 ${out.selected.length} 张卡（候选 ${out.n_candidates || '—'}，置信度 ${out.confidence ?? '—'}）。确认后软失效，可随时恢复：`);
    const list = el('div');
    (out.selected || []).forEach(s => {
      const row = el('div');
      const cb = el('input');
      cb.type = 'checkbox'; cb.checked = true; cb.dataset.fid = s.id;
      row.append(cb, el('span', 'ef-tag', s.id),
        el('span', 'ef-state', STATUS_CN[s.status] || s.status),
        el('span', '', ` 证据「${(s.evidence_span || '').slice(0, 40)}」`));
      list.append(row);
    });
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

async function confirmForget() {
  if (!forgetPlan) return;
  const ids = [...document.querySelectorAll('#forget-preview input[data-fid]')]
    .filter(cb => cb.checked).map(cb => cb.dataset.fid);
  if (!ids.length) { notice('#records-notice', '请至少勾选一张卡。'); return; }
  if (!(await uiConfirm(`软失效 ${ids.length} 张记忆卡？（可从记忆库列表恢复）`, { danger: true }))) return;
  try {
    const out = await api('/api/forget/confirm',
      { token: forgetPlan.token, approved_ids: ids, approval_hash: forgetPlan.approval_hash });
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
    const out = await api('/api/forget/audit');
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
    if (editingProfile === p.name) {
      editingProfile = null;
      $('#panel-editor').hidden = true;
    }
    notice('#link-notice', `已删除「${p.name}」。`);
    refresh();
  } catch (e) { notice('#link-notice', e.message); }
}

async function refreshAgents() {
  try {
    const out = await api('/api/agents');
    $('#agents-count').textContent = `已接入 ${out.configured} / ${out.agents.length}`;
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
        stateText = '已接入';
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
    notice('#agents-notice', `${out.name} 接入成功：${out.config_path}（备份 ${out.backup || '新文件'}）。请完全退出并重新打开 ${out.name} 后生效。`);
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

const PRIVACY_CONFIRM = [
  '开启后，被允许来源的 Agent 对话原文会暂存到本机 runs/listener/；',
  '达到入库条件时，对话内容会发送给当前连接的模型服务用于抽取记忆。',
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
    const ok = await uiConfirm(PRIVACY_CONFIRM, { title: '开启主动监听' });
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
  bindConfig();

  // D8 根治：document 级事件委托——所有交互经单一 listener 按 data-act 分发。
  const ACTIONS = {
    start: startSystem,
    async demo(btn) {
      btn.setAttribute('aria-busy', 'true');
      try {
        const out = await api('/api/demo', {});
        notice('#records-notice', `示例记忆已载入（共 ${out.cards} 张卡）。可搜索查看，或通过「接入」页的 Agent 直接提问。`);
        loadRecords(); refresh();
      } catch (e) { notice('#records-notice', `载入失败：${e.message}`); }
      finally { btn.removeAttribute('aria-busy'); }
    },
    async reset() {
      if (!(await uiConfirm('将删除全部记忆卡与会话，无法恢复。确定清空？',
                            { danger: true, title: '清空记忆库' }))) return;
      try {
        await api('/api/reset', {});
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
    'cancel-edit': () => { resetModelQuery('pf'); $('#panel-editor').hidden = true; },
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
        const lines = [
          `LLM    ：${r.llm_summary}`,
          `降级   ：模型不可用时保存规则记忆；嵌入不可用时使用 BM25`,
        ];
        if (r.embed_summary) lines.push(`嵌入   ：${r.embed_summary}`);
        if (r.degraded_to) lines.push(`⚠ 降级中：${r.degraded_to}（${(r.llm_status || '').slice(0, 60)}）`);
        const tip = {
          rate_limited: '限流中：等待重置时刻；期间写入自动走备用/规则兜底。',
          insufficient_balance: '余额不足：请充值或更换 Key。',
          auth_error: '密钥无效：请检查连接配置中的密钥。',
          network_error: '网络不通：检查代理/防火墙；写入会自动降级。',
          model_error: '模型名错误：在编辑连接里点击「查询模型」后选择。',
          not_configured: '配置不完整：填写服务地址并查询模型；也可以使用离线规则。',
        }[r.llm?.status];
        if (tip) lines.push(`建议   ：${tip}`);
        log.textContent = lines.join('\n');
        setStatus(`API：${r.llm_summary}`);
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
      try {
        const preview = await api('/api/session/purge', { session_id });
        const counts = preview.counts || {};
        const confirmed = await uiConfirm(
          `清除会话 ${session_id}？将移除 ${counts.source_messages || 0} 条原始消息、` +
          `${counts.source_spans || 0} 个来源片段、${counts.cards || 0} 张依赖记忆卡` +
          `（包含引用该来源的跨会话卡）。此操作不可恢复；现有备份不会同步删除。`,
          { danger: true });
        if (!confirmed) return;
        const result = await api('/api/session/purge', { session_id, execute: true });
        notice('#records-notice', `已清除来源会话 ${session_id}，移除 ${result.count || 0} 张依赖卡。`);
        loadRecords($('#search-q').value.trim(), true); refresh();
        $('#record-detail').hidden = true;
      } catch (e) { notice('#records-notice', e.message); }
    },
    async 'record-delete'(btn) {
      const id = btn.dataset.id;
      if (!(await uiConfirm(`删除记忆卡 ${id}？这会删除派生卡及其证据链接，原始会话仍保留。`, { danger: true }))) return;
      try {
        const out = await api('/api/records/delete', { id });
        if (out.ok) {
          notice('#records-notice', `已删除 ${id}；原始会话仍保留`);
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
      $('#ingest-text').value = '';
      // P2-9：导入结果同时展示 info/warning（不再只显示会话数）
      let msg = `已导入 ${out.sessions} 个会话，落库 ${out.atoms_added ?? out.atoms ?? 0} 条原子，现有 ${out.cards} 张记忆卡`;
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
    $(`#${kind}-url`).addEventListener('keydown', event => {
      if (event.key === 'Enter') { event.preventDefault(); queryModels(kind); }
    });
    $(`#${kind}-model-choice`).addEventListener('change', event => {
      if (event.target.value) $(`#${kind}-model`).value = event.target.value;
      if (kind === 'em') embedDirty = true;
    });
  }
  $('#em-model').addEventListener('input', () => { embedDirty = true; });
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
      $('#panel-editor').hidden = true;
      notice('#link-notice', '连接已保存。「启动系统」后生效。');
      refresh();
    } catch (err) { notice('#link-notice', err.message); }
  };

  $('#embed-tier').onchange = () => {
    embedDirty = true;
    resetModelQuery('em');
    $('#embed-api-fields').hidden = $('#embed-tier').value !== 'openai';
    notice('#embed-legacy-notice', '');
  };
  $('#form-embed').onsubmit = async (event) => {
    event.preventDefault();
    const form = event.currentTarget;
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
    resetModelQuery('em');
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
  wireReadouts();
  const toastClose = $('#ingest-toast-close');
  if (toastClose) toastClose.addEventListener('click', hideIngestToast);
  bind();
  $('#status-date').textContent = `${todayField()} │ LMEM v5`;
  route();
  await refresh();
  setInterval(async () => {
    if (pollInFlight || document.hidden) return;  // 未返回不叠加；后台页暂停轮询
    pollInFlight = true;
    try {
      await refresh();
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
