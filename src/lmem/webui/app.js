// LMem 桌面版前端逻辑：与本地 desktop.py JSON API 对接。
// 视觉规则（颜色/切角/字距/动效）全部由 endfield.css 承担，这里只做数据与交互。

import { wireReadouts, wireTheme, scramble } from './fx.js';
import { drawDial } from './dial.js';

const $ = (s) => document.querySelector(s);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};

const KIND_CN = { profile: '画像', atom: '原子', fact: '事实', note: '笔记' };
const PAGE_KEYS = ['overview', 'records', 'link', 'agents'];

let state = null;          // /api/state 的最新快照
let editingProfile = null; // 正在编辑的配置档原名（null=新建）
let startingInFlight = false;
let lastDialKey = '';
let lastProfilesKey = '';
let lastRecordsKey = '';
let lastAgentsKey = '';

// ---------------------------------------------------------------- 请求
async function api(path, body) {
  const opt = body === undefined
    ? {}
    : { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body) };
  const r = await fetch(path, opt);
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

// 原生确认对话框（pywebview/WebView2 下 window.confirm 不可靠）
function uiConfirm(text, { danger = false, title = '确认' } = {}) {
  return new Promise((resolve) => {
    const scrim = $('#dlg-scrim');
    const okBtn = $('#dlg-ok');
    $('#dlg-title').textContent = title;
    $('#dlg-text').textContent = text;
    okBtn.className = `ef-btn ${danger ? 'danger' : 'go'}`;
    scrim.hidden = false;
    okBtn.focus();
    const done = (v) => {
      scrim.hidden = true;
      okBtn.onclick = $('#dlg-cancel').onclick = null;
      document.removeEventListener('keydown', onKey);
      resolve(v);
    };
    const onKey = (e) => { if (e.key === 'Escape') done(false); };
    okBtn.onclick = () => done(true);
    $('#dlg-cancel').onclick = () => done(false);
    scrim.onclick = (e) => { if (e.target === scrim) done(false); };
    document.addEventListener('keydown', onKey);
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
}
window.addEventListener('hashchange', route);

// ---------------------------------------------------------------- 渲染
function fig(id, value) {
  const n = $(id);
  if (n.textContent !== String(value)) {
    n.textContent = value;
    scramble(n);
  }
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
  $('#embed-tier').value = st.embed_tier;
  $('#btn-start').textContent = st.running ? '重启系统' : '启动系统';
  // 底层数据变了（含服务重启/agent 写入导致的增减）→ 当前在看的列表自动刷新，
  // 防止总览计数与记忆库列表新旧不一致
  const dataKey = JSON.stringify([st.running, st.cards, st.active, st.sessions]);
  if (dataKey !== lastRecordsKey) {
    lastRecordsKey = dataKey;
    if (location.hash === '#/records') loadRecords($('#search-q').value.trim());
  }
  $('#cmdbar-status').textContent = st.running ? '运行中' : '未启动';
  // D9：页脚计数接入轮询（busy 操作中不覆盖瞬时提示）
  if (st.running && document.body.dataset.busy !== '1')
    $('#status-text').textContent = `记忆卡 ${st.cards} 张 · ${st.active} 活跃 · 就绪`;
  notice('#overview-notice', st.notice_overview || '');
  drawDialIfNeeded(st);
  renderProfiles(st);
}

function drawDialIfNeeded(st) {
  const byKind = st.by_kind || {};
  const entries = Object.entries(byKind).filter(([, v]) => v > 0);
  const total = entries.reduce((s, [, v]) => s + v, 0);
  // 内容未变就不重绘：保住 hover 态、避免每 5s 闪烁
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
  // 内容未变就跳过重建：避免轮询期间吞掉用户点击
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
  // originalName：显式传 null = 用模板新建（预设）；不传 = 编辑 p 这条；
  // 注意不能用 ??（null 会被吞掉落回 p.name，预设就变成"编辑不存在的配置"）
  editingProfile = p ? (originalName !== undefined ? originalName : p.name) : null;
  $('#panel-editor').hidden = false;
  $('#editor-title').textContent = editingProfile ? '编辑连接' : '新建连接';
  $('#pf-name').value = p ? p.name : '';
  $('#pf-protocol').value = p ? p.protocol : 'openai';
  $('#pf-url').value = p ? p.base_url : '';
  $('#pf-model').value = p ? p.model : '';
  $('#pf-key').value = '';
  $('#dl-models').innerHTML = '';
  $('#pf-models-msg').textContent =
    '填写 Base URL 后自动查询可用模型；不支持查询的端点直接输入即可';
  const cm = $('#pf-check-msg'); cm.hidden = true; cm.textContent = '';
  $('#panel-editor').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ---------------------------------------------------------------- 动作
async function refresh() {
  try {
    renderState(await api('/api/state'));
  } catch (e) { /* 轮询失败静默，下一轮重试 */ }
}

async function startSystem() {
  if (startingInFlight) return;
  if (state?.running &&
      !(await uiConfirm('系统已在运行，重启以应用新配置？'))) return;
  startingInFlight = true;
  const btn = $('#btn-start');
  btn.setAttribute('aria-busy', 'true');
  setStatus('启动中', true);
  try {
    const out = await api('/api/start', {});
    notice('#overview-notice',
      `系统就绪（${out.llm} / ${out.embed}，记忆卡 ${out.cards} 张）。` +
      '到「记忆库」页导入记忆；对话请通过接入的 Agent 进行（「接入」页）。');
    setStatus(`记忆卡 ${out.cards} 张 · 就绪`);
  } catch (e) {
    notice('#overview-notice', `启动失败：${e.message}`);
    setStatus('启动失败');
  } finally {
    startingInFlight = false;
    btn.removeAttribute('aria-busy');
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
    // D8 缓解：结果未变不重建列表（防轮询期重建吞点击/冲输入焦点）
    const rk = JSON.stringify([query, out.total, out.rows.length,
      out.rows[0] && out.rows[0].id,
      out.rows[out.rows.length - 1] && out.rows[out.rows.length - 1].id]);
    if (!force && rk === lastRecordsRender) return;
    lastRecordsRender = rk;
    $('#records-count').textContent = `显示 ${out.rows.length} │ 共 ${out.total} 张`;
    $('#records-empty').hidden = out.rows.length > 0;
    const ul = $('#records');
    ul.replaceChildren();
    out.rows.forEach((r, i) => {
      const li = el('li');
      const main = el('div');
      const title = el('div');
      title.append(
        el('span', 'ef-tag', `No.${String(i + 1).padStart(3, '0')}`),
        el('span', 'ef-state', KIND_CN[r.kind] || r.kind));
      main.append(title);
      const meta = el('div', 'meta');
      meta.append(el('span', 'ef-field', (r.date || '无日期').replaceAll('-', '.')));
      main.append(meta);
      main.append(el('div', '', String(r.content).slice(0, 120)));
      main.style.cursor = 'pointer';
      main.onclick = () => showRecordDetail(r);
      li.append(main);
      ul.append(li);
    });
  } catch (e) { notice('#records-notice', `读取失败：${e.message}`); }
}

function showRecordDetail(r) {
  const d = $('#record-detail');
  d.hidden = false;
  const f = el('span', 'ef-field',
    `编号 ${r.id} │ 类型 ${KIND_CN[r.kind] || r.kind} │ 日期 ${(r.date || '').replaceAll('-', '.') || '—'} │ ${r.expired ? '已失效' : '有效'}`);
  const body = el('div', '', r.content);
  // P1-3：单卡管理——失效/恢复 + 删除（双时间轴入口）
  const acts = el('p', 'ef-actions');
  const btnV = el('button', 'ef-btn small',
                  r.expired ? '恢复生效' : '标记失效（保留历史）');
  btnV.dataset.act = 'record-validity';
  btnV.dataset.id = r.id;
  btnV.dataset.active = r.expired ? '1' : '';
  const btnD = el('button', 'ef-btn small danger', '删除');
  btnD.dataset.act = 'record-delete';
  btnD.dataset.id = r.id;
  acts.append(btnV, btnD);
  d.replaceChildren(f, body, acts);
  d.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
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
    if (editingProfile === p.name) {   // 正在编辑的档被删 → 关编辑器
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
    if (key === lastAgentsKey) return;   // 未变化不重建（保住点击）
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
      // 状态以配置文件为中心如实描述（是否装了应用不做臆断）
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

// ---------------------------------------------------------------- 绑定
function bind() {

  // ============================================================
  // D8 根治：document 级事件委托——所有交互经单一 listener 按 data-act
  // 分发。元素被轮询/列表重建替换也永不丢响应；不再依赖元素存活。
  // ============================================================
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
    'cancel-edit': () => { $('#panel-editor').hidden = true; },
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
          `备用   ：${r.fallback?.available
            ? '✅ DeepSeek（主端点失败自动切换，熔断 5 分钟）' : '⚪ 未配置'}`,
        ];
        if (r.embed_summary) lines.push(`嵌入   ：${r.embed_summary}`);
        if (r.degraded_to) lines.push(`⚠ 降级中：${r.degraded_to}（${(r.llm_status || '').slice(0, 60)}）`);
        const tip = {
          rate_limited: '限流中：等待重置时刻；期间写入自动走备用/规则兜底。',
          insufficient_balance: '余额不足：请充值或更换 Key。',
          auth_error: '密钥无效：请检查连接配置中的密钥。',
          network_error: '网络不通：检查代理/防火墙；写入会自动降级。',
          model_error: '模型名错误：在编辑连接里填好 Base URL 后自动查询可用模型。',
          not_configured: '未配置密钥：当前为离线演示模式。',
        }[r.llm?.status];
        if (tip) lines.push(`建议   ：${tip}`);
        log.textContent = lines.join('
');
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
    async 'record-delete'(btn) {
      const id = btn.dataset.id;
      if (!(await uiConfirm(`删除记忆卡 ${id}？不可恢复。`, { danger: true }))) return;
      try {
        const out = await api('/api/records/delete', { id });
        if (out.ok) {
          notice('#records-notice', `已删除 ${id}`);
          loadRecords($('#search-q').value.trim(), true); refresh();
          $('#record-detail').hidden = true;
        } else notice('#records-notice', '删除失败：未找到该卡');
      } catch (e) { notice('#records-notice', e.message); }
    },
    preset(chip) {
      const preset = (state?.presets || []).find((p) => p.name === chip.textContent);
      if (!preset) return;
      openEditor({ name: preset.name, protocol: preset.protocol,
                   base_url: preset.base_url, model: preset.model }, null);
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
  // D10 双保险：document 级事件委托——列表/表单被轮询重建也不影响回车搜索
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
      notice('#records-notice', `已导入 ${out.sessions} 个会话，现有 ${out.cards} 张记忆卡`);
      loadRecords($('#search-q').value.trim());
      refresh();
    } catch (err) { notice('#records-notice', `导入失败：${err.message}`); }
    finally { btn.removeAttribute('aria-busy'); }
  };




  // —— 模型自动查询：URL 填写正确（失焦/回车）即拉取 /v1/models 填 datalist；
  // —— 不提供查询的端点静默降级为手输（提示但不打扰）——
  let modelsTimer = null;
  const autoQueryModels = () => {
    clearTimeout(modelsTimer);
    modelsTimer = setTimeout(async () => {
      const proto = $('#pf-protocol').value;
      const url = $('#pf-url').value.trim();
      if (proto !== 'openai' || !/^https?:\/\//.test(url)) return;
      const msg = $('#pf-models-msg');
      const cur = $('#pf-model').value.trim();
      try {
        const out = await api('/api/profiles/models', { draft: {
          base_url: url, api_key: $('#pf-key').value.trim(),
        } });
        if (out.ok) {
          $('#dl-models').innerHTML =
            out.models.map(m => `<option value="${m}"></option>`).join('');
          if (!cur || !out.models.includes(cur)) {
            const pick = out.models.includes('deepseek-chat') ? 'deepseek-chat'
              : out.models.includes('glm-5.3-flash') ? 'glm-5.3-flash'
              : out.models[0];
            $('#pf-model').value = pick;
          }
          msg.textContent = `已自动查到 ${out.models.length} 个模型，点击模型名下拉选择`;
        } else if (cur === '') {
          msg.textContent = '该端点不提供模型查询，请直接输入模型名';
        }
      } catch (e) { /* 查询失败不打扰填写；保存前可用「测试连接」验证 */ }
    }, 350);
  };
  $('#pf-url').addEventListener('change', autoQueryModels);
  $('#pf-url').addEventListener('keydown', e => { if (e.key === 'Enter') autoQueryModels(); });
  $('#pf-key').addEventListener('change', autoQueryModels);   // 补密钥后重查(私有模型)
  $('#pf-protocol').addEventListener('change', () => {        // 协议切换重置提示
    if ($('#pf-protocol').value !== 'openai')
      $('#pf-models-msg').textContent = '该协议暂无列表服务，请直接输入模型名';
  });

  // —— 表单草稿：测试连接（分类诊断，未保存即可测）——
    const cm = $('#pf-check-msg');
    cm.hidden = false; cm.textContent = '测试中…'; cm.dataset.flag = '结果';
    try {
      const out = await api('/api/profiles/check', { draft: {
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
  };

  // —— API 状态（当前激活连接的可用性/降级链报告）——
    const log = $('#apistatus-log');
    log.hidden = false; log.textContent = '探测中…';
    setStatus('探测 API 状态…', true);
    try {
      const r = await api('/api/status', {});
      const lines = [
        `LLM    ：${r.llm_summary}`,
        `备用   ：${r.fallback?.available
          ? '✅ DeepSeek（主端点失败自动切换，熔断 5 分钟）' : '⚪ 未配置'}`,
      ];
      if (r.embed_summary) lines.push(`嵌入   ：${r.embed_summary}`);
      if (r.degraded_to) lines.push(`⚠ 降级中：${r.degraded_to}（${(r.llm_status || '').slice(0, 60)}）`);
      const tip = {
        rate_limited: '限流中：等待重置时刻；期间写入自动走备用/规则兜底。',
        insufficient_balance: '余额不足：请充值或更换 Key。',
        auth_error: '密钥无效：请检查连接配置中的密钥。',
        network_error: '网络不通：检查代理/防火墙；写入会自动降级。',
        model_error: '模型名错误：在编辑连接里点「查询模型」获取可用列表。',
        not_configured: '未配置密钥：当前为离线演示模式。',
      }[r.llm?.status];
      if (tip) lines.push(`建议   ：${tip}`);
      log.textContent = lines.join('\n');
      setStatus(`API：${r.llm_summary}`);
    } catch (e) {
      log.textContent = `探测失败：${e.message || e}`;
      setStatus('API 状态探测失败');
    }
  };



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
        },
      });
      $('#panel-editor').hidden = true;
      notice('#link-notice', '连接已保存。「启动系统」后生效。');
      refresh();
    } catch (err) { notice('#link-notice', err.message); }
  };

  $('#form-embed').onsubmit = (e) => e.preventDefault();
  $('#embed-tier').onchange = async (e) => {
    try {
      await api('/api/embed', { tier: e.target.value });
      notice('#link-notice', `嵌入档位已切换为 ${e.target.value}。「启动系统」后生效。`);
      refresh();
    } catch (err) { notice('#link-notice', err.message); }
  };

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

async function boot() {
  wireTheme();
  wireReadouts();
  bind();
  $('#status-date').textContent = `${todayField()} │ LMEM v4`;
  route();
  await refresh();
  setInterval(async () => {
    if (pollInFlight || document.hidden) return;  // 未返回不叠加；后台页暂停轮询
    pollInFlight = true;
    try { await refresh(); } finally { pollInFlight = false; }
  }, 6000);
}

boot();
