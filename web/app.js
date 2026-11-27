(function () {
  'use strict';
  const helpers = window.BIResearchUI;
  const byId = id => document.getElementById(id);
  const state = { busy: false, info: null, sources: new Map() };
  const error = byId('request-error'), progress = byId('request-progress');
  function errorMessage(text) { error.textContent = text; error.hidden = !text; }
  function controls() {
    byId('load-button').disabled = state.busy || !state.info || state.info.loaded;
    byId('ask-button').disabled = state.busy || !state.info?.loaded || !state.info?.api_key_configured;
    byId('question-input').disabled = state.busy;
    document.querySelectorAll('.example-button').forEach(button => button.disabled = state.busy);
  }
  function renderInfo(info) {
    state.info = info;
    byId('snapshot-name').textContent = info.snapshot;
    byId('corpus-count').textContent = (Number.isInteger(info.paper_count) ? `${info.paper_count} 篇文献 · ` : '') + (Number.isInteger(info.chunk_count) ? `${info.chunk_count} 个索引块` : '索引尚不可用');
    byId('embedding-name').textContent = '向量：' + info.embedding_model;
    byId('generation-name').textContent = '生成：' + info.generation_model;
    byId('key-status').textContent = info.api_key_configured ? '服务端密钥已配置 · 不向页面传输' : '尚未配置百炼Key，请查看运行说明';
    byId('load-status').textContent = info.loaded ? '知识库已加载' : (info.index_available ? '已有索引 · 待加载本地模型' : '未发现可用统一索引');
    byId('load-button').textContent = info.loaded ? '已加载' : '加载知识库';
    controls();
  }
  async function request(url, options = {}, timeout = 240000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);
    try {
      const response = await fetch(url, { ...options, signal: controller.signal, credentials: 'same-origin' });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error?.message || '请求未完成，请检查服务端状态。');
      return data;
    } catch (cause) {
      if (cause.name === 'AbortError') throw new Error('等待超时。服务端可能仍在处理，本页不会自动重试；请等待后再操作。');
      if (cause instanceof TypeError) throw new Error('无法连接本地服务，请确认服务仍在运行。');
      throw cause;
    } finally { clearTimeout(timer); }
  }
  function selectSource(id) {
    const source = state.sources.get(id);
    if (!source) return;
    byId('source-detail').hidden = false;
    byId('evidence-empty').hidden = true;
    byId('source-id').textContent = '来源 [' + id + ']';
    byId('source-title').textContent = source.title;
    byId('source-page').textContent = helpers.pageLabel(source.pages);
    byId('source-kind').textContent = source.cited ? '答案已引用此材料' : '模型收到的材料，答案未引用';
    byId('source-content').textContent = source.content;
    byId('source-quote').textContent = source.quote;
    byId('quote-panel').hidden = !source.quote;
    const link = helpers.documentLink(source), pdf = byId('source-pdf');
    pdf.hidden = !link;
    if (link) pdf.setAttribute('href', link); else pdf.removeAttribute('href');
    byId('source-pdf-unavailable').hidden = Boolean(link);
    document.querySelectorAll('button[data-source-id]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.sourceId === id)));
  }
  function sourceButton(id, label, className) {
    const button = document.createElement('button');
    button.type = 'button'; button.className = className;
    button.textContent = label; button.dataset.sourceId = id;
    button.setAttribute('aria-label', '查看来源 ' + id);
    button.addEventListener('click', () => selectSource(id));
    return button;
  }
  function appendText(parent, text) {
    for (const part of helpers.segments(text, new Set(state.sources.keys()))) {
      parent.appendChild(part.source ? sourceButton(part.source, part.text, 'citation') : document.createTextNode(part.text));
    }
  }
  function renderAnswer(data) {
    state.sources = new Map((data.sources || []).map(source => [source.source_id, source]));
    byId('answer-body').replaceChildren(); byId('answer-sources').replaceChildren(); byId('evidence-list').replaceChildren();
    byId('source-detail').hidden = true; byId('evidence-empty').hidden = false;
    byId('evidence-count').textContent = state.sources.size + ' 条模型材料';
    for (const line of String(data.answer || '本次没有可展示的回答。').split('\n')) {
      if (!line.trim()) continue;
      const heading = line.match(/^#{1,4}\s+(.+)$/);
      const node = document.createElement(heading ? 'h3' : 'p');
      appendText(node, heading ? heading[1] : line);
      byId('answer-body').appendChild(node);
    }
    for (const source of state.sources.values()) {
      byId('answer-sources').appendChild(sourceButton(source.source_id, '[' + source.source_id + '] ' + source.title, 'source-chip'));
      byId('evidence-list').appendChild(sourceButton(source.source_id, source.source_id, 'source-chip'));
    }
    if (state.sources.size) selectSource(state.sources.keys().next().value);
    else byId('evidence-empty').textContent = '本次没有可展示的模型材料。无证据或请求失败时，不沿用上一题的来源。';
    const labels = { success: '回答已返回', no_evidence: '未找到足够证据', partial_citation: '部分引用可解析', provider_error: '模型请求失败', budget_exceeded: '达到请求或Token预算', truncated: '模型输出截断', invalid_response: '响应格式未通过检查', provenance_unavailable: '来源暂不可核对' };
    byId('answer-status').textContent = labels[data.status] || '请结合来源与状态审查';
    const elapsed = data.trace?.latency_ms;
    byId('answer-meta').textContent = (Number.isFinite(elapsed) ? `本次生成耗时 ${(elapsed / 1000).toFixed(1)} 秒 · ` : '') + '状态：' + data.status + ' · 引用定位不等于事实已获人工确认';
    byId('answer-panel').hidden = false;
  }
  function begin(message) { state.busy = true; controls(); errorMessage(''); progress.textContent = message; progress.hidden = false; }
  function end() { state.busy = false; progress.hidden = true; controls(); }
  byId('load-button').addEventListener('click', async () => {
    if (state.busy) return;
    begin('正在加载本地模型和已有索引，首次可能较慢；不会重建索引。');
    try { renderInfo(await request('/api/load', { method: 'POST' })); }
    catch (cause) { errorMessage(cause.message); }
    finally { end(); }
  });
  byId('question-form').addEventListener('submit', async event => {
    event.preventDefault();
    if (state.busy || !state.info?.loaded || !state.info?.api_key_configured) return;
    let body;
    try { body = helpers.questionBody(byId('question-input').value); }
    catch (cause) { errorMessage(cause.message); return; }
    byId('welcome').hidden = true;
    byId('question-panel').hidden = false;
    byId('current-question').textContent = body.question;
    // Clear the old answer and sources before a new request, including failures.
    byId('answer-panel').hidden = true; byId('source-detail').hidden = true;
    byId('evidence-list').replaceChildren(); byId('evidence-count').textContent = '0 条材料';
    byId('evidence-empty').hidden = false; byId('evidence-empty').textContent = '等待本次问题的材料……';
    state.sources.clear();
    begin('正在检索与生成，完成后一次返回；请勿重复提交。');
    try { renderAnswer(await request('/api/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }, 180000)); }
    catch (cause) { errorMessage(cause.message); byId('evidence-empty').textContent = '本次请求未完成，没有沿用上一题的证据。'; }
    finally { end(); }
  });
  document.querySelectorAll('.example-button').forEach(button => button.addEventListener('click', () => { byId('question-input').value = button.dataset.question; byId('question-input').focus(); }));
  const dialog = byId('about-dialog');
  byId('about-button').addEventListener('click', () => dialog.showModal());
  byId('about-close').addEventListener('click', () => dialog.close());
  request('/api/info', {}, 15000).then(renderInfo).catch(cause => { byId('load-status').textContent = '无法读取服务状态'; errorMessage(cause.message); });
})();
