/* Pure helpers shared by the buildless page and offline Node checks. */
(function (root) {
  'use strict';
  function questionBody(value) {
    const question = String(value).trim();
    if (!question || question.length > 2000) throw new Error('请输入1至2000个字符的问题。');
    return { question };
  }
  function pageLabel(pages) {
    const valid = Array.isArray(pages) ? pages.filter(x => Number.isInteger(x) && x > 0) : [];
    if (!valid.length) return 'PDF页码暂不可用';
    const first = Math.min(...valid), last = Math.max(...valid);
    return first === last ? `PDF 第 ${first} 页` : `PDF 第 ${first}–${last} 页`;
  }
  function documentLink(source) {
    if (!/^\/api\/documents\/[a-f0-9]{64}$/.test(source.document_url || '')) return null;
    const pages = Array.isArray(source.pages) ? source.pages.filter(x => Number.isInteger(x) && x > 0) : [];
    return source.document_url + (pages.length ? '#page=' + Math.min(...pages) : '');
  }
  function segments(text, sourceIds) {
    const output = [], pattern = /\[(E\d{1,6})\]/g;
    let end = 0, match;
    while ((match = pattern.exec(text))) {
      if (match.index > end) output.push({ text: text.slice(end, match.index) });
      output.push(sourceIds.has(match[1]) ? { source: match[1], text: match[0] } : { text: match[0] });
      end = pattern.lastIndex;
    }
    if (end < text.length) output.push({ text: text.slice(end) });
    return output;
  }
  const helpers = { questionBody, pageLabel, documentLink, segments };
  if (typeof module !== 'undefined' && module.exports) module.exports = helpers;
  else root.BIResearchUI = helpers;
})(globalThis);
