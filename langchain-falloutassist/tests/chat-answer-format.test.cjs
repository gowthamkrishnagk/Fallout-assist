const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const page = fs.readFileSync(path.join(__dirname, '../static/dashboard.html'), 'utf8');
const start = page.indexOf('/* Answers in the 8010 resolution format');
const end = page.indexOf('async function copyFix');
const code = page.slice(start, end);

function render(text) {
  const esc = v => String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const ctx = vm.createContext({S: {}, esc, icon: () => '',
    linkCitations: (t, known) => esc(t).replace(/\[(SAC-\d+)\]/g, (m, k) => known.has(k) ? `<a class="cite">${k}</a>` : k)});
  vm.runInContext(code + '\nthis.answerBlock = answerBlock; this.S = S;', ctx);
  return {html: ctx.answerBlock(text, new Set(['SAC-1', 'SAC-2'])), copied: ctx.S.fixCopy};
}

const ANSWER = `SAC-900103 — Insurance Details to Asurion Resume
Error: The updates for cancelled enrollment are not allowed

=== FIX ===
Root Cause: The enrollment was cancelled in Asurion before the resume
1. Check the enrollment status in Asurion.
2. Complete the failed step in Salesforce.
=== END ===
System modified: Salesforce
Customer action: Confirm the insurance shows active

Verify before acting: The enrollment really is cancelled for this order
Sources: [SAC-1] [SAC-2]
Search: local search; Synapt had no same-failure match`;

test('8010-format answer renders a FIX block, numbered steps and labelled rows', () => {
  const {html, copied} = render(ANSWER);
  assert.match(html, /<div class="fx-title">SAC-900103 — Insurance Details to Asurion Resume<\/div>/);
  assert.match(html, /<span class="fx-label">Error<\/span><span>The updates for cancelled enrollment are not allowed<\/span>/);
  assert.match(html, /class="fixblock"/);
  assert.match(html, /<span class="fx-label">Root Cause<\/span><span>The enrollment was cancelled/);
  assert.match(html, /<ol><li>Check the enrollment status in Asurion\.<\/li><li>Complete the failed step in Salesforce\.<\/li><\/ol>/);
  assert.match(html, /class="fx-tail">.*System modified.*Salesforce.*Customer action/s);
  assert.match(html, /<span class="fx-label">Sources<\/span><span><a class="cite">SAC-1<\/a> <a class="cite">SAC-2<\/a><\/span>/);
  assert.match(html, /<span class="fx-label">Search<\/span>/);
  assert.equal(copied.length, 1);
  assert.equal(copied[0], ['=== FIX ===', 'Root Cause: The enrollment was cancelled in Asurion before the resume',
    '1. Check the enrollment status in Asurion.', '2. Complete the failed step in Salesforce.', '=== END ===',
    'System modified: Salesforce', 'Customer action: Confirm the insurance shows active'].join('\n'));
});

test('no reliable workaround is shown as a warning, not a FIX block', () => {
  const {html} = render('SAC-9 — Activate plan\nError: E1\n\n=== NO RELIABLE WORKAROUND ===\nSearched Synapt and local history; closest lead [SAC-1].');
  assert.match(html, /class="fx-none"/);
  assert.doesNotMatch(html, /class="fixblock"/);
  assert.match(html, /closest lead <a class="cite">SAC-1<\/a>/);
});

test('other answers keep the plain rendering, and markup is escaped', () => {
  const {html} = render('- Jira: ok\n- Synapt: ok <script>');
  assert.equal(html, '<div class="text">- Jira: ok\n- Synapt: ok &lt;script&gt;</div>');
});

test('the complete dashboard script still parses', () => {
  new Function(page.split('<script>')[1].split('</script>')[0]);
});
