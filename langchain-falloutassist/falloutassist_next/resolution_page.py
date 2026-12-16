"""The "Copy the resolution format" page behind the link in a Jira comment.

Same behaviour as the 8010 page: the team's 8-field table, pre-filled from the fix that
was posted on the ticket, with one-click copy. The copy puts two flavours on the
clipboard: an unstyled HTML table (Jira Cloud's editor turns it into a real table) and
the pipe markup (wiki editor, plain-text fields). Read-only: it records nothing.
"""

from __future__ import annotations

import html
import re

from .legacy8010 import watable

_FIX_BLOCK = re.compile(r"===\s*FIX\s*===\s*(.*?)\s*===\s*END\s*===", re.I | re.S)
# Jira wiki escapes written by workflow._wiki; the table needs the plain character.
_WIKI_ESCAPE = re.compile(r"\\([\\{}\[\]|*_+\-!^~?#])")


def build_template(description: str, comment_body: str) -> tuple[str, bool]:
    """(8-field table in wiki markup, True when pre-filled from the posted fix)."""
    match = _FIX_BLOCK.search(comment_body or "")
    if not match:
        return watable.blank_template(description), False
    fix = _WIKI_ESCAPE.sub(r"\1", match.group(1))
    return watable.from_fix_answer(description, fix), True


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Resolution format for __KEY__</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f9;--card:#fff;--text:#1d2430;--muted:#5b6573;--line:#d9dee5;--accent:#0b5cad;--on:#fff;--ok:#1c7a45}
@media(prefers-color-scheme:dark){:root{--bg:#14181e;--card:#1c222b;--text:#e6eaf0;--muted:#a0aaba;--line:#343d4a;--accent:#6db1f5;--on:#0e1318;--ok:#6fd09a}}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.5 system-ui,"Segoe UI",sans-serif}
main{max-width:760px;margin:0 auto;padding:32px 16px}
h1{font-size:1.4rem;margin:0 0 12px}
.scroll{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:8px;margin:16px 0}
table.wa{border-collapse:collapse;width:100%}
.wa th,.wa td{padding:10px 14px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}
.wa tr:last-child th,.wa tr:last-child td{border-bottom:0}
.wa th{width:32%;font-weight:600}.wa td{overflow-wrap:anywhere}
button{font:inherit;font-weight:600;padding:10px 18px;border:0;border-radius:6px;background:var(--accent);color:var(--on);cursor:pointer}
button:focus-visible{outline:3px solid var(--text);outline-offset:2px}
#done{margin-left:12px;color:var(--ok);font-weight:600}
.muted{color:var(--muted);font-size:.92rem}
.offscreen{position:absolute;left:-9999px;top:0}
</style></head><body><main>
<h1>Resolution format for __KEY__</h1>
__INTRO__
<div class="scroll"><table class="wa">__SHOWN__</table></div>
<button id="copy" type="button">Copy to clipboard</button><span id="done" role="status"></span>
<div class="offscreen" aria-hidden="true"><table id="plain">__PLAIN__</table>
<textarea id="tpl" readonly tabindex="-1">__TEMPLATE__</textarea></div>
<p class="muted">Paste this as your resolution comment when you close <b>__KEY__</b>; it pastes as a table.
Use <b>NA</b> for a row that doesn't apply, and keep account numbers and MSISDNs out of the Cause,
Solution applied and Customer action rows: those get reused on other customers' orders.</p>
<script>
document.getElementById('copy').addEventListener('click', function () {
  var table = document.getElementById('plain');
  var rich = table.outerHTML, plain = document.getElementById('tpl').value;
  var note = document.getElementById('done');
  function ok() {
    note.textContent = 'Copied as a table';
    setTimeout(function () { note.textContent = ''; }, 2500);
  }
  function legacy() {
    // The copy event sets both flavours; the selection only has to exist.
    function onCopy(e) {
      if (!e.clipboardData) { return; }
      e.clipboardData.setData('text/html', rich);
      e.clipboardData.setData('text/plain', plain);
      e.preventDefault();
    }
    var selection = window.getSelection(), range = document.createRange(), copied = false;
    range.selectNodeContents(table);
    selection.removeAllRanges(); selection.addRange(range);
    document.addEventListener('copy', onCopy);
    try { copied = document.execCommand('copy'); } catch (e) {}
    document.removeEventListener('copy', onCopy);
    if (copied) { selection.removeAllRanges(); ok(); return; }
    note.textContent = 'Press Ctrl+C: the table is selected';
  }
  if (navigator.clipboard && window.isSecureContext && window.ClipboardItem) {
    try {
      navigator.clipboard.write([new ClipboardItem({
        'text/html': new Blob([rich], {type: 'text/html'}),
        'text/plain': new Blob([plain], {type: 'text/plain'})
      })]).then(ok, legacy);
      return;
    } catch (e) { /* use the older copy below */ }
  }
  legacy();
});
</script></main></body></html>"""


def render(key: str, template: str, prefilled: bool, matched: str = "") -> str:
    esc = html.escape
    if prefilled:
        intro = ("<p>Pre-filled from the suggested workaround"
                 + (f" (matched <b>{esc(matched)}</b>)" if matched else "")
                 + ". <b>Check every row against what you actually did</b> and correct it before posting.</p>")
    else:
        intro = ("<p>No fix was suggested for this ticket, so only the rows known from the ticket are filled in. "
                 "Complete the rest with what you did.</p>")
    rows = watable.rows(template)
    values = {
        "KEY": esc(key), "INTRO": intro, "TEMPLATE": esc(template),
        "SHOWN": "".join(f"<tr><th scope='row'>{esc(label)}</th><td>{esc(value)}</td></tr>" for label, value in rows),
        # Unstyled <td> cells, so the paste takes Jira's own table look.
        "PLAIN": "".join(f"<tr><td>{esc(label)}</td><td>{esc(value)}</td></tr>" for label, value in rows),
    }
    # One pass, so ticket text that happens to contain a placeholder is never expanded.
    return re.sub(r"__(KEY|INTRO|TEMPLATE|SHOWN|PLAIN)__", lambda m: values[m.group(1)], _PAGE)
