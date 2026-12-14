const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const dashboard = fs.readFileSync(path.join(__dirname, '../static/classic.html'), 'utf8');
const functions = dashboard.split('\n').filter(line => /^(function selectedDocumentMetadata|function updateDocumentMetadata)/.test(line)).join('\n');

function form(values = {}) {
  const nodes = {};
  for (const id of ['documentKind', 'documentConceptType', 'documentLifecycle', 'documentVersion',
    'documentTags', 'documentSourceUrl', 'documentDescription', 'documentTitle', 'documentStep',
    'documentError', 'documentOrderType', 'documentOrderReason', 'documentRelease',
    'documentAccountType', 'documentBillingType', 'documentTargetSystem', 'documentTableStatus',
    'documentMetadataFields', 'documentMetadataPreview']) {
    nodes[id] = { value: values[id] || '', classList: { toggle() {} } };
  }
  const context = vm.createContext({ $: id => nodes[id] });
  vm.runInContext(functions, context);
  return { nodes, context };
}

test('blank form preserves file metadata rather than promoting an existing draft', () => {
  const { nodes, context } = form({ documentKind: 'sop' });
  assert.equal(JSON.stringify(context.selectedDocumentMetadata()), '{}');
  context.updateDocumentMetadata();
  assert.match(nodes.documentMetadataPreview.textContent, /File metadata is preserved/);
  assert.equal(nodes.documentMetadataFields.disabled, false);
});

test('selected fields and applicability appear in a text-only YAML preview', () => {
  const { nodes, context } = form({ documentKind: 'sop', documentConceptType: 'Playbook',
    documentLifecycle: 'draft', documentVersion: '2', documentTags: 'aria, subscriber',
    documentTitle: 'Subscriber "missing"', documentError: 'NO_SUBSCRIBER',
    documentSourceUrl: 'https://wiki.example/sop' });
  const selected = JSON.parse(JSON.stringify(context.selectedDocumentMetadata()));
  assert.deepEqual(selected.tags, ['aria', 'subscriber']);
  assert.equal(selected.status, 'draft');
  context.updateDocumentMetadata();
  const preview = nodes.documentMetadataPreview.textContent;
  assert.match(preview, /status: "draft"/);
  assert.match(preview, /error_description: "NO_SUBSCRIBER"/);
  assert.match(preview, /resource: "https:\/\/wiki.example\/sop"/);
  assert.equal(nodes.documentMetadataPreview.innerHTML, undefined);
});

test('reference-document mode disables the SOP metadata fieldset', () => {
  const { nodes, context } = form({ documentKind: 'document' });
  context.updateDocumentMetadata();
  assert.equal(nodes.documentMetadataFields.disabled, true);
});
