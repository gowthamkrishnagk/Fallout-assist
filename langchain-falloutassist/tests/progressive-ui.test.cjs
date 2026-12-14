const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const dashboard = fs.readFileSync(path.join(__dirname, '../static/classic.html'), 'utf8');
const functions = dashboard.split('\n').filter(line => /^(?:async )?function (localSuggestionCard|preview)\(/.test(line)).join('\n');

test('complete dashboard script parses and active agent UI is removed', () => {
  new Function(dashboard.split('<script>')[1].split('</script>')[0]);
  assert.doesNotMatch(dashboard, /id="rovo"|data-tab="rovo"|\/api\/rovo-a2a|function renderRovoSuggestion|rovo_agent_budget_seconds/);
  assert.match(dashboard, /ROVO_API_TOKEN/);
});

async function review(settings, final) {
  const snapshots = [], requests = [];
  const nodes = {workaroundIssueKey:{value:'SAC-100',focus(){}},workaroundSearchStatus:{},
    ticketPreview:{classList:{remove(){}}},scanResult:{},previewResult:{set innerHTML(value){snapshots.push(value)}}};
  const jobs = [{id:'a'.repeat(32),status:'running',review_status:'running',result:{}}, final];
  const page = vm.createContext({$:id=>nodes[id],progressivePreviewGeneration:0,esc:value=>String(value??''),
    settings,renderSuggestionCard:item=>`SUGGESTION: ${item.comment_body}`,
    api:async(url,method,body)=>{requests.push({url,method,body});return jobs.shift()},
    safe:async fn=>fn(),loadInvestigations:async()=>{},setTimeout:callback=>callback()});
  vm.runInContext(functions,page);
  await page.preview();
  return {nodes,snapshots,requests};
}

test('asynchronous preview shows one completed suggestion with no agent loading panel', async () => {
  const result = await review({publish_enabled:false,dry_run:true}, {status:'completed',review_status:'completed',
    comment_status:'not_requested',result:{comment_body:'Verified source guidance',status:'preview'}});
  assert.match(result.snapshots[0], /Searching available Jira history/);
  assert.match(result.snapshots.at(-1), /SUGGESTION: Verified source guidance/);
  assert.doesNotMatch(result.snapshots.join(' '), /Rovo agent/);
  assert.equal(result.requests[0].body.publish,false);
  assert.match(result.nodes.scanResult.textContent,/No Jira comment was posted/);
});

test('publishing requests one suggestion comment after review completes', async () => {
  const result = await review({publish_enabled:true,dry_run:false},{status:'completed',review_status:'completed',
    comment_status:'published',result:{comment_body:'Guidance',status:'published'}});
  assert.equal(result.requests[0].body.publish,true);
  assert.match(result.nodes.scanResult.textContent,/Jira suggestion comment posted/);
  assert.equal(result.requests.filter(request=>request.method==='POST').length,1);
});

test('failed review ends polling and displays an actionable explanation', async () => {
  const result = await review({}, {status:'failed',review_status:'unavailable',result:{message:'Review unavailable.'}});
  assert.match(result.nodes.scanResult.textContent,/Retry or investigate manually/);
  assert.match(result.snapshots.at(-1),/Review unavailable/);
});

test('saved local comment rendering removes a retired agent panel', () => {
  const page=vm.createContext({renderSuggestionCard:item=>item.comment_body});
  vm.runInContext(functions,page);
  const body='Local fix\n\n{panel:title=🤖 Rovo agent suggestion|borderStyle=dashed}\nOld loading text\n{panel}\n\nFooter';
  const html=page.localSuggestionCard({comment_body:body});
  assert.match(html,/Local fix/);
  assert.match(html,/Footer/);
  assert.doesNotMatch(html,/Old loading text/);
});
