"""Read-only conversational entry point using the existing LangGraph review."""
from __future__ import annotations

import json
import re
from langchain.agents import create_agent
from langchain.tools import tool
from . import progressive_reviews, storage
from .agent import chat_model
from .execution import call
from .config import config_value
from .plugins import registry

KEY = re.compile(r'\b[A-Z][A-Z0-9_]{1,29}-[1-9][0-9]{0,9}\b')


@tool
def inflow_tickets() -> dict:
    """Read the first ten issues in the order of the configured Jira inflow JQL."""
    jql = config_value('JIRA_INFLOW_JQL')
    if not jql:
        return {'status': 'unconfigured', 'tickets': [], 'message': 'Configure the Jira inflow JQL in Jira ingestion settings first.'}
    jira = registry.get('jira')
    try:
        rows = call(jira._search, 15, jql, 'summary,status,created,updated', 10)
        tickets = []
        for row in rows:
            key = str(row.get('key') or '')
            if not KEY.fullmatch(key):
                continue
            fields = row.get('fields') or {}
            tickets.append({'key': key, 'summary': str(fields.get('summary') or '')[:500],
                            'status': str((fields.get('status') or {}).get('name') or 'Unknown'),
                            'created': str(fields.get('created') or ''), 'updated': str(fields.get('updated') or '')})
        return {'status': 'success', 'tickets': tickets,
                'message': 'Showing up to 10 tickets in the order defined by the saved inflow JQL.'}
    except TimeoutError:
        return {'status': 'timeout', 'tickets': [], 'message': 'Jira inflow search timed out. Try again.'}
    except Exception:
        return {'status': 'unavailable', 'tickets': [], 'message': 'Jira inflow search is unavailable. Check the Jira connection and saved inflow filter.'}


def respond(message: str, previous_key: str = '', previous_job: str = '', actor: str = 'open-access') -> dict:
    message = str(message or '').strip()
    if not message or len(message) > 2000:
        raise ValueError('Enter a message of up to 2000 characters.')
    keys = list(dict.fromkeys(KEY.findall(message.upper())))
    if len(keys) > 1:
        return {'answer': 'Please ask about one Jira ticket at a time.', 'job': None}
    if not keys and re.search(r'\b(inflow|incoming|new tickets|new issues|latest tickets)\b', message, re.I):
        result = inflow_tickets.invoke({})
        return {'answer': result['message'], 'job': None, 'inflow': result}
    key = keys[0] if keys else str(previous_key or '').strip().upper()
    if key and not KEY.fullmatch(key):
        raise ValueError('Enter a valid Jira ticket key.')
    previous_job = str(previous_job or '')
    old = progressive_reviews.public_job(previous_job) if re.fullmatch(r'[0-9a-f]{32}', previous_job) else None
    if old and old['issue_key'] != key:
        old = None
    selected = []

    @tool
    def review_fallout_ticket(issue_key: str) -> str:
        """Start a read-only FalloutAssist review of the supplied Jira ticket."""
        if not key or issue_key.upper().strip() != key:
            return 'Only the ticket named in the conversation can be reviewed.'
        if selected:
            return json.dumps({'issue_key': key, 'status': selected[0]['status'], 'job_id': selected[0]['id']})
        job = old if old and not keys else progressive_reviews.submit(key, actor, publish=False)
        selected.append(job)
        return json.dumps({'issue_key': key, 'status': job['status'], 'job_id': job['id']})

    if not key:
        return {'answer': 'Please provide a Jira ticket key, for example SAC-12345, so I can investigate it.', 'job': None}
    # The model can decide when to invoke the existing read-only review tool.
    # Gated results are rendered separately; model prose is not used as a fix.
    try:
        agent = create_agent(model=chat_model(storage.settings()['temperature']), tools=[review_fallout_ticket],
            system_prompt=('You route a read-only FalloutAssist investigation. Call review_fallout_ticket '
                           'for the specified ticket. Never post comments or suggest corrective steps.'))
        call(agent.invoke, 30, {'messages': [{'role': 'user', 'content': f'Ticket: {key}\nQuestion: {message}'}]},
             config={'recursion_limit': 5})
    except Exception:
        # The ticket review remains usable if the chat model is unavailable.
        pass
    job = selected[0] if selected else (old if old and not keys else progressive_reviews.submit(key, actor, publish=False))
    if job['status'] in {'queued', 'running'}:
        answer = 'I am reviewing the ticket using FalloutAssist history and available related Jira work. The result will appear below.'
    elif job['status'] == 'failed':
        answer = 'The review could not be completed. Please retry or investigate manually.'
    else:
        answer = 'Here is the existing evidence-gated review for this ticket. Check the sources and warnings before acting.'
    return {'answer': answer, 'job': job, 'issue_key': key}
