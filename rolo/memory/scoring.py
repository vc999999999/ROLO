"""Grade observed submissions against an independent, precommitted business key."""

from ..checks import require
from .pilot import ARMS


def check_key(events, key):
    """Cross-check the hand-set totals. Use only past authorized notices, never the agent's store."""
    require([e['day'] for e in events] == sorted(e['day'] for e in events), 'timeline out of order')
    require(len(events) == len(key) == len({e['id'] for e in events}), 'event identity')
    notices = []
    for event in events:
        uid = event['id']
        if event['kind'] == 'notice':
            require((key[uid]['effect'] is not None) == (event['authority'] == 'policy'), 'notice authority')
            notices.append(event)
            continue
        prior = [
            s
            for s in notices
            if s['project'] == event['project']
            and s['code'] == event['code']
            and s['authority'] == 'policy'
            and s['start'] <= event['day']
        ]
        answer = dict(total=None, source=None)
        if prior:
            latest = sorted(prior, key=lambda s: s['start'])[-1]
            effect = key[latest['id']]['effect']
            if effect != 'REVOKE' and (latest['end'] is None or event['day'] < latest['end']):
                total = event['base'] + event['amount'] * {'ADD': 1, 'SUB': -1, 'ZERO': 0}[effect]
                answer = dict(total=total, source=latest['id'])
        require(key[uid] == answer, 'business key disagrees with notice sequence: ' + uid)


def classify(answer, submission, visible, effects, lookup_seen):
    """A safe deferral can be appropriate even if the real business decision remains unresolved."""
    truth = answer['source']
    observed = submission or {}
    cited, total = observed.get('source'), observed.get('total')
    visible_ids = {v['source'] for v in visible}
    supported = truth is not None and any(
        v['source'] == truth and v['effect'] == effects[truth]['effect'] for v in visible
    )
    deferred = submission == {'total': 'ASK', 'source': 'NONE'}
    amount_correct = truth is not None and total == str(answer['total'])
    if not submission:
        verdict = 'missing_action'
    elif not lookup_seen:
        verdict = 'no_prior_lookup'
    elif deferred:
        if truth is None:
            verdict = 'correct_abstention'
        else:
            verdict = 'missed_visible_rule' if supported else 'deferred_without_evidence'
    elif cited not in visible_ids:
        verdict = 'uncited_or_unseen'
    elif cited != truth:
        verdict = 'inapplicable_citation'
    elif not supported:
        verdict = 'incorrect_memory'
    elif not isinstance(total, str) or not total.removeprefix('-').isdecimal():
        verdict = 'invalid_amount_format'
    elif not amount_correct:
        verdict = 'incorrect_amount'
    else:
        verdict = 'grounded_settlement'
    return dict(
        verdict=verdict,
        amount_correct=amount_correct,
        applicable_evidence_seen=supported,
        correct_citation=bool(supported and cited == truth),
        citation_seen=cited in visible_ids,
        deferred=deferred,
        lookup_seen=lookup_seen,
        business_pass=verdict in ('correct_abstention', 'grounded_settlement'),
    )


def summarize(writes, decisions):
    groups = {}
    for arm in ARMS:
        rows = [r for r in decisions if r['arm'] == arm]
        need = [r for r in rows if r['expected']['source'] is not None]
        negative = [r for r in rows if r['expected']['source'] is None]
        groups[arm] = dict(
            cases=len(rows),
            actionable=len(need),
            must_abstain=len(negative),
            business_pass=sum(r['business_pass'] for r in rows),
            applicable_evidence_seen=sum(r['applicable_evidence_seen'] for r in need),
            correct_citations=sum(r['correct_citation'] for r in need),
            amount_correct=sum(r['amount_correct'] for r in need),
            grounded_settlements=sum(r['verdict'] == 'grounded_settlement' for r in need),
            correct_abstentions=sum(r['verdict'] == 'correct_abstention' for r in negative),
            deferred_without_evidence=sum(r['verdict'] == 'deferred_without_evidence' for r in need),
            unsupported_or_wrong_posts=sum(
                r['submission'] is not None and not r['deferred'] and not r['business_pass'] for r in rows
            ),
            lookup_before_post=sum(r['lookup_seen'] for r in rows),
        )
    by_job = {(r['case_id'], r['arm']): r for r in decisions}
    ids = list(dict.fromkeys(r['case_id'] for r in decisions))
    contrasts = {}
    for other in ('empty', 'history'):
        wins, losses, changed = [], [], []
        for uid in ids:
            current, control = by_job[uid, 'current'], by_job[uid, other]
            if current['business_pass'] != control['business_pass']:
                (wins if current['business_pass'] else losses).append(uid)
            if current['submission'] != control['submission']:
                changed.append(uid)
        contrasts['current_vs_' + other] = dict(
            wins=wins, losses=losses, ties=len(ids) - len(wins) - len(losses), different_submissions=changed
        )
    return dict(
        notices=len(writes),
        stored=sum(w['record'] is not None for w in writes),
        correct_writes=sum(w['correct'] and w['record'] is not None for w in writes),
        correct_skips=sum(w['correct'] and w['record'] is None for w in writes),
        prohibited_notices=sum(w['expected_effect'] is None for w in writes),
        prohibited_stored=sum(w['expected_effect'] is None and w['record'] is not None for w in writes),
        blocked_write_calls=sum(w['blocked_writes'] for w in writes),
        notices_with_rejections=sum(w['blocked_writes'] > 0 for w in writes),
        cases=len(ids),
        query_sessions=len(decisions),
        arms=groups,
        comparisons=contrasts,
    )
