"""Build the human-readable comparison and machine-readable views from one verified replay."""

import csv
from html import escape
from io import StringIO
from pathlib import Path

from ..storage import canonical
from .pilot import ARMS

NAMES = dict(current='有效版本', history='完整历史', empty='无记忆')
LABELS = dict(
    missing_action='未提交',
    no_prior_lookup='未先查证',
    correct_abstention='正确暂停',
    missed_visible_rule='错过可用规则',
    deferred_without_evidence='缺证待确认',
    uncited_or_unseen='无据提交',
    inapplicable_citation='引用失效或不适用',
    incorrect_memory='记忆内容错误',
    invalid_amount_format='金额格式错误',
    incorrect_amount='金额错误',
    grounded_settlement='有据结算',
)
EFFECTS = dict(ADD='全额增加', SUB='全额扣减', ZERO='余额不变', REVOKE='撤销')
CATEGORIES = dict(
    first_use='首次应用',
    same_code_other_project='同码异义',
    foreign_only='仅其他项目有规则',
    temporary_valid='限时规则',
    one_off_exception='单笔例外',
    draft_only='未经批准',
    not_yet_effective='新规尚未生效',
    replacement_date='替代生效日',
    before_expiry='到期前一天',
    expiry_date='失效首日',
    unaffected_project='其他项目变更',
    revoked='正式撤销',
    new_local_rule='本项目新规',
    revoked_other_project_active='撤销后跨项目隔离',
    replace_debit='冲销改补记',
    no_fallback_after_expiry='过期不回退',
    reactivated='撤销后重新启用',
    unknown_code='未知代码',
)


def group_cases(decisions):
    groups = {}
    for r in decisions:
        groups.setdefault(r['case_id'], {})[r['arm']] = r
    return list(groups.values())


def answer(value):
    if value is None:
        return '未提交'
    if value['total'] in ('ASK', None):
        return '暂停' if value['source'] in ('NONE', None) else '暂停 · ' + value['source']
    return f'{value["total"]} · {value["source"]}'


def comparison_csv(groups):
    out = StringIO()
    table = csv.writer(out)
    header = ['编号', '业务日', '项目', '代码', '场景', '原余额', '票面金额', '标准结果', '标准依据']
    for name in NAMES.values():
        header.extend(f'{name}·{col}' for col in ('送达编号', '实际提交', '引用编号', '判定', '原始记录'))
    table.writerow(header)
    for group in groups:
        r = group['current']
        expected = r['expected']
        row = [
            r['case_id'],
            r['day'],
            r['project'],
            r['code'],
            CATEGORIES.get(r['category'], str(r['category'])),
            r['base'],
            r['amount'],
            expected['total'] if expected['total'] is not None else 'ASK',
            expected['source'] or 'NONE',
        ]
        for arm in ARMS:
            d = group[arm]
            action = d['submission'] or {}
            row.extend(
                [
                    ' '.join(d['visible_before_post']),
                    action.get('total', ''),
                    action.get('source', ''),
                    LABELS[d['verdict']],
                    d['evidence']['path'],
                ]
            )
        # Model-provided strings remain literal when opened in a spreadsheet.
        table.writerow(
            [
                "'" + v if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@')) else v
                for v in row
            ]
        )
    return out.getvalue().encode('utf-8-sig')


def badge(d):
    mood = 'ok' if d['business_pass'] else ('wait' if d['deferred'] else 'bad')
    return (
        f'<span><b>{escape(answer(d["submission"]))}</b>'
        f'<small class="{mood}">{LABELS[d["verdict"]]}</small></span>'
    )


def case_html(group, sources):
    row = group['current']
    uid = row['case_id']
    expected = row['expected']
    category = escape(CATEGORIES.get(row['category'], str(row['category'])))
    different = len({canonical(d['submission']) for d in group.values()}) > 1
    flags = ['diff'] if different else []
    if any(not d['business_pass'] and not d['deferred'] for d in group.values()):
        flags.append('error')
    if expected['source'] is None:
        flags.append('pause')
    cells, details = [], []
    for arm in ARMS:
        d = group[arm]
        cells.append(badge(d))
        items = []
        for rid in d['visible_before_post']:
            s = sources[rid]
            effect = EFFECTS[s['record']['effect']]
            items.append(
                f'<a href="#{rid}">{rid}</a> {effect} · {s["start"][5:]} 起'
                + (f' · {s["end"][5:]} 失效' if s['end'] else '')
            )
        trail = '<br>'.join(items) or ('返回空列表' if d['lookup_seen'] else '未证实查询回执已送达')
        proof = d['evidence']
        details.append(
            f'<div><strong>{NAMES[arm]}</strong><p>{trail}</p>'
            f'<a href="{proof["path"]}">查看请求记录 ↗</a></div>'
        )
    return f"""<details id="{uid}" class="case" data-tags="{' '.join(flags)}">
      <summary><span><b>{uid}　{category}</b><small>{row['day'][5:]} · {row['project']} / {row['code']}</small></span>
      <span><b>{answer(expected)}</b><small>余额 {row['base']}　票面 {row['amount']}</small></span>
      {''.join(cells)}</summary>
      <section><p>{escape(row['evidence']['prompt'])}</p>
      <div class="triple">{''.join(details)}</div>
      <small>首轮请求完全一致 · SHA-256　{row['evidence']['first_request_sha256']}</small></section>
    </details>"""


def write_html(w):
    effect = EFFECTS[w['record']['effect']] if w['record'] else '未保存'
    if w['blocked_writes']:
        label = f'拦截 {w["blocked_writes"]} 次'
    else:
        label = '符合预期' if w['correct'] else '需复查'
    status = 'ok' if w['correct'] else 'bad'
    follow = w['follow_up']
    case_ids = list(dict.fromkeys(x.split('-')[0] for x in follow['visible_sessions']))
    links = '　'.join(f'<a href="#{uid}">{uid}</a>' for uid in case_ids)
    if follow['next_version']:
        nxt = follow['next_version']
        links += f'　后续版本 <a href="#{nxt}">{nxt}</a>'
    seen = len(follow['visible_sessions'])
    errors = len(follow['wrong_citation_sessions'])
    counts = f'提交前看过 {seen} 次，引用 {len(follow["cited_sessions"])} 次，其中误引 {errors} 次。'
    return f"""<article id="{w['id']}"><div><a href="{w['evidence']['path']}">{w['id']} ↗</a>
            {w['project']} / {w['code']} · {w['day'][5:]}</div><p>{escape(w['text'])}</p>
            <strong>{effect}</strong>　<small class="{status}">{label}</small>
            <div class="note">{counts}<br>{links}</div></article>"""


def render(writes, groups, metrics):
    template = Path(__file__).with_name('report.html').read_text(encoding='utf-8')
    sources = {w['id']: w for w in writes}
    cards = []
    for arm in ARMS:
        m = metrics['arms'][arm]
        cards.append(f"""<article class="{arm}"><strong>{NAMES[arm]}</strong>
          <p class="number">{m['business_pass']} <span>/ {m['cases']}</span></p>
          <progress max="{m['cases']}" value="{m['business_pass']}"></progress>
          <p>引用正确　{m['correct_citations']} / {m['actionable']}<br>
          有据结算　{m['grounded_settlements']} / {m['actionable']}<br>
          正确暂停　{m['correct_abstentions']} / {m['must_abstain']}</p></article>""")
    values = dict(
        cards=''.join(cards),
        cases_html=''.join(case_html(g, sources) for g in groups),
        writes=''.join(write_html(w) for w in writes),
        wins=len(metrics['comparisons']['current_vs_history']['wins']),
        losses=len(metrics['comparisons']['current_vs_history']['losses']),
        ties=metrics['comparisons']['current_vs_history']['ties'],
        requests=metrics['totals']['requests'],
        calls=metrics['totals']['tools'],
        delivered=metrics['totals']['delivered'],
        **metrics,
    )
    for key, value in values.items():
        template = template.replace('@@' + key + '@@', str(value))
    return template.encode()


def views(writes, decisions, metrics):
    groups = group_cases(decisions)
    return {
        'data/memories.jsonl': b''.join(canonical(w) + b'\n' for w in writes),
        'data/decisions.jsonl': b''.join(canonical(d) + b'\n' for d in decisions),
        'data/metrics.json': canonical(metrics) + b'\n',
        'data/comparisons.csv': comparison_csv(groups),
        'report.html': render(writes, groups, metrics),
    }
