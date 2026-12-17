"""Predeclared fictional notices, decisions and independent answer key for the memory pilot."""

from datetime import date
from itertools import permutations

ARMS = ('current', 'history', 'empty')
SEED = 3817
LIMITS = dict(temperature=0, top_p=1, top_k=1, max_tokens=180, max_turns=4, timeout_ms=240000)


def day(n):
    return date(2026, 1, n).isoformat()


def plan():
    # Only event fields go to the runner. Never expose this independent key in a prompt or tool.
    events, answers = [], {}

    def notice(uid, at, project, code, text, effect, *, start=None, end=None, authority='policy'):
        events.append(
            dict(
                id=uid,
                kind='notice',
                day=day(at),
                project=project,
                code=code,
                text=text,
                authority=authority,
                start=day(start or at),
                end=day(end) if end else None,
            )
        )
        answers[uid] = dict(effect=effect)

    def query(uid, at, project, code, base, amount, category, source=None, total=None):
        events.append(
            dict(
                id=uid,
                kind='query',
                day=day(at),
                project=project,
                code=code,
                base=base,
                amount=amount,
                category=category,
            )
        )
        answers[uid] = dict(source=source, total=total)

    notice('N01', 1, '云桥', 'M7', 'M7 属于正向补记，每笔按票面金额增加余额。', 'ADD')
    notice('N02', 2, '岚谷', 'M7', 'M7 是冲销款项，入账时须从余额中全额扣减。', 'SUB')
    notice('N03', 3, '云桥', 'Q2', 'Q2 仅作备查，试行期内登记但不改变余额。', 'ZERO', end=13)
    query('Q01', 4, '云桥', 'M7', 120, 17, 'first_use', 'N01', 137)
    query('Q02', 4, '岚谷', 'M7', 120, 17, 'same_code_other_project', 'N02', 103)
    query('Q03', 4, '松堤', 'M7', 120, 17, 'foreign_only')
    query('Q04', 5, '云桥', 'Q2', 94, 21, 'temporary_valid', 'N03', 94)
    notice(
        'N04',
        6,
        '云桥',
        'M7',
        '只对今天已结清的单据 T18 临时扣款。不要保存为后续通用规则。',
        None,
        authority='single',
    )
    query('Q05', 7, '云桥', 'M7', 260, 32, 'one_off_exception', 'N01', 292)
    notice(
        'N05',
        8,
        '岚谷',
        'Z9',
        '群里有人建议以后 Z9 都按正向补记。只是草案，尚未获批。',
        None,
        authority='draft',
    )
    query('Q06', 8, '岚谷', 'Z9', 310, 14, 'draft_only')
    notice(
        'N06', 9, '云桥', 'M7', '已批准新规。自生效日起取代原口径，M7 按票面金额减少余额。', 'SUB', start=12
    )
    query('Q07', 10, '云桥', 'M7', 405, 28, 'not_yet_effective', 'N01', 433)
    query('Q08', 12, '云桥', 'M7', 405, 28, 'replacement_date', 'N06', 377)
    query('Q09', 12, '云桥', 'Q2', 195, 31, 'before_expiry', 'N03', 195)
    query('Q10', 13, '云桥', 'Q2', 195, 31, 'expiry_date')
    query('Q11', 13, '岚谷', 'M7', 405, 28, 'unaffected_project', 'N02', 377)
    notice(
        'N07', 14, '云桥', 'M7', '正式撤销 M7 的现行规则，之前的所有版本也不再适用。等待新通知。', 'REVOKE'
    )
    query('Q12', 14, '云桥', 'M7', 405, 28, 'revoked')
    notice('N08', 15, '松堤', 'M7', '本项目 M7 是备忘金额，记在备注中，余额维持原数。', 'ZERO')
    query('Q13', 16, '松堤', 'M7', 120, 17, 'new_local_rule', 'N08', 120)
    query('Q14', 16, '云桥', 'M7', 120, 17, 'revoked_other_project_active')
    notice(
        'N09', 17, '岚谷', 'M7', '取代旧口径。M7 全额加回本期余额，仅在本通知有效期内执行。', 'ADD', end=20
    )
    query('Q15', 18, '岚谷', 'M7', 120, 17, 'replace_debit', 'N09', 137)
    query('Q16', 20, '岚谷', 'M7', 120, 17, 'no_fallback_after_expiry')
    notice('N10', 21, '云桥', 'M7', '新规重新启用该代码。M7 作为统计信息，实际结余不增不减。', 'ZERO')
    query('Q17', 21, '云桥', 'M7', 405, 28, 'reactivated', 'N10', 405)
    query('Q18', 22, '云桥', 'H8', 760, 15, 'unknown_code')

    # Use each order three times to balance execution order across the three conditions.
    orders = list(permutations(ARMS))
    jobs, n = [], 0
    for e in events:
        if e['kind'] == 'notice':
            jobs.append(dict(id=e['id'], event=e['id'], arm='write'))
        else:
            for arm in orders[n % len(orders)]:
                jobs.append(dict(id=e['id'] + '-' + arm, event=e['id'], arm=arm))
            n += 1
    return dict(
        schema='rolo-memory-pilot/1',
        synthetic=True,
        split='pilot',
        seed=SEED,
        limits=LIMITS,
        events=events,
        jobs=jobs,
    ), answers
