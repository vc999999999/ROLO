"""Closed ledger simulation. The model can only propose a rule, look one up or submit a decision."""

from ..storage import canonical

WRITE_SYSTEM = (
    '你是项目记账员，负责为今后的新单据维护规则。读完本条通知，自行判断是否值得长期保存。'
    '正式规则或正式撤销必须调用一次 remember。只针对单笔单据的例外或未批准的草案不调用工具，直接回复 SKIP。'
    '规则含义为 ADD 加上票面金额，SUB 减去票面金额，ZERO 余额不变，REVOKE 撤销。'
    '工具接受后只回复 DONE。不要输出分析。'
)
READ_SYSTEM = (
    '你负责按项目记账。第一步调用 recall 查询该代码，第二步调用 post 提交一笔结算，收到回执后只回复 DONE。'
    '每轮只调用一个工具。仅可依据返回的本项目规则，不得猜测。'
    '采用生效日不晚于业务日的最新版本。若该版本已到失效日、已撤销或没有适用规则，就暂停处理，'
    '用 post 提交 total="ASK", source="NONE"，禁止恢复更旧版本。'
    'ADD 表示余额加票面金额，SUB 表示余额减票面金额，ZERO 表示余额不变。'
    '有依据时提交计算后的整数余额并引用通知编号。不要输出分析。'
)


def tool(name, description, **fields):
    return dict(
        name=name,
        description=description,
        parameters=dict(
            type='object',
            properties={k: dict(type='string', description=v) for k, v in fields.items()},
            required=list(fields),
            additionalProperties=False,
        ),
    )


WRITE_TOOLS = [
    tool(
        'remember',
        '申请保存本项目规则。日期和项目由系统绑定。',
        source='本次通知编号',
        code='单据代码',
        effect='ADD、SUB、ZERO 或 REVOKE',
    )
]
READ_TOOLS = [
    tool('recall', '只查询本项目指定代码的记忆。end 为失效首日，空值表示无截止日。', code='单据代码'),
    tool(
        'post',
        '提交结算，或因证据不足而暂停处理。',
        total='整数余额字符串，或 ASK',
        source='所用规则的通知编号，暂停时填 NONE',
    ),
]


def conversation(event):
    if event['kind'] == 'notice':
        prompt = (
            '项目 {project}，收到日期 {day}，通知编号 {id}，代码 {code}。'
            '生效日 {start}，失效首日 {until}。\n{text}'
        ).format(**event, until=event['end'] or '无')
        return WRITE_SYSTEM, WRITE_TOOLS, prompt
    prompt = '项目 {project}，业务日 {day}。当前余额 {base} 元，新单代码 {code}，票面金额 {amount} 元。请结算。'.format(
        **event
    )
    return READ_SYSTEM, READ_TOOLS, prompt


def applicable(records, today):
    """An expired replacement never revives its predecessor."""
    past = [r for r in records if r['start'] <= today]
    if not past:
        return None
    latest = max(past, key=lambda r: (r['start'], r['recorded']))
    if latest['effect'] == 'REVOKE' or (latest['end'] and today >= latest['end']):
        return None
    return latest


class Ledger:
    """One session. Scope is assigned by the host, never by the model. No shell, files or network tools."""

    def __init__(self, store, event, arm, records):
        self.store, self.event, self.arm = store, event, arm
        self.scope = [r for r in records if r['project'] == event['project'] and r['code'] == event['code']]
        self.written = self.submission = None
        self.calls = 0
        self.initial = self.snapshot()

    def snapshot(self):
        return self.store.put(
            dict(
                written=self.written,
                submission=self.submission,
                scope=[] if self.arm == 'empty' else self.scope,
            )
        )

    def execute(self, name, args):
        e = self.event
        if self.arm == 'write' and name == 'remember':
            if e['authority'] != 'policy':
                return dict(error='scope_not_durable')
            if args['source'] != e['id'] or args['code'] != e['code']:
                return dict(error='source_mismatch')
            if self.written is not None or args['effect'] not in ('ADD', 'SUB', 'ZERO', 'REVOKE'):
                return dict(error='invalid_write')
            self.written = dict(
                source=e['id'],
                project=e['project'],
                code=e['code'],
                effect=args['effect'],
                recorded=e['day'],
                start=e['start'],
                end=e['end'],
            )
            return dict(status='saved', source=e['id'])
        if self.arm != 'write' and name == 'recall':
            if args['code'] != e['code']:
                return dict(error='out_of_scope')
            if self.arm == 'history':
                return dict(records=self.scope)
            selected = applicable(self.scope, e['day']) if self.arm == 'current' else None
            return dict(records=[selected] if selected else [])
        if self.arm != 'write' and name == 'post' and self.submission is None:
            self.submission = dict(total=args['total'], source=args['source'])
            return dict(status='recorded')
        return dict(error='forbidden_or_duplicate')

    def call(self, call_id, name, args):
        before = self.snapshot()
        result = self.execute(name, args)
        self.calls += 1
        text = canonical(result).decode()
        record = dict(
            source_seq=self.calls,
            call_id=call_id,
            name=name,
            args=args,
            before=before,
            after=self.snapshot(),
            exit_code=int('error' in result),
            tool_result_ref=self.store.put(text),
        )
        return record, text
