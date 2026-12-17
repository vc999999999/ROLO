"""Run Pi with either frozen read-only documents or the production Docker workspace."""

from ..capture import Capture
from ..checks import check_session, require
from ..production.audit import events
from ..production.judge import grade
from ..production.session import decode_files, files_at, run as run_workspace
from ..storage import Evidence, canonical, read, write

READ = dict(
    name='read',
    description='Read a named document. You may read it again if necessary.',
    parameters=dict(
        type='object', properties={'path': {'type': 'string'}}, required=['path'], additionalProperties=False
    ),
)


class Documents:
    """Only the supplied strings can be read. Never resolve a model-supplied host path."""

    def __init__(self, store, documents):
        self.store = store
        self.documents = documents
        self.initial = store.put(documents)

    def call(self, call_id, name, args):
        require(name == 'read', 'unexpected tool')
        text = self.documents.get(args.get('path'))
        missing = text is None
        if missing:
            text = 'Document unavailable.'
        return dict(
            call_id=call_id,
            name=name,
            args=args,
            exit_code=int(missing),
            before=self.initial,
            after=self.initial,
            tool_result_ref=self.store.put(text),
        ), text


def document_system(task):
    if 'entrypoint' in task:
        discovery = 'Start with ' + task['entrypoint'] + '. Follow references by reading the named document.'
    else:
        discovery = 'Available document names: ' + ', '.join(task['documents'])
    return (
        'Use the read tool to find evidence for the question. Read one document per turn. '
        'If a result is missing you may read it again. When ready, reply with only the exact answer. '
        + discovery
    )


def run_case(folder, task, model, limits, image):
    if 'documents' not in task:
        run_workspace(folder, task, model, image, {}, task.get('seed', 0), baseline=True, limits=limits)
        return
    folder.mkdir(parents=True, exist_ok=False)
    store = Evidence(folder)
    system = document_system(task)
    write(folder / 'context.json', dict(system=system, tools=[READ], limits=limits, model=model.name))
    write(folder / 'task.json', task)
    box = Documents(store, task['documents'])
    agent = Capture(store, folder, box, model, '', system=system, tools=[READ], limits=limits)
    requests, calls = agent.run(task)
    write(
        folder / 'result.json',
        dict(
            task_id=task['task_id'],
            final=box.initial,
            requests=len(requests),
            tools=len(calls),
            finish=requests[-1]['finish_reason'],
        ),
    )


def inspect_case(folder, task, model_id, limits, image, *, regrade):
    """Reconcile original Pi events with physical inputs and separately grade the outcome."""
    store = Evidence(folder)
    context, result = read(folder / 'context.json'), read(folder / 'result.json')
    documents = task.get('documents')
    require(task == read(folder / 'task.json') and result['task_id'] == task['task_id'], 'task changed')
    require(context['model'] == model_id, 'model changed')
    if documents is not None:
        require(context['system'] == document_system(task) and context['tools'] == [READ], 'document setup')
    else:
        require(context['image'] == image and result['baseline'], 'workspace setup')
        limits = dict(limits, routing_tools=[])
    require(context['limits'] == limits, 'limits changed')
    _, _, requests, calls = check_session(
        store,
        folder.name,
        context['system'],
        task['prompt'],
        context['tools'],
        limits,
        tool_source='sandbox',
        directory=folder,
        final_snapshot=result['final'],
        observation_mask=limits.get('observation_mask'),
    )
    require(
        result['requests'] == len(requests) <= limits['max_turns']
        and result['tools'] == len(calls)
        and result['finish'] == requests[-1]['finish_reason'],
        'attempt length changed',
    )
    reply = requests[-1]['message']['content']
    if documents is not None:
        require(
            read(folder / 'initial.json') == result['final']
            and store.get(result['final']) == canonical(documents),
            'document state changed',
        )
        for call in calls:
            path = call['args']['path']
            require(
                call['name'] == 'read'
                and call['exit_code'] == int(path not in documents)
                and call['before'] == call['after'] == result['final']
                and store.get(call['tool_result_ref']).decode()
                == documents.get(path, 'Document unavailable.'),
                'tool output changed',
            )
        checks = {'exact_answer': reply.strip() == task['answer']}
    else:
        require(
            files_at(store, read(folder / 'initial.json')) == decode_files(task['inputs']), 'initial files'
        )
        if regrade:
            files = files_at(store, result['final'])
            checks, _ = grade(image, task, files, events(store, calls), reply)
            write(folder / 'checks.json', checks)
        else:
            # Offline verification never runs an untrusted grader or generated programs.
            checks = read(folder / 'checks.json')
    require(checks and all(type(v) is bool for v in checks.values()), 'invalid checks')
    return store, requests, calls, checks
