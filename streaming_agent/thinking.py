"""Optional reasoning inside the JSON response, separate from executable actions."""
import copy

from .agent_protocol import ContractError


PROMPT = """Optional thinking: put a brief internal analysis string FIRST inside the JSON object.
Check the task, evidence and proposed actions; omit when unnecessary. No <think> tags or text
outside JSON. thinking is neither spoken nor executed; all action requirements still apply.
"""


def output_schema(schema):
    result = copy.deepcopy(schema)
    result['properties'] = {
        'thinking': {'type': 'string', 'description':
                     'Internal analysis before the formal actions; write this field first. Never spoken or executed.'},
        **result['properties'],
    }
    return result


def actions(value):
    """Validate the reasoning field, then leave normal action validation unchanged."""
    if not isinstance(value, dict):
        raise ContractError('Foreground output must be a JSON object', value,
                            [{'path': 'output', 'code': 'type', 'message': 'Expected one JSON object.'}])
    if 'thinking' not in value:
        return value
    if not isinstance(value['thinking'], str):
        issue = {'path': 'thinking', 'code': 'type',
                 'message': 'When supplied, thinking must be a JSON string before the action fields.',
                 'hint': 'Use thinking:"..." or omit it; preserve all valid formal fields. No XML tags.'}
        raise ContractError('Invalid JSON contract: thinking must be a string', value, [issue])
    result = dict(value)
    result.pop('thinking')
    return result
