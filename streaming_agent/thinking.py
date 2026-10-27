"""Optional reasoning inside the JSON response, separate from executable actions."""
import copy

from .agent_protocol import ContractError


PROMPT = """When analysis is useful, write thinking as the FIRST JSON field, before speech/tasks/tools.
Use a string to consider the current task, relevant evidence, temporal constraints, whether
to read earlier records, and the validity of the actions you will output. Keep it focused.
Omit thinking or use an empty string when no analysis is needed. The entire response is ONE
JSON object: no <think> tags, prose outside JSON or Markdown. thinking is internal analysis,
not user-facing speech, a task note, an observed event or an executable tool request.
Only the other schema fields perform actions; their existing requirements still apply.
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
