"""Readable model-facing JSON Schema; execution uses the original full schema."""
import copy
import json
from collections import Counter


_MAPS = {'properties', 'patternProperties', '$defs', 'definitions', 'dependentSchemas'}
_LISTS = {'allOf', 'anyOf', 'oneOf', 'prefixItems'}
_SINGLE = {'items', 'additionalProperties', 'unevaluatedProperties', 'not',
           'if', 'then', 'else', 'contains', 'propertyNames'}
_INTERNAL_STRING_RULES = {'minLength', 'maxLength', 'pattern'}


def _map_schema(value, visit):
    """Visit schemas, preserving property names and literal enum/const/default data."""
    if not isinstance(value, dict):
        return value
    result = dict(value)
    for key, child in value.items():
        if key in _MAPS:
            result[key] = {name: _map_schema(spec, visit) for name, spec in child.items()}
        elif key in _LISTS:
            result[key] = [_map_schema(spec, visit) for spec in child]
        elif key in _SINGLE:
            result[key] = _map_schema(child, visit)
    return visit(result)


def _signature(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def compact_schema(schema):
    """Remove annotations and share repeated definitions without changing validation."""
    clean = _map_schema(copy.deepcopy(schema), lambda node: {
        key: value for key, value in node.items()
        if key not in {'description', 'title', 'examples', 'default', '$comment'}
    })
    counts = Counter()

    def count(node):
        counts[_signature(node)] += 1
        return node

    _map_schema(clean, count)
    candidates = {}
    fields = clean.get('properties', {})
    for op in fields.get('tasks', {}).get('items', {}).get('oneOf', []):
        props = op.get('properties', {})
        for field, name in [('task_id', 'task_id'), ('mode', 'task_mode'),
                            ('options', 'choice_options')]:
            if field in props:
                candidates.setdefault(name, props[field])
        for condition in op.get('allOf', []):
            candidates.setdefault('choice_rule', condition)
    for tool in fields.get('tools', {}).get('items', {}).get('oneOf', []):
        args = tool.get('properties', {}).get('arguments', {})
        if 'time' in args.get('properties', {}):
            candidates.setdefault('time_filter', args['properties']['time'])
    shared = {
        _signature(spec): name for name, spec in candidates.items()
        if counts[_signature(spec)] > 1 and len(_signature(spec)) > 64
    }
    if not shared:
        return clean

    def replace(node):
        name = shared.get(_signature(node))
        return {'$ref': '#/$defs/' + name} if name else node

    result = _map_schema(clean, replace)
    result['$defs'] = {
        name: spec for name, spec in candidates.items()
        if shared.get(_signature(spec)) == name
    }
    return result


def display_schema(schema):
    """Show structure and operational bounds, leaving string guards to validation.

    This is a prompt guide, not an execution schema. Removing length/regex guards
    does not alter native structured decoding or the harness's full validator.
    Keep semantic limits such as three representative frames and 0..1000 boxes.
    """
    shown = _map_schema(copy.deepcopy(schema), lambda node: {
        key: value for key, value in node.items()
        if key not in _INTERNAL_STRING_RULES
    })
    return compact_schema(shown)


def pretty_schema(schema):
    """Format the model's simplified JSON guide with two-space indentation."""
    return json.dumps(display_schema(schema), ensure_ascii=False, indent=2)


def pretty_json_examples(prompt):
    """Expand standalone JSON examples while keeping their values and order intact."""
    lines = []
    for line in prompt.splitlines():
        value = line.strip()
        if value.startswith('{') and value.endswith('}'):
            try:
                line = json.dumps(json.loads(value), ensure_ascii=False, indent=2)
            except ValueError:
                pass
        lines.append(line)
    return '\n'.join(lines)
