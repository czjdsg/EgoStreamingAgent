"""Compatibility entry point for structural choice-task validation."""


def validate_choice_registration(operation, source_text=None):
    """Use the public schema without comparing or rewriting trusted source text.

    Live binding already validates that schema once. This entry point remains
    available to dataset adapters that validate a standalone choice declaration.
    """
    if operation.get('mode') != 'choice':
        return
    from .agent_protocol import validate

    validate({'tasks': [{'op': 'add', **operation}]})
