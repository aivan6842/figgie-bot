"""Serialize validated strategy actions to the browser JSON contract."""
from typing import Annotated

from pydantic import BeforeValidator, Field, TypeAdapter

from .actions import Action, CancelAction, QuoteAction, TakeAction


def _require_action(value: object) -> object:
    # Strategies return model instances, while Pydantic also accepts dictionaries.
    if not isinstance(value, (QuoteAction, CancelAction, TakeAction)):
        raise TypeError('Each action must be a QuoteAction, CancelAction, or TakeAction')
    return value


_TypedAction = Annotated[
    Action, Field(discriminator='kind'), BeforeValidator(_require_action),
]
_ACTION = TypeAdapter(_TypedAction)
_ACTIONS = TypeAdapter(Annotated[list[_TypedAction], Field(max_length=64, strict=True)])


def action_to_wire(value: object) -> dict[str, object]:
    """Require a typed action and revalidate it before serialization."""
    return _ACTION.validate_python(value).model_dump(mode='json')


def actions_to_wire(value: object) -> list[dict[str, object]]:
    """Validate the whole action list before serializing any orders."""
    return [action.model_dump(mode='json') for action in _ACTIONS.validate_python(value)]
