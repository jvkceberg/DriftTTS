from __future__ import annotations

from collections.abc import Mapping
from functools import wraps
from inspect import Parameter, signature
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, GetCoreSchemaHandler, JsonValue
from pydantic.fields import FieldInfo
from pydantic_core import CoreSchema, core_schema, to_jsonable_python


class Trackable:
    _init_args: dict[str, JsonValue]

    @property
    def init_args(self) -> Mapping[str, JsonValue]:
        return MappingProxyType(getattr(self, "_init_args", {}))

    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        source_type: type[Trackable],
        handler: GetCoreSchemaHandler,
    ) -> CoreSchema:
        def validate(value: Any) -> Trackable:
            if isinstance(value, dict):
                from .manifest import TrackableSpec

                value = TrackableSpec.model_validate(value).reconstruct()

            if not isinstance(value, cls):
                raise ValueError(
                    f"expected {cls.__qualname__}, not {type(value).__qualname__}"
                )

            return value

        return core_schema.no_info_plain_validator_function(validate)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        __init__ = cls.__dict__.get("__init__")

        if __init__ is None:
            return

        sig = signature(__init__)
        parameters = tuple(sig.parameters.values())

        if not parameters or parameters[0].kind not in (
            Parameter.POSITIONAL_ONLY,
            Parameter.POSITIONAL_OR_KEYWORD,
        ):
            raise TypeError(
                f"{cls.__qualname__}.__init__ must accept an instance argument."
            )

        if any(
            parameter.kind
            in (
                Parameter.POSITIONAL_ONLY,
                Parameter.VAR_POSITIONAL,
                Parameter.VAR_KEYWORD,
            )
            for parameter in parameters[1:]
        ):
            raise TypeError(
                f"{cls.__qualname__}.__init__ must not use positional-only,"
                " *args or **kwargs."
            )

        self_name = parameters[0].name

        @wraps(__init__)
        def wrapped(self: Trackable, *args: Any, **kwargs: Any) -> None:
            bound = sig.bind(self, *args, **kwargs)
            bound.apply_defaults()

            init_args = to_jsonable_python(
                {
                    name: value
                    for name, value in bound.arguments.items()
                    if name != self_name
                },
                fallback=_record_trackable,
            )

            __init__(self, *args, **kwargs)

            self._init_args = init_args

        cls.__init__ = wrapped


def _record_trackable(value: Any) -> dict[str, JsonValue]:
    if isinstance(value, Trackable):
        return {
            "class_path": f"{type(value).__module__}.{type(value).__qualname__}",
            "init_args": dict(value.init_args),
        }

    raise TypeError(f"{type(value).__qualname__} is not recordable.")


class Scope(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs):
        super().__pydantic_init_subclass__(**kwargs)
        for name, field in cls.model_fields.items():
            if not cls._supports(field):
                raise TypeError(
                    "Scope can only have explicit `Trackable` field, "
                    f"not {field} (of {name})"
                )

    @staticmethod
    def _supports(field: FieldInfo) -> bool:
        if (annotation := field.annotation) is None:
            return False

        return isinstance(annotation, type) and issubclass(annotation, Trackable)

    @property
    def entries(self) -> Mapping[str, Trackable]:
        return MappingProxyType(
            {name: getattr(self, name) for name in type(self).model_fields}
        )
