import inspect
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, ImportString, JsonValue
from pydantic.experimental.arguments_schema import generate_arguments_schema
from pydantic_core import SchemaValidator

from .tracking import Scope, Trackable


class TrackableSpec(BaseModel):
    class_path: ImportString
    init_args: dict[str, JsonValue]

    @classmethod
    def of(cls, trackable: Trackable) -> Self:
        return cls(
            class_path=type(trackable),
            init_args=trackable.init_args,
        )

    def reconstruct(self) -> Trackable:
        init = inspect.unwrap(self.class_path.__init__)
        schema = generate_arguments_schema(
            init,
            parameters_callback=lambda index, *_: "skip" if index == 0 else None,
            config=ConfigDict(arbitrary_types_allowed=True),
        )
        args, kwargs = SchemaValidator(schema).validate_python(self.init_args)
        return self.class_path(*args, **kwargs)


class Manifest(BaseModel):
    entries: dict[str, TrackableSpec]

    @classmethod
    def of(cls, scope: Scope) -> Self:
        return cls(
            entries={
                key: TrackableSpec.of(entry) for key, entry in scope.entries.items()
            }
        )

    @classmethod
    def load(cls, source: str | Path) -> Self:
        return cls.model_validate(yaml.safe_load(Path(source).read_text()))

    def save(self, dest: str | Path) -> None:
        Path(dest).write_text(
            yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)
        )

    def reconstruct[S: Scope](
        self,
        scope: type[S],
    ) -> S:
        trackables = {}
        for name, field in scope.model_fields.items():
            if name not in self.entries:
                raise KeyError(f"{scope.__qualname__}.{name} is not in the manifest")
            spec = self.entries[name]
            if not issubclass(spec.class_path, field.annotation):  # ty: ignore[invalid-argument-type]
                raise TypeError(
                    f"{scope.__qualname__}.{name} "
                    f"expects {field.annotation.__qualname__}, "  # ty: ignore[missing-attribute]
                    f"but the manifest has {spec.class_path.__qualname__}"
                )
            trackables[name] = spec.reconstruct()
        return scope(**trackables)
