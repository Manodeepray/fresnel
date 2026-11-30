"""Port and param specs."""

from __future__ import annotations

import json

import pytest

from fresnel.errors import ParamError, SpecError
from fresnel.graph.ports import ParamSpec, PortSpec, PortType


class TestPortType:
    def test_serializes_as_a_plain_string(self) -> None:
        """The reason `PortType` is a `StrEnum` and not an `Enum`.

        Port types round-trip through `graph.json` and the `GET /nodes` payload.
        A `StrEnum` member is a `str`, so `json.dumps` just works; a plain `Enum`
        would need a custom encoder at every boundary.
        """
        assert json.dumps({"t": PortType.MODEL}) == '{"t": "model"}'
        assert PortType.MODEL == "model"
        assert PortType("model") is PortType.MODEL

    def test_rejects_a_non_port_type(self) -> None:
        with pytest.raises(SpecError):
            PortSpec("model")


class TestPortSpecImmutability:
    def test_is_frozen(self) -> None:
        """Specs live in class-level mappings shared across the process.

        A mutable spec could be edited through one node class and silently
        change another's declaration.
        """
        spec = PortSpec(PortType.MODEL)
        with pytest.raises(Exception):  # noqa: B017 -- FrozenInstanceError
            spec.type = PortType.DATASET  # type: ignore[misc]

    def test_is_hashable(self) -> None:
        assert len({PortSpec(PortType.MODEL), PortSpec(PortType.MODEL)}) == 1


class TestParamSpecDeclaration:
    def test_rejects_unknown_type(self) -> None:
        with pytest.raises(SpecError, match="unknown param type"):
            ParamSpec("tensor")

    def test_required_and_default_are_mutually_exclusive(self) -> None:
        """`required` is a separate field rather than `default is None`.

        A param can legitimately default to `None` -- an optional seed, say --
        so the two cases have to be distinguishable.
        """
        with pytest.raises(SpecError, match="cannot also carry a default"):
            ParamSpec("int", default=5, required=True)

    def test_choice_needs_choices(self) -> None:
        with pytest.raises(SpecError, match="non-empty"):
            ParamSpec("choice")

    def test_choices_only_valid_for_choice(self) -> None:
        with pytest.raises(SpecError, match="only valid for 'choice'"):
            ParamSpec("int", choices=("a", "b"))

    def test_bounds_only_valid_for_numbers(self) -> None:
        with pytest.raises(SpecError, match="only valid for"):
            ParamSpec("str", min=1)

    def test_rejects_inverted_bounds(self) -> None:
        with pytest.raises(SpecError, match="exceeds max"):
            ParamSpec("int", min=10, max=1)

    def test_rejects_a_default_that_violates_its_own_spec(self) -> None:
        with pytest.raises(SpecError, match="invalid default"):
            ParamSpec("int", default=99, max=10)

    def test_rejects_duplicate_choices(self) -> None:
        with pytest.raises(SpecError, match="duplicates"):
            ParamSpec("choice", choices=("a", "a"))


class TestParamSpecCheck:
    def test_accepts_a_valid_value(self) -> None:
        ParamSpec("int", default=4, min=1, max=10).check(7)

    def test_rejects_out_of_range(self) -> None:
        spec = ParamSpec("int", default=4, min=1, max=10)
        with pytest.raises(ParamError, match="above maximum"):
            spec.check(11)
        with pytest.raises(ParamError, match="below minimum"):
            spec.check(0)

    def test_rejects_wrong_type(self) -> None:
        with pytest.raises(ParamError, match="expected int"):
            ParamSpec("int", default=1).check("four")

    def test_rejects_bool_for_an_int_param(self) -> None:
        """`bool` subclasses `int` in Python, which is a real trap here.

        Without an explicit exclusion, `True` passes an `int` param's type check
        and codegen emits `n_layer=True`.
        """
        with pytest.raises(ParamError):
            ParamSpec("int", default=1).check(True)

    def test_int_is_acceptable_for_a_float_param(self) -> None:
        ParamSpec("float", default=1.0).check(3)

    def test_rejects_a_value_outside_choices(self) -> None:
        spec = ParamSpec("choice", default="cpu", choices=("cpu", "cuda"))
        with pytest.raises(ParamError, match="not one of"):
            spec.check("tpu")

    def test_required_param_rejects_none(self) -> None:
        with pytest.raises(ParamError, match="required"):
            ParamSpec("path", required=True).check(None)

    def test_optional_param_accepts_none(self) -> None:
        ParamSpec("str").check(None)


class TestParamSpecResolve:
    def test_falls_back_to_the_default(self) -> None:
        assert ParamSpec("int", default=32).resolve(None) == 32

    def test_prefers_the_given_value(self) -> None:
        assert ParamSpec("int", default=32).resolve(8) == 8

    def test_validates_the_given_value(self) -> None:
        with pytest.raises(ParamError):
            ParamSpec("int", default=32, max=64).resolve(128)
