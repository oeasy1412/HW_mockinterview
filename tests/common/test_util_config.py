"""T2 验收：config 三态 / load_model 字段错 / deep_merge 不可变 / resolve / ascii 断言。"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from common.util.config import (
    ConfigError,
    assert_ascii_path,
    deep_merge,
    load_model,
    load_toml,
    repo_root,
    resolve_repo_path,
)


def test_load_toml_ok(tmp_path: Path) -> None:
    p = tmp_path / "a.toml"
    p.write_text('[x]\ny = 1\nz = "s"\n', encoding="utf-8")
    assert load_toml(p) == {"x": {"y": 1, "z": "s"}}


def test_load_toml_missing(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_toml(tmp_path / "nope.toml")


def test_load_toml_bad_syntax(tmp_path: Path) -> None:
    p = tmp_path / "bad.toml"
    p.write_text("[x\nbroken", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_toml(p)


def test_load_model_field_error() -> None:
    class M(BaseModel):
        n: int

    p = Path(repo_root()) / "pyproject.toml"  # 合法 TOML 但字段不符
    with pytest.raises(ValidationError):
        load_model(p, M)


def test_load_model_ok(tmp_path: Path) -> None:
    class M(BaseModel):
        n: int

    p = tmp_path / "m.toml"
    p.write_text("n = 3\n", encoding="utf-8")
    assert load_model(p, M).n == 3


def test_deep_merge_no_mutation() -> None:
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    override = {"a": {"b": 9}, "e": 4}
    merged = deep_merge(base, override)
    assert merged == {"a": {"b": 9, "c": 2}, "d": 3, "e": 4}
    assert base == {"a": {"b": 1, "c": 2}, "d": 3}  # 入参未 mutate
    assert override == {"a": {"b": 9}, "e": 4}


def test_repo_root_found() -> None:
    assert (repo_root() / "pyproject.toml").is_file()


def test_resolve_repo_path_relative_and_absolute() -> None:
    assert resolve_repo_path("models") == repo_root() / "models"
    absolute = Path("D:/mockinterview/models")
    assert resolve_repo_path(absolute) == absolute


def test_assert_ascii_path_rejects_non_ascii() -> None:
    with pytest.raises(ConfigError, match="non-ASCII"):
        assert_ascii_path(r"D:\体系结构\x")


def test_assert_ascii_path_accepts_ascii() -> None:
    assert assert_ascii_path(r"D:\mockinterview\x").as_posix() == "D:/mockinterview/x"
