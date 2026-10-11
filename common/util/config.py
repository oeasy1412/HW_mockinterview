"""配置加载：tomllib（3.11 内置，不需要 tomli）+ pydantic 校验 + repo 根解析。"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError


class ConfigError(ValueError):
    """配置读取/解析失败（路径、TOML 语法、ASCII 断言）。字段级校验错误仍抛 ValidationError。"""


def load_toml(path: str | Path) -> dict:
    """tomllib 读取；FileNotFoundError/TOMLDecodeError 一律包成 ConfigError（带路径上下文）。"""
    p = Path(path)
    try:
        with p.open("rb") as f:
            return tomllib.load(f)
    except FileNotFoundError as e:
        raise ConfigError(f"config file not found: {p}") from e
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"invalid TOML in {p}: {e}") from e


ModelT = TypeVar("ModelT", bound=BaseModel)


def load_model(path: str | Path, model: type[ModelT]) -> ModelT:
    """load_toml + TypeAdapter(model).validate_python；ValidationError 原样抛（字段级报错）。"""
    data = load_toml(path)
    return TypeAdapter(model).validate_python(data)


def deep_merge(base: dict, override: dict) -> dict:
    """递归合并，override 胜出；返回新 dict 不改入参。configs/profiles 叠加用。"""
    out = dict(base)
    for k, v in override.items():
        bv = out.get(k)
        if isinstance(v, dict) and isinstance(bv, dict):
            out[k] = deep_merge(bv, v)
        else:
            out[k] = v
    return out


def repo_root(marker: str = "pyproject.toml") -> Path:
    """从 common/util/config.py 向上找 marker；找不到 → ConfigError。"""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / marker).is_file():
            return parent
    raise ConfigError(f"repo root not found: no {marker!r} above {here}")


def resolve_repo_path(p: str | Path) -> Path:
    """绝对路径原样返回；相对路径锚定 repo_root()。configs 内相对模型路径的唯一解析口径。"""
    path = Path(p)
    if path.is_absolute():
        return path
    return repo_root() / path


def assert_ascii_path(p: str | Path) -> Path:
    """p.as_posix() 含非 ASCII → ConfigError（mediapipe C++ ANSI API 坑）；返回 Path(p)。"""
    path = Path(p)
    posix = path.as_posix()
    try:
        posix.encode("ascii")
    except UnicodeEncodeError as e:
        raise ConfigError(f"path contains non-ASCII characters: {posix}") from e
    return path
