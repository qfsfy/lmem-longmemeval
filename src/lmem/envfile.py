"""Read LMem's simple KEY=value .env format without requiring installed extras."""
from __future__ import annotations

import logging
from pathlib import Path
import re


def read_env_file(path: Path) -> dict[str, str]:
    try:
        contents = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError) as exc:
        logging.getLogger(__name__).warning("忽略不可读取的环境配置 %s（%s）", path, type(exc).__name__)
        return {}
    result = {}
    for number, line in enumerate(contents.splitlines(), 1):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = (field.strip() for field in line.split("=", 1))
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or "\0" in value:
                logging.getLogger(__name__).warning("忽略环境配置 %s 第 %s 行：格式无效", path, number)
                continue
            result.setdefault(key, value)
    return result
