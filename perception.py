from __future__ import annotations

import re

from schema import Observation


KEYWORD_PATTERN = re.compile(r"[\w\u4e00-\u9fff]+")
NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")


def perceive(user_input: str) -> Observation:
    """把原始输入整理为结构化 observation，供后续规划使用。"""

    normalized_input = " ".join(user_input.strip().lower().split())
    keywords = KEYWORD_PATTERN.findall(normalized_input)
    numbers = [float(item) for item in NUMBER_PATTERN.findall(normalized_input)]
    return Observation(
        user_input=user_input,
        normalized_input=normalized_input,
        keywords=keywords,
        numbers=numbers,
    )
