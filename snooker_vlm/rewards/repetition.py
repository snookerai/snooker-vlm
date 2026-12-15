"""N-gram repetition penalty applied to the reasoning trace.

Copied unchanged from the XPoints reward helpers so that historical rewards
reproduce exactly. jieba is optional and only matters for Chinese text.
"""
from __future__ import annotations

try:
    import jieba
except Exception:  # pragma: no cover
    jieba = None


def zipngram(text: str, ngram_size: int):
    words = text.lower().split()
    return zip(*[words[i:] for i in range(ngram_size)], strict=False)


def zipngram_chinese_word(text: str, ngram_size: int):
    if jieba is None:
        words = list(text.strip())
    else:
        words = jieba.lcut(text.strip())
    return ["".join(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)]


def detect_language(text, threshold=0.3):
    chinese_count = 0
    english_count = 0

    for char in text:
        if "\u4e00" <= char <= "\u9fff":
            chinese_count += 1
        elif "a" <= char.lower() <= "z":
            english_count += 1

    total_valid = chinese_count + english_count
    if total_valid == 0:
        return "english"

    chinese_ratio = chinese_count / total_valid
    return "chinese" if chinese_ratio > threshold else "english"


def calculate_repetition_penalty(generation, ngram_size: int = 9, max_penalty: float = -3, token_level=False) -> float:
    if max_penalty > 0:
        raise ValueError(f"max_penalty {max_penalty} should not be positive!")

    if max_penalty == 0:
        return 0

    ngrams = set()
    total = 0
    if not token_level:
        if detect_language(generation) == "chinese":
            for ng in zipngram_chinese_word(generation, ngram_size):
                ngrams.add(ng)
                total += 1
        else:
            for ng in zipngram(generation, ngram_size):
                ngrams.add(ng)
                total += 1
        if total == 0:
            return 0
    else:
        for i in range(len(generation)):
            ng = tuple(generation[i : i + ngram_size])
            ngrams.add(ng)
            total += 1
    scaling = 1 - len(ngrams) / total
    return scaling * max_penalty
