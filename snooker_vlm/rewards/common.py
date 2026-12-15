from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any


def strip_json_code_fence(text: str) -> str:
    """Remove optional Markdown JSON code fences before parsing."""
    return re.sub(r"```json\s*|\s*```", "", text).strip()


def visible_after_thinking(text: str) -> str:
    """Return only the visible answer after the native Qwen ``</think>`` close.

    Mirrors grounder's ``_visible_after_thinking``: with ``enable_thinking`` the
    reasoning is wrapped in ``<think>...</think>`` and may contain draft
    ``<answer>`` blocks or stray JSON. Parsing only the text after the last
    ``</think>`` keeps that reasoning out of scoring. Legacy ``<thinking>`` tags
    do not contain the substring ``</think>``, so this is a no-op for them.
    """
    if not isinstance(text, str):
        return text
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1]
    return text


def extract_tag_payload(text: str, tag: str = "answer") -> str | None:
    """Extract the payload wrapped by a simple XML-style tag such as ``<answer>``."""
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, re.DOTALL | re.IGNORECASE)
    if not match:
        return None
    payload = strip_json_code_fence(match.group(1))
    return payload or None


def parse_tagged_structured_payload(text: str, tag: str = "answer") -> Any | None:
    """Parse tagged JSON-like content, accepting JSON and Python literals."""
    payload = extract_tag_payload(text, tag=tag)
    if payload is None:
        return None
    return parse_structured_payload(payload)


def parse_structured_payload(text: str) -> Any | None:
    """Parse raw JSON-like content, accepting JSON and Python literals."""
    text = strip_json_code_fence(text)
    if not text:
        return None

    try:
        return json.loads(text)
    except Exception:
        try:
            return ast.literal_eval(text)
        except Exception:
            return None


def compute_format_reward(predict_str: str, answer_tag: str = "answer") -> float:
    """Return 1.0 if *predict_str* contains a parseable ``<answer>`` tag, else 0.0."""
    return 1.0 if parse_tagged_structured_payload(predict_str, tag=answer_tag) is not None else 0.0


def extract_thinking_text(predict_str: str, tags: tuple[str, ...] = ("thinking", "think")) -> str | None:
    """Extract reasoning text from custom or Qwen-native thinking tags.

    Qwen chat templates can put the opening ``<think>`` token in the assistant
    prefill. In that case the decoded generation may contain only
    ``reasoning...</think>`` followed by the final answer, so we also accept text
    before a closing ``</think>`` when no explicit opening tag is present.
    """
    for tag in tags:
        match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", predict_str, re.DOTALL | re.IGNORECASE)
        if match is not None:
            return match.group(1).strip()

    if "think" in tags:
        match = re.search(r"^\s*(.*?)\s*</think>", predict_str, re.DOTALL | re.IGNORECASE)
        if match is not None:
            return match.group(1).strip()

    return None


@dataclass(frozen=True)
class ParsedThinkingResponse:
    reasoning_content: str | None
    content: str | None
    thinking_style: str
    reasoning_complete: bool


def parse_thinking_response(predict_str: str, thinking_style: str | None = None) -> ParsedThinkingResponse:
    """Split reasoning and visible content for custom and Qwen-native outputs.

    Qwen3.5 places ``<think>`` in the prompt, so generated native responses
    normally contain only the closing ``</think>`` delimiter.  This mirrors
    vLLM's Qwen3 reasoning parser: with thinking enabled, a missing closing
    delimiter means the entire generation is incomplete reasoning and there is
    no scoreable visible content.

    Legacy custom responses keep the full generation as ``content`` so existing
    Match reward behavior remains unchanged.
    """
    text = predict_str if isinstance(predict_str, str) else str(predict_str or "")
    style = (thinking_style or "").strip().lower().replace("-", "_")
    if style in {"qwen", "qwen3", "qwen3_8", "native", "qwen_native", "qwen_native_matched"}:
        style = "qwen_native"
    elif style in {"custom", "custom_thinking", "legacy_custom"}:
        style = "custom"
    elif style in {"direct", "direct_answer", "no_thinking"}:
        style = "direct"
    elif not style:
        style = "qwen_native" if "</think>" in text or text.lstrip().startswith("<think>") else "custom"
    else:
        raise ValueError(f"unsupported thinking_style: {thinking_style!r}")

    if style == "qwen_native":
        native_text = re.sub(r"^\s*<think>\s*", "", text, count=1, flags=re.IGNORECASE)
        reasoning, separator, content = native_text.partition("</think>")
        reasoning_content = reasoning.strip() or None
        if not separator:
            return ParsedThinkingResponse(reasoning_content, None, style, False)
        return ParsedThinkingResponse(reasoning_content, content.strip() or None, style, True)

    if style == "direct":
        return ParsedThinkingResponse(None, text, style, True)

    match = re.search(r"<thinking>\s*(.*?)\s*</thinking>", text, re.DOTALL | re.IGNORECASE)
    reasoning_content = match.group(1).strip() if match is not None else None
    return ParsedThinkingResponse(reasoning_content or None, text, style, match is not None)


def compute_thinking_reward(
    predict_str: str,
    min_chars: int = 30,
    tags: tuple[str, ...] = ("thinking", "think"),
) -> float:
    """Return 1.0 if reasoning text contains at least *min_chars* chars, else 0.0."""
    thinking_text = extract_thinking_text(predict_str, tags=tags)
    if thinking_text is None:
        return 0.0
    return 1.0 if len(thinking_text) >= min_chars else 0.0


def strip_answer_tag(text: str, tag: str = "answer") -> str:
    """Return *text* with the ``<answer>...</answer>`` block removed."""
    return re.sub(rf"<{tag}>.*?</{tag}>", "", text, flags=re.DOTALL).strip()
