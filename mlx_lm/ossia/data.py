# Copyright © 2026 midopa-dept

"""Chat-template-safe tokenization and JSONL helpers (no duplicate BOS)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from .logprobs import PreferencePair, TokenizedSequence


def _extract_token_ids(encoded: Any, tokenizer: Any) -> list[int]:
    """Normalize ``apply_chat_template`` output across tokenizer backends."""
    if isinstance(encoded, str):
        return list(tokenizer.encode(encoded, add_special_tokens=False))
    if isinstance(encoded, Mapping):
        ids = encoded.get("input_ids")
        if ids is None:
            raise ValueError("Tokenizer output mapping does not contain 'input_ids'.")
        return [int(t) for t in ids]
    if hasattr(encoded, "input_ids"):
        return [int(t) for t in encoded.input_ids]
    return [int(t) for t in encoded]


def _get_default_eos_id(tokenizer: Any) -> Optional[int]:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        return eos_id
    eos_ids = getattr(tokenizer, "eos_token_ids", None)
    if eos_ids:
        return int(sorted(eos_ids)[0])
    return None


def _get_eos_id_set(tokenizer: Any) -> set[int]:
    eos_ids = getattr(tokenizer, "eos_token_ids", None)
    if eos_ids:
        return {int(t) for t in eos_ids}
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        return {eos_id}
    return set()


def encode_prompt(
    tokenizer: Any,
    prompt: str | list[dict[str, str]],
    *,
    system_prompt: Optional[str] = None,
    use_chat_template: bool = True,
) -> list[int]:
    """Encode a prompt or chat messages without introducing duplicate BOS tokens.

    When ``use_chat_template=True`` and the tokenizer defines a ``chat_template``,
    calls ``tokenizer.apply_chat_template(..., add_generation_prompt=True)``
    directly. If the backend returns a string, re-encodes strictly with
    ``add_special_tokens=False``.
    """
    has_template = bool(getattr(tokenizer, "chat_template", None))
    if use_chat_template and has_template:
        if isinstance(prompt, str):
            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
        else:
            messages = list(prompt)
            if system_prompt and (not messages or messages[0].get("role") != "system"):
                messages.insert(0, {"role": "system", "content": system_prompt})
        encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        return _extract_token_ids(encoded, tokenizer)

    if isinstance(prompt, list):
        text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in prompt
        )
    else:
        text = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
    return [int(t) for t in tokenizer.encode(text)]


def _encode_response_ids(
    tokenizer: Any,
    response: str,
    *,
    append_eos: bool = True,
) -> list[int]:
    response_ids = [
        int(t) for t in tokenizer.encode(response, add_special_tokens=False)
    ]
    eos_set = _get_eos_id_set(tokenizer)
    default_eos = _get_default_eos_id(tokenizer)
    if (
        append_eos
        and default_eos is not None
        and (not response_ids or response_ids[-1] not in eos_set)
    ):
        response_ids.append(default_eos)
    return response_ids


def _truncate_prompt_and_responses(
    prompt_ids: list[int],
    responses: list[list[int]],
    max_seq_len: Optional[int],
) -> tuple[list[int], list[list[int]]]:
    """Truncate a shared prompt and one or more responses consistently.

    All responses paired with the same prompt receive the exact same truncated
    ``shared_prompt_ids`` prefix while preserving at least 1 response token
    whenever a response is non-empty.
    """
    if max_seq_len is None:
        return list(prompt_ids), [list(r) for r in responses]
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")

    if len(prompt_ids) >= max_seq_len:
        max_resp_len = max((len(r) for r in responses), default=1)
        resp_budget = max(1, min(max_resp_len, max_seq_len // 2))
        keep_prompt = min(len(prompt_ids), max(1, max_seq_len - resp_budget))
        shared_prompt = prompt_ids[-keep_prompt:] if keep_prompt > 0 else []
    else:
        shared_prompt = list(prompt_ids)

    resp_limit = max_seq_len - len(shared_prompt)
    truncated_responses = [r[:resp_limit] for r in responses]
    return shared_prompt, truncated_responses


def encode_prompt_and_response(
    tokenizer: Any,
    prompt: str | list[dict[str, str]],
    response: str,
    *,
    system_prompt: Optional[str] = None,
    use_chat_template: bool = True,
    max_seq_len: Optional[int] = None,
    append_eos: bool = True,
) -> TokenizedSequence:
    """Encode a ``(prompt, response)`` pair with an exact ``prompt_len`` boundary."""
    prompt_ids = encode_prompt(
        tokenizer,
        prompt,
        system_prompt=system_prompt,
        use_chat_template=use_chat_template,
    )
    response_ids = _encode_response_ids(tokenizer, response, append_eos=append_eos)
    shared_prompt, [trunc_resp] = _truncate_prompt_and_responses(
        prompt_ids, [response_ids], max_seq_len=max_seq_len
    )
    return TokenizedSequence(
        tokens=shared_prompt + trunc_resp, prompt_len=len(shared_prompt)
    )


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts."""
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(
                    f"{path}:{line_no}: expected JSON object, got {type(obj).__name__}"
                )
            records.append(obj)
    return records


def build_preference_pairs(
    records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    system_prompt: Optional[str] = None,
    use_chat_template: bool = True,
    max_seq_len: Optional[int] = None,
) -> list[PreferencePair]:
    """Convert preference records (``prompt``/``messages``, ``chosen``, ``rejected``).

    Enforces that ``chosen`` and ``rejected`` always share the exact same prompt
    token prefix even when ``max_seq_len`` triggers truncation.
    """
    pairs: list[PreferencePair] = []
    for idx, rec in enumerate(records):
        prompt = rec.get("messages", rec.get("prompt"))
        if prompt is None:
            raise KeyError(f"Preference record {idx} missing 'prompt' or 'messages'.")
        if "chosen" not in rec or "rejected" not in rec:
            raise KeyError(
                f"Preference record {idx} must contain 'chosen' and 'rejected'."
            )
        rec_sys = rec.get("system", system_prompt)
        prompt_ids = encode_prompt(
            tokenizer,
            prompt,
            system_prompt=rec_sys,
            use_chat_template=use_chat_template,
        )
        chosen_resp = _encode_response_ids(tokenizer, str(rec["chosen"]))
        rejected_resp = _encode_response_ids(tokenizer, str(rec["rejected"]))
        shared_prompt, [trunc_chosen, trunc_rejected] = _truncate_prompt_and_responses(
            prompt_ids,
            [chosen_resp, rejected_resp],
            max_seq_len=max_seq_len,
        )
        prompt_len = len(shared_prompt)
        chosen = TokenizedSequence(
            tokens=shared_prompt + trunc_chosen, prompt_len=prompt_len
        )
        rejected = TokenizedSequence(
            tokens=shared_prompt + trunc_rejected, prompt_len=prompt_len
        )
        pairs.append(
            PreferencePair(
                chosen=chosen,
                rejected=rejected,
                ref_chosen_logp=rec.get("ref_chosen_logp"),
                ref_rejected_logp=rec.get("ref_rejected_logp"),
            )
        )
    return pairs
