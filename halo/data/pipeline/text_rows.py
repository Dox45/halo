"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from collections.abc import Callable
from typing import Any

from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


# Rows one batched text map hands the tokenizer in one call: the call's fixed cost is paid once per batch rather
# than once per document, and datasets writes one Arrow block per batch. Measured on the pinned FineWeb-Edu sample
# through scripts/benchmarks/reference/preparation.py: 1,000 rows (about a million tokens) beat 250 and 4,000.
TEXT_TOKENIZE_BATCH_ROWS = 1000


def _close_text_ids(ids: list[int], cap: int | None, add_eos: bool, eos_id: int | None) -> list[int]:
    """One document's ids with the bake's cap and its trailing EOS, the tail both text maps share. The cap reserves
    the last slot for EOS, so an at/over-max_length document keeps its EOS."""
    if cap is not None and len(ids) > cap:
        ids = ids[:cap]
    return ids + [eos_id] if add_eos else ids


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    need_attention_mask: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it). ``need_attention_mask=False`` is for a bake that packs next and drops the mask."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = _close_text_ids(
            tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"], cap, add_eos, eos_id
        )
        if not need_attention_mask:
            return {"input_ids": ids}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    need_attention_mask: bool = True,
) -> Callable[[dict[str, list]], dict[str, list]]:
    """Batched twin of :func:`build_text_row_processor`: one tokenizer call per batch of documents, and per row the
    same ids, EOS, cap and typed rejection row. Only the number of calls changes, not what a row holds: a fast
    tokenizer spends most of a one-document call in the wrapper around its encoder."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None

    def process_batch(batch: dict[str, list]) -> dict[str, list]:
        texts = batch[text_field]
        # A blank or non-string document is rejected below as the row map rejects it; encoding "" keeps its place.
        encoded = tokenizer(
            [text if isinstance(text, str) and text else "" for text in texts],
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
        columns: dict[str, list] = {"input_ids": []}
        if need_attention_mask:
            columns["attention_mask"] = []
        for text, ids in zip(texts, encoded, strict=True):
            if not isinstance(text, str) or not text:
                columns["input_ids"].append([0])
                if need_attention_mask:
                    columns["attention_mask"].append([0])
                continue
            ids = _close_text_ids(ids, cap, add_eos, eos_id)
            columns["input_ids"].append(ids)
            if need_attention_mask:
                columns["attention_mask"].append([1] * len(ids))
        return columns

    return process_batch


def build_text_map(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    need_attention_mask: bool = True,
) -> tuple[Callable[[Any], dict[str, Any]], dict[str, Any]]:
    """The bake's text map and its ``datasets.map`` arguments: batches of :data:`TEXT_TOKENIZE_BATCH_ROWS` when the
    tokenizer can encode a list of documents, else the one-row map for a tokenizer without a fast backend."""
    batches = getattr(tokenizer, "backend_tokenizer", None) is not None
    build = build_text_batch_processor if batches else build_text_row_processor
    map_fn = build(
        tokenizer,
        max_length,
        text_field=text_field,
        append_eos=append_eos,
        truncate=truncate,
        need_attention_mask=need_attention_mask,
    )
    return map_fn, ({"batched": True, "batch_size": TEXT_TOKENIZE_BATCH_ROWS} if batches else {})
