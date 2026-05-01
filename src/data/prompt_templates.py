"""Prompt templates for T5 and LLaMA recommendation models.

These templates wrap SID token sequences into the format expected by each backbone.
"""

from __future__ import annotations


def format_t5_prompt(history_sids: list[str]) -> str:
    """Format a T5 encoder-decoder prompt for next-item prediction.

    Args:
        history_sids: list of SID strings, e.g.
            ["<SID_0_42><SID_1_128><SID_2_55><SID_3_201>", ...]

    Returns:
        "Given purchase history: <SID...> , <SID...> , ... , predict next item:"
    """
    history_str = " , ".join(history_sids)
    return f"Given purchase history: {history_str} , predict next item:"


def format_llama_prompt(history_sids: list[str]) -> str:
    """Format a LLaMA-3 Instruct chat prompt for next-item prediction.

    Uses the LLaMA-3 special token format with system/user/assistant roles.
    """
    history_str = " , ".join(history_sids)

    system_msg = (
        "You are a recommendation assistant. Given a user's purchase history "
        "represented as semantic IDs, predict the next item the user will "
        "purchase. Output only the semantic ID of the predicted item."
    )

    return (
        f"<|begin_of_text|>"
        f"<|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_msg}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"Purchase history: {history_str}\n"
        f"Predict the next item.<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def format_t5_target(target_sid: str) -> str:
    """Format the decoder target for T5 (raw SID string)."""
    return target_sid


def format_llama_target(target_sid: str) -> str:
    """Format the generation target for LLaMA (SID + end-of-turn)."""
    return f"{target_sid}<|eot_id|>"
