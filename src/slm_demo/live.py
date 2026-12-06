
"""Local-only LM Studio tool router with explicit reasoning control."""

import time
import httpx

from .core import (
    BASE_TOOLS,
    make_messages,
    parse_output,
    validate,
    execute,
)


def run_live(
    question,
    model_id,
    tools=None,
    max_tokens=192,
    thinking=False,
):

    tools = BASE_TOOLS if tools is None else tools

    messages = make_messages({
        "question": question,
        "tools": tools,
    })

    start = time.perf_counter()

    # 1. Local inference with explicit thinking control
    with httpx.Client(
        timeout=120,
        trust_env=False,
    ) as client:

        response = client.post(
            "http://127.0.0.1:1234/api/v1/chat",
            json={
                "model": model_id,
                "system_prompt": messages[0]["content"],
                "input": messages[-1]["content"],
                "temperature": 0,
                "reasoning": "on" if thinking else "off",
                "max_output_tokens": max_tokens,
                "store": False,
                "stream": False,
            },
        )

        response.raise_for_status()
        data = response.json()

    latency = time.perf_counter() - start

    # 2. Verify model identity
    returned_model = data.get("model_instance_id")

    if returned_model != model_id:
        raise RuntimeError(
            f"Model mismatch: requested {model_id}, "
            f"received {returned_model}"
        )

    # 3. Extract final answer
    raw = "".join(
        item.get("content", "")
        for item in data.get("output", [])
        if item.get("type") == "message"
    )

    stats = data.get("stats") or {}

    prompt_tokens = stats.get("input_tokens", 0)
    completion_tokens = stats.get("total_output_tokens", 0)
    reasoning_tokens = stats.get("reasoning_output_tokens")

    if not thinking and reasoning_tokens != 0:
        raise RuntimeError(
            "Could not verify that thinking was disabled."
        )

    # 4. Preserve compatibility with Streamlit
    result = {
        "requested_model": model_id,
        "returned_model": returned_model,
        "thinking": thinking,
        "raw_output": raw,
        "latency_s": latency,
        "max_tokens": max_tokens,
        "tokens_per_second": stats.get("tokens_per_second"),
        "time_to_first_token": stats.get(
            "time_to_first_token_seconds"
        ),
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "completion_tokens_details": {
                "reasoning_tokens": reasoning_tokens,
            },
        },
    }

    # 5. Parse, validate and execute
    try:
        obj = parse_output(raw)

        validate(obj, tools)

        result.update({
            "decision": obj,
            "valid": True,
            "tool_results": execute(obj, tools),
        })

    except ValueError as exc:
        result.update({
            "valid": False,
            "error": str(exc),
            "tool_results": [],
        })

    return result
