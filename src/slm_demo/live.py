
"""Local-only LM Studio tool router; no native tools API or network tools."""

import time
import httpx

from openai import OpenAI
from .core import (
    BASE_TOOLS,
    make_messages,
    parse_output,
    validate,
    execute,
)


def run_live(question, model_id, tools=None, max_tokens=1024):

    tools = BASE_TOOLS if tools is None else tools

    start = time.perf_counter()

    # 1. Connect to the local LM Studio API
    with OpenAI(
        base_url="http://127.0.0.1:1234/v1",
        api_key="local",
        timeout=120,
        max_retries=0,
        http_client=httpx.Client(trust_env=False),
    ) as client:

        # 2. Generate model response
        response = client.chat.completions.create(
            model=model_id,
            messages=make_messages({
                "question": question,
                "tools": tools,
            }),
            temperature=0,
            max_tokens=max_tokens,
        )

    # 3. Extract response and inference metadata
    choice = response.choices[0]
    raw = choice.message.content or ""

    result = {
        "raw_output": raw,
        "latency_s": time.perf_counter() - start,
        "finish_reason": choice.finish_reason,
        "max_tokens": max_tokens,
        "usage": (
            response.usage.model_dump()
            if response.usage
            else None
        ),
    }

    # 4. Parse, validate and execute tool decisions
    try:
        obj = parse_output(raw)

        validate(obj, tools)

        result.update({
            "decision": obj,
            "valid": True,
            "tool_results": execute(obj, tools),
        })

    except ValueError as e:
        result.update({
            "valid": False,
            "error": str(e),
            "tool_results": [],
        })

    return result
