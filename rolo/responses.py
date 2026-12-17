"""Map the Pi tool loop to stateless Responses requests. Never put private response items in Pi."""

import json

from .storage import canonical


def request_body(chat, history):
    """History contains the original provider items for this one task, including opaque reasoning."""
    messages = chat["messages"]
    if history:
        results = []
        for message in reversed(messages):
            if message["role"] != "tool":
                break
            results.append(
                dict(
                    type="function_call_output", call_id=message["tool_call_id"], output=message["content"]
                )
            )
        if not results:
            raise ValueError("missing tool output in Responses continuation")
        items = [*history, *reversed(results)]
    else:
        if [m["role"] for m in messages] != ["system", "user"]:
            raise ValueError("nonempty initial history")
        items = [dict(role="developer", content=messages[0]["content"]), messages[1]]
    tools = [dict(t["function"], type="function", strict=False) for t in chat["tools"]]
    return dict(
        model=chat["model"],
        input=items,
        tools=tools,
        parallel_tool_calls=False,
        max_output_tokens=chat.get("max_completion_tokens", chat.get("max_tokens")),
        reasoning=dict(effort="medium"),
        store=False,
        stream=True,
    )


def completed(raw):
    """Only the terminal Responses event commits the answer, even after tool argument deltas."""
    result = None
    for line in raw.splitlines():
        if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
            continue
        event = json.loads(line[5:])
        if result is not None or event["type"] in ("error", "response.failed", "response.incomplete"):
            raise ValueError("failed or conflicting Responses stream")
        if event["type"] == "response.completed":
            result = event["response"]
    if result is None:
        raise ValueError("missing response.completed")
    return result


def to_sse(response, turn):
    """Expose only visible text and function calls to Pi. Save full wire receipts separately."""
    if response.get("status") != "completed" or response.get("error"):
        raise ValueError("incomplete Responses result")
    text, calls = [], []
    for item in response["output"]:
        if item["type"] == "reasoning":
            continue
        if item["type"] == "function_call":
            calls.append(
                dict(
                    index=len(calls),
                    id=item["call_id"],
                    type="function",
                    function=dict(name=item["name"], arguments=item["arguments"]),
                )
            )
        elif item["type"] == "message" and item["role"] == "assistant":
            for block in item["content"]:
                if block["type"] != "output_text":
                    raise ValueError("unsupported response content")
                text.append(block["text"])
        else:
            raise ValueError("unexpected provider output")
    if not (text or calls) or len(calls) > 1:
        raise ValueError("expected a reply or a single tool call")
    usage = response.get("usage")
    if usage:
        usage = {
            k.replace("input_tokens", "prompt_tokens").replace("output_tokens", "completion_tokens"): v
            for k, v in usage.items()
            if k
            in (
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "input_tokens_details",
                "output_tokens_details",
            )
        }

    def chunk(delta, finish=None):
        data = dict(
            id=f"chatcmpl-{turn}",
            model=response.get("model"),
            object="chat.completion.chunk",
            created=response.get("created_at", 0),
            usage=usage if finish else None,
            choices=[dict(index=0, delta=delta, finish_reason=finish)],
        )
        return b"data: " + canonical(data) + b"\n\n"

    stream = chunk(dict(role="assistant", content="".join(text)))
    if calls:
        stream += chunk(dict(tool_calls=calls))
    return stream + chunk({}, "tool_calls" if calls else "stop") + b"data: [DONE]\n\n"
