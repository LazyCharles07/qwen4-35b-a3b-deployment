#!/usr/bin/env python3
"""Check the local Qwen4 endpoint: auth, chat, streaming, and tool calling."""

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / "config" / "qwen4.env"


def load_env(path):
    values = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


CFG = load_env(ENV_FILE)
HOST = CFG["HOST"]
PORT = CFG["PORT"]
MODEL = CFG["MODEL_ALIAS"]
TIMEOUT = int(CFG.get("REQUEST_TIMEOUT", "900"))
KEY = next(
    line.strip()
    for line in Path(CFG["API_KEY_FILE"]).read_text().splitlines()
    if line.strip() and not line.lstrip().startswith("#")
)
ROOT_URL = f"http://{HOST}:{PORT}"
BASE_URL = f"{ROOT_URL}/v1"


class CheckFailed(RuntimeError):
    pass


def open_request(path, payload=None, stream=False):
    headers = {"Authorization": f"Bearer {KEY}"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        f"{ROOT_URL}{path}", data=data, headers=headers, method="POST" if data else "GET"
    )
    return urllib.request.urlopen(request, timeout=TIMEOUT)


def read_json(path, payload=None):
    try:
        with open_request(path, payload) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        body = error.read().decode(errors="replace")
        raise CheckFailed(f"HTTP {error.code} from {path}: {body[:500]}") from error


def chat(messages, max_tokens=64, tools=None, stream=False):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
    }
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    return payload


def check_auth():
    try:
        with urllib.request.urlopen(f"{ROOT_URL}/v1/models", timeout=10):
            pass
    except urllib.error.HTTPError as error:
        if error.code != 401:
            raise CheckFailed(f"unauthenticated request returned HTTP {error.code}, expected 401") from error
        print("PASS auth: requests without a key are rejected with HTTP 401")
        return
    except urllib.error.URLError as error:
        raise CheckFailed(f"could not reach endpoint: {error}") from error
    raise CheckFailed("endpoint accepted a request without an API key")


def wait_health():
    deadline = time.time() + 300
    while time.time() < deadline:
        try:
            with open_request("/health") as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(5)
    raise CheckFailed("service did not become healthy within 300s")


def check_models():
    data = read_json("/v1/models")
    ids = [item.get("id") for item in data.get("data", [])]
    if MODEL not in ids:
        raise CheckFailed(f"model {MODEL!r} not listed; got {ids}")
    print(f"PASS models: {ids}")


def check_plain_chat():
    started = time.monotonic()
    data = read_json(
        "/v1/chat/completions",
        chat(
            [{"role": "user", "content": "Reply with exactly one word: pong"}],
            max_tokens=32,
        ),
    )
    elapsed = time.monotonic() - started
    message = data["choices"][0]["message"]
    text = (message.get("content") or "").strip()
    if "pong" not in text.lower():
        raise CheckFailed(f"unexpected chat reply: {text!r}")
    usage = data.get("usage", {})
    print(
        f"PASS chat: {text!r} in {elapsed:.1f}s "
        f"(prompt {usage.get('prompt_tokens')}, completion {usage.get('completion_tokens')} tokens)"
    )


def check_streaming():
    payload = chat(
        [{"role": "user", "content": "Reply with exactly one word: pong"}],
        max_tokens=32,
        stream=True,
    )
    chunks = 0
    text = []
    finished = False
    started = time.monotonic()
    try:
        with open_request("/v1/chat/completions", payload) as response:
            for raw in response:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    finished = True
                    continue
                if not data:
                    continue
                event = json.loads(data)
                if "error" in event:
                    raise CheckFailed(f"stream error: {event['error']}")
                delta = event["choices"][0].get("delta", {})
                content = delta.get("content")
                if content:
                    chunks += 1
                    text.append(content)
                if event["choices"][0].get("finish_reason"):
                    finished = True
    except urllib.error.HTTPError as error:
        body = error.read().decode(errors="replace")
        raise CheckFailed(f"stream HTTP {error.code}: {body[:500]}") from error

    full_text = "".join(text)
    if not finished or chunks == 0 or "pong" not in full_text.lower():
        raise CheckFailed(f"stream incomplete (finished={finished}, chunks={chunks}, text={full_text!r})")
    print(f"PASS stream: {chunks} content chunks, {full_text!r} in {time.monotonic() - started:.1f}s")


def check_tool_call():
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }]
    messages = [{
        "role": "user",
        "content": "Call get_weather for Paris. Do not answer directly; use the tool.",
    }]
    started = time.monotonic()
    data = read_json(
        "/v1/chat/completions",
        chat(messages, max_tokens=256, tools=tools),
    )
    message = data["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        raise CheckFailed(
            f"no tool_calls in reply; content={message.get('content')!r} "
            f"reasoning={message.get('reasoning_content')!r}"
        )
    call = calls[0]
    function = call.get("function", {})
    name = function.get("name")
    arguments = function.get("arguments")
    if name != "get_weather":
        raise CheckFailed(f"wrong tool name: {name!r}")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as error:
            raise CheckFailed(f"tool arguments are not valid JSON: {arguments!r}") from error
    if not isinstance(arguments, dict) or not isinstance(arguments.get("city"), str):
        raise CheckFailed(f"unexpected tool arguments: {arguments!r}")
    print(f"PASS tool_call: {name}({arguments}) in {time.monotonic() - started:.1f}s")

    call_id = call.get("id") or "call_0"
    followup = messages + [
        {
            "role": "assistant",
            "content": message.get("content") or "",
            "tool_calls": [call],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": json.dumps({"city": arguments["city"], "temperature_c": 12, "condition": "cloudy"}),
        },
    ]
    result = read_json(
        "/v1/chat/completions",
        chat(followup, max_tokens=128),
    )
    reply = (result["choices"][0]["message"].get("content") or "").strip()
    if not reply:
        raise CheckFailed("empty reply after tool result")
    print(f"PASS tool_result turn: {reply[:120]!r}")


def main():
    checks = (
        ("health", wait_health),
        ("auth", check_auth),
        ("models", check_models),
        ("chat", check_plain_chat),
        ("streaming", check_streaming),
        ("tool calling", check_tool_call),
    )
    for label, check in checks:
        try:
            check()
        except CheckFailed as error:
            print(f"FAIL {label}: {error}", file=sys.stderr)
            return 1
        except Exception as error:
            print(f"FAIL {label}: {type(error).__name__}: {error}", file=sys.stderr)
            return 1
    print(f"All checks passed: {BASE_URL} (model {MODEL})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
