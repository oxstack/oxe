"""Shared deterministic coding-agent transcript fixture."""


def msg(role, content, **args):
    return dict(role=role, content=content, **args)


def body(n, rows, edit, add):
    split = rows * 55 // 100
    mid = "keep" if edit != 4 else "replace"
    m = [
        msg(
            "system",
            "You are a coding agent. Inspect files, run tests, and explain fixes briefly.",
        ),
        msg(
            "user",
            f"Review module {n}.py and verify the patch.\n"
            + "".join(f"def f_{i}(x): return x + {i % 19}\n" for i in range(split)),
        ),
        msg(
            "assistant",
            "I checked the first part. Please send the remaining functions.",
        ),
        msg(
            "user",
            f"Please {mid} the helper names. Here is the rest.\n"
            + "".join(
                f"def f_{i}(x): return x + {i % 19}\n" for i in range(split, rows)
            ),
        ),
        msg(
            "assistant",
            "",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"cmd":"pytest"}'},
                }
            ],
        ),
        msg("tool", f"{min(edit, 3)} tests failed. Fix f_7.", tool_call_id="call_1"),
    ]
    for i in range(6):
        m.extend(
            [
                msg("assistant", f"Checking function f_{i} and its callers."),
                msg("user", f"Include test case {i} and preserve API compatibility."),
            ]
        )
    if add:
        m.extend(
            [
                msg(
                    "assistant",
                    "",
                    tool_calls=[
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": '{"cmd":"pytest -q"}',
                            },
                        }
                    ],
                ),
                msg("tool", "All tests passed.", tool_call_id="call_2"),
                msg("user", "Give a short summary."),
            ]
        )
    return {
        "model": "agent",
        "messages": m,
        "temperature": 0,
        "max_tokens": 12,
        "stream": True,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "shell",
                    "description": "Run a command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                    },
                },
            }
        ],
    }
