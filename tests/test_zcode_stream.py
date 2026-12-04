import json

from pretrainbench import zcode_stream


def stream(kind, delta, message="m1", **more):
    return json.dumps({"type": "model.streaming", "seq": 1, "payload": {"assistantMessageId": message, "kind": kind, "delta": delta, **more}})


def test_merge_joins_pieces_of_the_same_text():
    lines = [
        '{"type": "turn.started", "payload": {}}\n',
        stream("reasoning_start", ""), stream("reasoning_delta", "Let "), stream("reasoning_delta", "me "), stream("reasoning_delta", "think."),
        stream("reasoning_end", ""),
        stream("tool_input_delta", '{"a"', toolCallId="c1"), stream("tool_input_delta", ": 1}", toolCallId="c1"),
        stream("tool_input_delta", "{}", toolCallId="c2"),
        stream("text_delta", "Done", message="m2"), "not json at all",
        stream("text_delta", "x" * 5000), stream("text_delta", "y" * 5000), stream("text_delta", "z"),
        '{"type": "result", "response": "Done"}',
    ]
    out = []
    zcode_stream.merge(lines, out.append)
    assert all(line.endswith("\n") for line in out)
    assert out[0] == lines[0] and out[-1] == lines[-1] + "\n" and "not json at all\n" in out  # the rest passes through as it is
    events = [json.loads(line) for line in out if line.startswith("{")]
    merged = [(e["payload"]["kind"], e["payload"]["delta"], e["payload"]["mergedEvents"]) for e in events if "mergedEvents" in e.get("payload", {})]
    assert merged == [
        ("reasoning_delta", "Let me think.", 3),
        ("tool_input_delta", '{"a": 1}', 2), ("tool_input_delta", "{}", 1),  # another tool call is another text
        ("text_delta", "Done", 1),
        ("text_delta", "x" * 5000 + "y" * 5000, 2), ("text_delta", "z", 1),  # a long text goes out in pieces
    ]
