import json
import sys

LIMIT = 8000  # characters of one merged piece of text; a longer stretch goes out in several


def merge(lines, write):
    held = None  # (key, event, pieces, events merged)

    def flush():
        nonlocal held
        if held:
            _, event, pieces, n = held
            event["payload"]["delta"] = "".join(pieces)
            event["payload"]["mergedEvents"] = n
            write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
            held = None

    for line in lines:
        try:
            event = json.loads(line)
            payload = event["payload"]
            delta = event["type"] == "model.streaming" and payload["kind"].endswith("_delta") and isinstance(payload["delta"], str)
        except (ValueError, KeyError, TypeError, AttributeError):
            delta = False
        if not delta:
            flush()
            write(line if line.endswith("\n") else line + "\n")
            continue
        key = (payload.get("assistantMessageId"), payload["kind"], payload.get("toolCallId"))
        if held and held[0] == key and sum(map(len, held[2])) < LIMIT:
            held[2].append(payload["delta"])
            held = (key, held[1], held[2], held[3] + 1)
        else:
            flush()
            held = (key, event, [payload["delta"]], 1)
    flush()


if __name__ == "__main__":
    def out(text):
        sys.stdout.write(text)
        sys.stdout.flush()

    merge(sys.stdin, out)
