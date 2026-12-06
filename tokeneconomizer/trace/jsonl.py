"""Reading a JSONL log line by line, skipping what does not parse."""
import json
import os


def expand_user(path, env=None):
    """Expand leading `~` using `env` when an explicit environment dict is provided."""
    text = str(path or "")
    if not text:
        return ""
    if env is None:
        return os.path.expanduser(text)
    if text == "~" or text.startswith("~/") or text.startswith("~\\"):
        home = (env.get("HOME") if os.name != "nt" else env.get("USERPROFILE") or env.get("HOME"))
        if home:
            return home if text == "~" else os.path.join(home, text[2:].lstrip("/\\"))
    return os.path.expanduser(text)


def lines(path):
    """Non-empty, stripped lines of a text file; nothing when it cannot be read."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield line
    except OSError:
        return


def records(path):
    """Each line of a JSONL file that parses to a JSON object."""
    for line in lines(path):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict):
            yield ev
