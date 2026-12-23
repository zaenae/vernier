import json

JSON = 'Reply with one JSON object that follows the schema. No code fence and no other text.'
LINES = ('Reply with one line per value, written as path = value, for example items[0].name = Anna. '
         'Use the field names of the schema. Write null for a missing value. No JSON and no other text.')
REASON = ('First explain in at most three short sentences where the values are in the text. Then reply with one JSON '
          'object that follows the schema.')


def fields(schema, path=""):
    if "properties" in schema:
        for k, s in schema["properties"].items():
            yield from fields(s, f"{path}.{k}" if path else k)
    elif "items" in schema:
        yield from fields(schema["items"], path + "[]")
    else:
        yield path, schema.get("description", "")


def prompt(doc, arm):
    """Chat prompt as text. prompted, masked and masked_indent share one, so only the mask differs."""
    head = f"Text:\n{doc['text']}\n\nTask: {doc['question']}\n\n"
    if arm == "masked_bare":
        names = "\n".join(f"- {p}: {d}" if d else f"- {p}" for p, d in fields(doc["schema"]))
        body = head + f"Fields:\n{names}\n\nGive the value of every field."
    else:
        ask = {"lines": LINES, "reason": REASON}.get(arm, JSON)
        body = head + f"JSON schema:\n{json.dumps(doc['schema'], ensure_ascii=False)}\n\n{ask}"
    return ("<|im_start|>system\nYou extract information from text.<|im_end|>\n"
            f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n")
