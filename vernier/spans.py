import json
from json.decoder import scanstring

DEC = json.JSONDecoder()


def spans(text, i=0, path=""):
    """Yield (path, value, start, end) for every leaf of a JSON document, with positions in the text."""
    i = skip(text, i)
    if text[i] == "{":
        i = skip(text, i + 1)
        while text[i] != "}":
            key, i = scanstring(text, i + 1)
            i = skip(text, skip(text, i) + 1)
            i = yield from spans(text, i, f"{path}.{key}" if path else key)
            i = skip(text, i)
            if text[i] == ",":
                i = skip(text, i + 1)
        return i + 1
    if text[i] == "[":
        i, n = skip(text, i + 1), 0
        while text[i] != "]":
            i = yield from spans(text, i, f"{path}[{n}]")
            n += 1
            i = skip(text, i)
            if text[i] == ",":
                i = skip(text, i + 1)
        return i + 1
    value, end = DEC.raw_decode(text, i)
    yield path, value, i, end
    return end


def skip(text, i):
    while text[i] in " \n\r\t":
        i += 1
    return i
