import re
import unicodedata

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_MULTISPACE = re.compile(r"[ \t]+")
_MULTINEWLINE = re.compile(r"\n{3,}")
_LINE_TRAILING_WS = re.compile(r"[ \t]+\n")
_HYPHEN_LINEBREAK = re.compile(r"(\w)-\n(\w)")


def clean_text(raw_text: str) -> str:
    """
    Normalise PDF-extracted text:
    - Unicode NFKC normalisation
    - strip control characters
    - de-hyphenate words split across line breaks
    - collapse runs of spaces and blank lines
    - trim trailing whitespace per line
    """
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = _CONTROL_CHARS.sub("", text)
    text = _HYPHEN_LINEBREAK.sub(r"\1\2", text)
    text = _LINE_TRAILING_WS.sub("\n", text)
    text = _MULTISPACE.sub(" ", text)
    text = _MULTINEWLINE.sub("\n\n", text)
    return text.strip()
