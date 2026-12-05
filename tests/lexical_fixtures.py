"""Load Unicode regression fixtures as data, independent of source language."""
import json
from pathlib import Path

LEXICAL_FIXTURES = json.loads(
    (Path(__file__).parent / "fixtures" / "lexical_examples.json").read_text(encoding="utf-8")
)
