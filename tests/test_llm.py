import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm import build_messages, parse


@pytest.mark.parametrize("answer,label", [
    ("Business", 2), (" sci/tech.\n", 3), ("**World**", 0),
    ("Business or Sci/Tech", -1), ("", -1), (None, -1)])
def test_parse(answer, label):
    assert parse(answer) == label


def test_prompt_shows_examples_with_labels_but_not_the_answer():
    system, user = build_messages("New chip", [("Shares fall", "Business")])
    assert "Article: Shares fall\nCategory: Business" in user["content"]
    assert user["content"].endswith("Article: New chip\nCategory:")
    assert "Similar articles" in system["content"]
    assert "Similar articles" not in build_messages("New chip")[0]["content"]
