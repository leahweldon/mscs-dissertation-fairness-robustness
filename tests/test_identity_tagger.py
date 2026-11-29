"""Identity mention tagging with the project lexicon."""
from src.data.tagging.identity_tagger import load_lexicon, tag_text

LEXICON = load_lexicon("src/data/lexicons/identity_terms.yaml")


def test_tags_a_group_mention():
    result = tag_text("Muslims deserve equal rights.", LEXICON)
    assert result.target_ident == "muslim"
    assert result.group_mention == "yes"


def test_matches_whole_words_only():
    # "manager" contains "man" but is not a gender mention
    assert tag_text("The manager approved it.", LEXICON).group_mention == "no"


def test_no_mention():
    result = tag_text("The weather is lovely today.", LEXICON)
    assert result.target_ident == "none"
    assert result.target_score == 0.0


def test_handles_empty_text():
    assert tag_text("", LEXICON).group_mention == "no"
    assert tag_text(None, LEXICON).group_mention == "no"
