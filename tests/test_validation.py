import pytest

from app.validation import EMPTY_SYMPTOMS_MESSAGE, SymptomInputError, parse_symptom_input

LIMITS = {"max_chars": 100, "max_symptoms": 5, "max_symptom_chars": 20}


def parse(raw):
    return parse_symptom_input(raw, **LIMITS)


def test_empty_message_is_exact():
    assert EMPTY_SYMPTOMS_MESSAGE == "Please enter at least one symptom"


@pytest.mark.parametrize("raw", [None, "", "   ", ",", " , ; ,\n", [], [""], ["  ", ","]])
def test_empty_input_is_rejected_with_the_required_message(raw):
    with pytest.raises(SymptomInputError) as excinfo:
        parse(raw)
    assert excinfo.value.message == EMPTY_SYMPTOMS_MESSAGE


def test_commas_semicolons_and_newlines_all_separate_symptoms():
    assert parse("fever, cough;headache\nnausea") == ["fever", "cough", "headache", "nausea"]


def test_whitespace_is_trimmed_and_empty_pieces_dropped():
    assert parse("  fever ,, cough  ,") == ["fever", "cough"]


def test_list_input_is_supported():
    assert parse(["fever", "cough, headache"]) == ["fever", "cough", "headache"]


def test_non_text_list_items_are_rejected():
    with pytest.raises(SymptomInputError, match="must be text"):
        parse(["fever", 42])


def test_too_many_symptoms():
    with pytest.raises(SymptomInputError, match="no more than 5"):
        parse("a,b,c,d,e,f")


def test_input_that_is_too_long():
    with pytest.raises(SymptomInputError, match="under 100 characters"):
        parse("x" * 101)


def test_one_symptom_that_is_too_long():
    with pytest.raises(SymptomInputError, match="at most 20 characters"):
        parse("x" * 21)
