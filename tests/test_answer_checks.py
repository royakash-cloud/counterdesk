"""Milestone 10b: code checks on answer text (no API calls). A flagged answer is retried on the fallback model."""
import json

import pytest

from counterdesk.answer import check_answer


def as_content(text: str) -> str:
    return json.dumps({"answer": text, "citations": ["SOP-06 §6"], "needs_pharmacist": True})


@pytest.mark.parametrize("text", [
    # real cut-off qwen answers from the prompt2-qwen run (q04, q06)
    "Stock goes back into the software balance only when the senior pharmacist has approved the.",
    "If an authorised alternative is approved, the senior pharmacist must check active ingredients, strength, dosage form,",
    "Refer the return to the senior pharmacist and",
    "Record it in the register with",
])
def test_cut_off_answers_are_flagged(text):
    assert check_answer(as_content(text)) == "answer looks cut off mid-sentence"


@pytest.mark.parametrize("text", [
    "Do not suggest any medicine. Call the senior pharmacist at once and advise the customer to seek urgent medical care.",
    "No, you cannot sell it. The head or senior pharmacist will make the final decision on the item.",
    "Use the label when the temperature history is uncertain (SOP wording: 'DO NOT SELL\u2014AWAITING REVIEW').",
    "Apply the label \u201cDO NOT SELL\u2014AWAITING REVIEW.\u201d",
    "Not covered in the SOPs",
])
def test_complete_answers_pass(text):
    assert check_answer(as_content(text)) is None


def test_cjk_is_flagged():
    assert check_answer(as_content("Check the交货s before accepting.")) == "answer contains Chinese/Japanese/Korean characters"