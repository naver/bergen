import math

import numpy as np

from models.evaluators.utils import get_mean_without_unknown, process_llm_outputs_assess_scores

OPTIONS = {'Yes': 1, 'No': 0}
UNKNOWN = -100


def parse(replies, options=OPTIONS):
    scores, _ = process_llm_outputs_assess_scores(replies, options)
    return scores


def test_plain_answers():
    assert parse(['Yes', 'No', 'No, it is not correct.', 'yes']) == [1, 0, 0, 1]


def test_hedged_reply_is_not_read_as_no():
    # "Not enough information" starts with the letters "No" but is not the option "No".
    assert parse(['Not enough information to judge.', 'Note: the date differs.']) == [UNKNOWN, UNKNOWN]


def test_yes_followed_by_a_note_is_a_yes():
    # contains both "Yes" and the letters "No" (in "Note"): was dropped from the mean
    assert parse(['Yes. Note: the date matches.']) == [1]


def test_leading_markup_is_ignored():
    assert parse(['**Yes**', '"No"']) == [1, 0]


def test_mean_with_hedged_reply():
    scores = parse(['Yes', 'Yes', 'Not enough information', 'No'])
    # the hedge is unknown (dropped), not a "No" that lowers the mean
    assert math.isclose(get_mean_without_unknown(scores), 2 / 3)


def test_all_unknown_is_nan_not_zero():
    assert math.isnan(get_mean_without_unknown([UNKNOWN, UNKNOWN]))
    assert get_mean_without_unknown(np.array([UNKNOWN])) != 0


def test_pairwise_options_are_whole_tokens():
    options = {'1': 1., '2': 0., '3': 0.5}
    assert parse(['1', '2.', '3'], options) == [1., 0., 0.5]
    assert parse(['12'], options) == [UNKNOWN]
