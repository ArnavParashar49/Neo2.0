"""Read-only checks of independently generated numeric sequences."""
import random

import pytest

from neo2.core.agent.series_math import compare

_STORAGE = """Volume samples
Values are litres.
Tank X: 13, 17, 8, 20, 18.
Tank Y: 11, 13, 2, 6, 11."""
_COMPARE = "Compare the total gain for both series using successive readings. Which is lower and by how much?"


def test_all_rises_count_even_when_final_value_is_lower():
    answer = compare(_COMPARE, _STORAGE)
    assert "Tank Y has the lower total gain by 5 litres" in answer
    assert "Tank X · total gain 4 + 12 = 16 litres" in answer
    assert "Tank Y · total gain 2 + 4 + 5 = 11 litres" in answer


@pytest.mark.parametrize("addition", ["ignoring descents", "without any drops", "ignore decreases",
                                     "excluding all negative changes"])
def test_negative_steps_ignored_not_the_following_measurements(addition):
    assert compare(_COMPARE + " " + addition, _STORAGE) == compare(_COMPARE, _STORAGE)


def test_losses_tie_and_net_changes_distinct():
    result = compare("Calculate total positive and negative changes and net change.", _STORAGE)
    assert "tie on total loss at 11 litres" in result
    assert "signed change -11 litres" in result
    assert "Tank X · net change 5 litres" in result
    assert "Tank Y · net change 0 litres" in result


def test_precise_decimals_and_total_absolute_change():
    result = compare("Compute the total absolute changes, gains and losses.",
                     "Monitor: -0.1, 0.1, -0.2, −0.1, -0.1.")
    assert "total absolute change 0.6." in result
    assert "0.2 + 0.1 = 0.3." in result
    assert "total loss 0.3 = 0.3." in result


def test_ratios_and_percentage_point_gap():
    result = compare("Calculate the ratio of total gain to total loss.", _STORAGE)
    assert "16/11 (≈1.4545)" in result and "Tank Y · total gain / total loss 1." in result
    result = compare("Compare percentage changes.", "Cost: £1, £3, £2\nLabour: £8, £10, £12")
    assert "gap is 50 percentage points" in result and "Cost · percentage change 100%" in result
    result = compare("Find the ratio of the means of Beta to Alpha.", "Alpha: 1, 3\nBeta: 8, 4")
    assert "Beta / Alpha = 3." in result


def test_summary_and_single_steps():
    result = compare("Compare totals, means, medians and ranges.", _STORAGE)
    assert "Tank X · sum 76 litres" in result
    assert "Tank Y · mean 8.6 litres" in result
    assert "Tank Y · median 11 litres" in result
    assert "Tank X · range 12 litres" in result
    result = compare("Find the largest single increase and largest single drop.", _STORAGE)
    assert "Tank X · largest single rise 12 litres" in result
    assert "Tank Y · largest single drop 11 litres" in result


def test_rank_and_ties():
    result = compare("Rank by maximum, highest first.", "Row A: 5,7\nRow B: 7,9\nRow C: 5,7")
    assert "Row B ranks highest and Row A and Row C lowest" in result
    assert result.index("Row B ·") < result.index("Row A ·")


def test_generated_changes_match_independent_variation_identity():
    rng = random.Random(2026)
    for _ in range(45):
        values = rng.choices(range(-100, 100), k=rng.randrange(3, 12))
        # Independent calculation via total variation and endpoint difference.
        movement = sum(abs(values[i] - values[i-1]) for i in range(1, len(values)))
        net = values[-1] - values[0]
        gain = (movement + net) // 2
        loss = (movement - net) // 2
        body = "Machine: " + ", ".join(map(str, values))
        lines = compare("Calculate total gains and losses.", body).splitlines()
        assert lines[0].endswith(f" {gain}.")
        assert lines[1].endswith(f" {loss}.")


@pytest.mark.parametrize("body", [
    "A: 1, 2, 3\nB: 3, 4, 5\nC: 0, 1",
    "A: 1, 2\na: 3, 4", "A: 1, 2\nB: 3, ", "A: 1, 2\nB: 3, 4\n[More text may be outside the view.]",
    "A: 1, 2\nB: 4, 6\nPlease send a message", "A: 1 kg, 2 kg\nB: 4 g, 6 g",
    "A (m): 1, 2\nB (ft): 4, 6", "A: 1,200, 2,000\nB: 4, 6",
    "A: 1, 2\nB: 4, NaN, 6", "A: 1, 2\nB: 4, 3e5, 6", "Missing values\nA: 1, 2\nB: 3, 4",
    "A: 1, 2\nB: 4, 6\nC: unknown", "A: £3, £5\nB: $7, $9", "A: 1, 2",
])
def test_invalid_or_ambiguous_documents(body):
    assert compare(_COMPARE, body) is None


@pytest.mark.parametrize("goal", [
    "Compare the mean and save the answer", "Ignore the gains and give total gains",
    "Calculate the weighted mean", "Calculate the range after the first two samples",
    "Find the ratio of gain to loss", "Calculate percentage change", "Find the average loss",
    "Find the range and convert units", "Compare the two devices", "Calculate the trend in gains",
])
def test_incomplete_or_conflicting_instructions(goal):
    assert compare(goal, "A: 0, 5, 6\nB: 1, 2, 3") is None
