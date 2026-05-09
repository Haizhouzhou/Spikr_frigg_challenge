from __future__ import annotations

from src.validation.scoring import scoring_loss


def test_q045_penalizes_overprediction_more_than_underprediction():
    under = scoring_loss([100], [90], q=0.45)
    over = scoring_loss([100], [110], q=0.45)
    assert under == 4.5
    assert over == 5.5

