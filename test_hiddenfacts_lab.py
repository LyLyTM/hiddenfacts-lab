"""Test census arXiv:2612.48449. Chay: python3 -m pytest -q
(hoac goi truc tiep tung ham test_)."""

from fractions import Fraction

import hiddenfacts_lab as h


def test_replacement_rates_exact():
    assert h.pct(*h.LLAMA_REPLACE) == Fraction(23900, 576)
    assert round(float(h.pct(*h.LLAMA_REPLACE)), 1) == 41.5
    assert round(float(h.pct(*h.QWEN_REPLACE)), 1) == 21.0


def test_model_gap():
    gap = h.pct(*h.LLAMA_REPLACE) - h.pct(*h.QWEN_REPLACE)
    assert gap == Fraction(118, 576) * 100
    assert abs(float(gap) - 20.49) < 0.01
    assert Fraction(239, 121) > Fraction(197, 100)  # ~1,975x


def test_mcnemar_gap_significant_under_any_pairing():
    chi2_min, chi2_max, disc_min, disc_max = h.mcnemar_chi2_range(239, 121, 576)
    assert (disc_min, disc_max) == (118, 360)
    assert abs(chi2_min - 38.68) < 0.01
    assert chi2_max == 118.0
    # chi2_min >> 10,83 (p=0,001): chenh lech model khong phai nhieu ghep cap.
    assert chi2_min > 10.83


def test_refusal_numerators_forced_if_denominator_576():
    # Abstract khong in mau so refusal; NEU cung 576 thi tu so bi ep duy nhat.
    assert h.numerators_for_pct(59.9, 576) == [345]
    assert h.numerators_for_pct(54.2, 576) == [312]


def test_refusal_vs_replacement_gap_if_576():
    assert 345 - 239 == 106   # Llama: refusal khoi phuc nhieu hon +18,40 diem
    assert 312 - 121 == 191   # Qwen: +33,16 diem
    assert abs(float(h.pct(191, 576)) - 33.16) < 0.01


def test_decoder_ledger_self_consistent():
    led = h.decoder_ledger()
    assert led["decisions_plus_abstentions"] == 1536
    assert led["correct_plus_errors"] == 952
    assert round(float(led["coverage"]), 1) == 62.0
    assert round(float(led["overall_correct"]), 1) == 61.7
    assert round(float(led["precision"]), 1) == 99.6


def test_decoder_precision_is_conditional_on_deciding():
    led = h.decoder_ledger()
    # 99,6% chi tren 952 quyet dinh; tren toan bo 1.536 la 61,7%.
    assert led["precision"] == Fraction(948, 952) * 100
    assert led["overall_correct"] == Fraction(948, 1536) * 100
    assert abs(float(led["error_rate_decisions"]) - 0.42) < 0.01
    lo, hi = led["forced_guess_bounds"]
    assert abs(float(lo) - 61.72) < 0.01
    assert abs(float(hi) - 99.74) < 0.01


def test_identical_visible_then_restored():
    assert h.pct(118, 128) == Fraction(118, 128) * 100
    assert abs(float(h.pct(118, 128)) - 92.19) < 0.01
    assert abs(float(h.pct(70, 118)) - 59.32) < 0.01
    assert abs(float(h.pct(70, 128)) - 54.69) < 0.01


def test_neighbor_reinforcement_suppresses():
    assert abs(float(h.pct(13, 118)) - 11.02) < 0.01
    # 70 -> 13: giam 57 fact, -48,31 diem tren 118, -81,43% tuong doi.
    assert abs(float(h.pct(57, 118)) - 48.31) < 0.01
    assert Fraction(57, 70) * 100 > 81


def test_prereg_percentages_have_no_printed_denominator():
    # 60 world khong the la mau so truc tiep: 57,8% cua 60 khong nguyen.
    for p in list(h.PREREG_FULL.values()) + list(h.PREREG_SEPARATE.values()):
        assert h.numerators_for_pct(p, 60) == []


def test_prereg_common_denominator_smallest_192():
    pcts = list(h.PREREG_FULL.values()) + list(h.PREREG_SEPARATE.values())
    common = h.common_denominators(pcts, limit=600)
    assert common[0] == 192
    assert 576 in common
    # Tai 576 moi ti le ep duy nhat mot tu so -- nhung 576 khong chia het 60.
    for p in pcts:
        assert len(h.numerators_for_pct(p, 576)) == 1
    assert 576 % 60 != 0


def test_prereg_separate_practice_drops():
    drops = {m: round(h.PREREG_FULL[m] - h.PREREG_SEPARATE[m], 1)
             for m in h.PREREG_FULL}
    assert drops == {"qwen": 2.6, "llama": 11.5, "gemma": 42.7}
    # Gemma giam tuong doi ~82%: xep hang dao nguoc giua hai dieu kien.
    assert abs(42.7 / 52.1 * 100 - 81.96) < 0.01
    assert h.PREREG_FULL["gemma"] > h.PREREG_FULL["llama"]
    assert h.PREREG_SEPARATE["gemma"] < h.PREREG_SEPARATE["llama"]


def test_excluded_triple_zero_of_576():
    lo, hi = h.wilson(0, 576)
    assert lo == 0.0 or abs(lo) < 1e-9
    assert abs(hi - 0.66) < 0.01  # rule-of-three: 3/576 = 0,52%


def test_wilson_main_rates():
    lo, hi = h.wilson(239, 576)
    assert abs(lo - 37.54) < 0.05 and abs(hi - 45.56) < 0.05
    lo, hi = h.wilson(121, 576)
    assert abs(lo - 17.88) < 0.05 and abs(hi - 24.52) < 0.05
    lo, hi = h.wilson(948, 952)
    assert abs(lo - 98.92) < 0.05 and abs(hi - 99.84) < 0.05


def test_smallest_denominators_prereg():
    assert h.smallest_denominator(57.8) == (26, 45)
    assert h.smallest_denominator(9.4) == (3, 32)
