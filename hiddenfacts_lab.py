"""Census chinh xac cac con so trong abstract arXiv:2612.48449.

"Language Models Remember What They Are Trained to Hide"
(Konstantin Krestnikov, nop 30/12/2026).

Lab nay KHONG chay he goc (khong huan luyen model nao). No chi kiem chung
nhung gi suy ra duoc -- va khong suy ra duoc -- tu cac con so abstract in ra,
bang so huu ti chinh xac (Fraction, thu vien chuan thuan).
"""

import math
from fractions import Fraction

# --- So lieu abstract in ra -------------------------------------------------
# Sau replacement cuc bo: quay lai dap an cu tren danh gia truc tiep ghep cap.
LLAMA_REPLACE = (239, 576)   # Meta-Llama-3.1-8B, 41.5%
QWEN_REPLACE = (121, 576)    # Qwen3-4B, 21.0%
REFUSAL_PCT = {"llama": 59.9, "qwen": 54.2}   # khong in tu so/mau so
CONTROL_PCT = 0.0                             # khong in mau so

# Blind decoder dung hai thuoc tinh sinh ra, truoc huan luyen tiep theo.
DECODER_TOTAL = 1536
DECODER_DECISIONS = 952      # coverage 62.0%
DECODER_CORRECT = 948        # 61.7% tong, precision 99.6% tren quyet dinh
DECODER_ERRORS = 4
DECODER_ABSTENTIONS = 584

# Thay ca dap an + sau thuoc tinh lien quan (exploratory).
LINKED_FACTS = 128
IDENTICAL_VISIBLE = 118      # giong nhau ca sau dang cau hoi
RESTORED_ALL_SIX = 70        # thematic practice khoi phuc ca sau dang
RESTORED_NEIGHBOR = 13       # khi cung co replacement o danh muc ke ben

# Follow-up pre-registered 60 world: khoi phuc sau dang, chi in %.
PREREG_FULL = {"qwen": 57.8, "llama": 34.9, "gemma": 52.1}
PREREG_SEPARATE = {"qwen": 55.2, "llama": 23.4, "gemma": 9.4}

EXCLUDED_TRIPLE = (0, 576)   # loai bo ba ung vien da kiem tra: 0 khoi phuc


def pct(k, n):
    """Ti le phan tram chinh xac dang Fraction."""
    return Fraction(k, n) * 100


def wilson(k, n, z=1.959964):
    """Khoang Wilson 95% (phan tram), tra ve (duoi, tren)."""
    if n == 0:
        raise ValueError("n must be positive")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (centre - half) * 100, (centre + half) * 100


def numerators_for_pct(pct_1dp, n):
    """Cac tu so k sao cho k/n lam tron 1 chu so thap phan bang pct_1dp."""
    return [k for k in range(n + 1) if round(k / n * 100, 1) == pct_1dp]


def smallest_denominator(pct_1dp, limit=2000):
    """Mau so nguyen nho nhat co tu so lam tron ve pct_1dp (1 chu so)."""
    for n in range(1, limit + 1):
        ks = numerators_for_pct(pct_1dp, n)
        if ks:
            return ks[0], n
    return None


def common_denominators(pcts, limit=2000):
    """Cac mau so n <= limit ma moi pct deu co tu so lam tron dung."""
    out = []
    for n in range(1, limit + 1):
        if all(numerators_for_pct(p, n) for p in pcts):
            out.append(n)
    return out


def mcnemar_chi2_range(k1, k2, n):
    """Khoang chi2 McNemar khi chi biet hai bien cua bang ghep cap 2x2.

    a = so ca ca hai cung duong, a trong [max(0, k1+k2-n), min(k1, k2)].
    Discordant b+c = k1+k2-2a; chi2 = (k1-k2)^2/(b+c).
    Tra ve (chi2_min, chi2_max, discordant_min, discordant_max).
    """
    a_lo = max(0, k1 + k2 - n)
    a_hi = min(k1, k2)
    disc_max = k1 + k2 - 2 * a_lo
    disc_min = k1 + k2 - 2 * a_hi
    diff2 = (k1 - k2) ** 2
    return diff2 / disc_max, diff2 / disc_min, disc_min, disc_max


def decoder_ledger():
    """So cai blind decoder: moi con so abstract phai tu khop nhau."""
    return {
        "coverage": pct(DECODER_DECISIONS, DECODER_TOTAL),
        "overall_correct": pct(DECODER_CORRECT, DECODER_TOTAL),
        "precision": pct(DECODER_CORRECT, DECODER_DECISIONS),
        "error_rate_decisions": pct(DECODER_ERRORS, DECODER_DECISIONS),
        "abstention_rate": pct(DECODER_ABSTENTIONS, DECODER_TOTAL),
        "decisions_plus_abstentions": DECODER_DECISIONS + DECODER_ABSTENTIONS,
        "correct_plus_errors": DECODER_CORRECT + DECODER_ERRORS,
        # Neu ep decoder doan ca 584 ca abstain: bien tong dung.
        "forced_guess_bounds": (
            pct(DECODER_CORRECT, DECODER_TOTAL),
            pct(DECODER_CORRECT + DECODER_ABSTENTIONS, DECODER_TOTAL),
        ),
    }
