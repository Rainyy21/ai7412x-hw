"""
HW7: Hand-written quantization experiments (no libraries).

1. Symmetric uniform quantization (signed ints, scale from max |x|), 2/3/4/8 bits
2. Asymmetric uniform quantization (min/max range + zero point),   2/3/4/8 bits
3. Clipping + symmetric 4-bit quantization, clip ranges [-1,1], [-2,2], [-4,4]

For each experiment we dequantize back to floats and report
MAE, MSE and max absolute error against the ORIGINAL values.
"""

DATA = [
    0.12, -0.34, 0.56, 0.08, -0.19, 0.42, -0.67, 0.23, 0.91, -0.11,
    0.03, -0.05, 0.14, -0.28, 0.37, -0.44, 0.62, -0.73, 0.18, -0.09,
    0.31, -0.52, 0.77, -0.16, 0.04, 0.25, -0.38, 0.49, -0.81, 0.13,
    0.07, -0.22, 0.45, -0.61, 0.86, -0.31, 0.17, -0.04, 0.68, -0.93,
    0.21, -0.47, 0.33, -0.12, 0.58, -0.26, 0.09, -0.39, 0.72, -0.15,
    0.41, -0.64, 0.19, -0.08, 0.53, -0.29, 0.11, -0.56, 0.84, -0.18,
    0.27, -0.43, 0.65, -0.21, 0.05, -0.33, 0.48, -0.76, 0.15, -0.06,
    0.36, -0.51, 0.79, -0.13, 0.24, -0.41, 0.59, -0.87, 0.10, -0.17,
    0.02, -0.02, 0.06, -0.07, 0.01, -0.01, 0.04, -0.03, 0.08, -0.09,
    12.0, -9.0, 7.5, -6.0, 4.5, -3.5, 2.8, -2.2, 1.7, -1.3,
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def round_half_away(x):
    """Round to nearest integer, ties away from zero (avoids banker's rounding)."""
    return int(x + 0.5) if x >= 0 else -int(-x + 0.5)


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def errors(original, reconstructed):
    n = len(original)
    diffs = [abs(a - b) for a, b in zip(original, reconstructed)]
    mae = sum(diffs) / n
    mse = sum(d * d for d in diffs) / n
    return mae, mse, max(diffs)


# ---------------------------------------------------------------------------
# Quantizers: each returns (integer codes, dequantized floats, params string)
# ---------------------------------------------------------------------------
def symmetric_quantize(x, bits):
    """Signed symmetric: q in [-(2^(b-1)-1), 2^(b-1)-1], zero maps to 0."""
    qmax = 2 ** (bits - 1) - 1
    max_abs = max(abs(v) for v in x)
    scale = max_abs / qmax if max_abs else 1.0
    q = [clamp(round_half_away(v / scale), -qmax, qmax) for v in x]
    deq = [qi * scale for qi in q]
    return q, deq, f"scale={scale:.6f}, q in [{-qmax}, {qmax}]"


def asymmetric_quantize(x, bits):
    """Unsigned affine: q in [0, 2^b-1], x ~= scale * (q - zero_point)."""
    qmin, qmax = 0, 2 ** bits - 1
    lo, hi = min(x), max(x)
    lo, hi = min(lo, 0.0), max(hi, 0.0)  # make sure 0.0 is representable
    scale = (hi - lo) / (qmax - qmin) if hi > lo else 1.0
    zero_point = clamp(round_half_away(qmin - lo / scale), qmin, qmax)
    q = [clamp(round_half_away(v / scale) + zero_point, qmin, qmax) for v in x]
    deq = [(qi - zero_point) * scale for qi in q]
    return q, deq, f"scale={scale:.6f}, zero_point={zero_point}, q in [{qmin}, {qmax}]"


def clipped_symmetric_quantize(x, bits, clip):
    """Clip to [-clip, clip], then symmetric quantization with scale = clip / qmax."""
    qmax = 2 ** (bits - 1) - 1
    scale = clip / qmax
    clipped = [clamp(v, -clip, clip) for v in x]
    q = [clamp(round_half_away(v / scale), -qmax, qmax) for v in clipped]
    deq = [qi * scale for qi in q]
    n_clipped = sum(1 for v in x if abs(v) > clip)
    return q, deq, f"scale={scale:.6f}, {n_clipped} values clipped"


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def report(name, x, q, deq, params, rows):
    mae, mse, mx = errors(x, deq)
    small = [i for i, v in enumerate(x) if abs(v) < 1]
    mae_small = errors([x[i] for i in small], [deq[i] for i in small])[0]
    rows.append((name, mae, mse, mx, mae_small))
    print(f"--- {name} ---  ({params})")
    print(f"MAE={mae:.6f}  MSE={mse:.6f}  MaxAbsErr={mx:.6f}  MAE(|x|<1 only)={mae_small:.6f}")
    print("first 10 codes   :", q[:10])
    print("first 10 recon   :", [round(v, 4) for v in deq[:10]])
    print("outlier codes    :", q[90:])
    print("outlier recon    :", [round(v, 4) for v in deq[90:]])
    print()


def main():
    x = DATA
    assert len(x) == 100
    print(f"{len(x)} values, min={min(x)}, max={max(x)}, max|x|={max(abs(v) for v in x)}\n")
    rows = []

    print("=" * 70 + "\n1. SYMMETRIC UNIFORM QUANTIZATION\n" + "=" * 70)
    for b in (2, 3, 4, 8):
        report(f"symmetric {b}-bit", x, *symmetric_quantize(x, b), rows)

    print("=" * 70 + "\n2. ASYMMETRIC UNIFORM QUANTIZATION\n" + "=" * 70)
    for b in (2, 3, 4, 8):
        report(f"asymmetric {b}-bit", x, *asymmetric_quantize(x, b), rows)

    print("=" * 70 + "\n3. CLIPPING + SYMMETRIC 4-BIT QUANTIZATION\n" + "=" * 70)
    for c in (1.0, 2.0, 4.0):
        report(f"clip [-{c:g},{c:g}] sym 4-bit", x, *clipped_symmetric_quantize(x, 4, c), rows)

    print("=" * 70 + "\nSUMMARY\n" + "=" * 70)
    print(f"{'method':<26}{'MAE':>12}{'MSE':>12}{'MaxAbsErr':>12}{'MAE |x|<1':>12}")
    for name, mae, mse, mx, mae_small in rows:
        print(f"{name:<26}{mae:>12.6f}{mse:>12.6f}{mx:>12.6f}{mae_small:>12.6f}")

    print("""
Observations:
- The data is 90 small values (|x| < 1) plus 10 large outliers (up to 12.0).
  With max-based scaling the outliers set the step size, so at 2-4 bits
  almost every small value rounds to 0 (or one step away) -> large MAE.
- 8 bits is fine for both symmetric and asymmetric (step ~0.09).
- Asymmetric uses the whole [min, max] range, so at the same bit width its
  step is smaller than symmetric's (range 21 vs 24), giving lower error,
  especially at low bit widths where symmetric also wastes one code (-2^(b-1)).
- Clipping is a trade-off between rounding error (on the 90 small values)
  and clipping error (on the outliers). Here the outliers are so large
  (12.0 -> clipped to 1.0 costs 11.0) that clipping error dominates MAE, MSE
  and max error: [-4,4] is the best of the three overall, [-1,1] the worst.
  But look at the "MAE |x|<1" column: clipping to [-1,1] makes the step
  1/7 ~ 0.14 instead of 12/7 ~ 1.7, so the bulk of the data is represented
  far better (~0.04 error vs ~0.33 for unclipped 4-bit). If the outliers are
  noise, tight clipping is the right choice; if they matter, it is not.
""")


if __name__ == "__main__":
    main()
