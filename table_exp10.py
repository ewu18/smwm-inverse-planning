"""Table and pre-registered verdicts for experiment 10 (results/exp10_prereg.md): which half of the R loss works?

Reads the training logs of the control, R (both halves), P (real-transition half only, gradient stopped
through e_neg) and N (random-pair half only, gradient stopped through mean e_pos), allocentric car,
training seeds 0 and 3. A model is collapsed if its epoch-20 inverse training loss is >= 0.25; collapsed
models are not evaluated for planning.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = [("Control (SMWM)", "car_allo_s{}"), ("R: both halves", "car_allo_rn1_s{}"),
        ("P: real-transition half only", "car_allo_rnP_s{}"), ("N: random-pair half only", "car_allo_rnN_s{}")]
SEEDS = (0, 3)
EPOCHS = (1, 5, 20)


def losses(model):
    out = {}
    f = os.path.join(HERE, "results", f"train_{model}.log")
    if not os.path.exists(f):
        return out
    for line in open(f):
        m = re.match(r"epoch (\d+)/20 fwd ([\d.]+) inv ([\d.]+)(?: neg ([\d.]+))?", line)
        if m:
            out[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)) if m.group(4) else None)
    return out


if __name__ == "__main__":
    print("| Arm | Seed | " + " | ".join(f"Epoch {e}: fwd / inv / R-term" for e in EPOCHS) + " | Collapsed (inv >= 0.25 at epoch 20) |")
    print("|---|---|" + "---|" * (len(EPOCHS) + 1))
    verdict = {}
    for lab, pat in ARMS:
        for s in SEEDS:
            L = losses(pat.format(s))
            if 20 not in L:
                print(f"| {lab} | {s} | (not finished) |")
                continue
            cells = []
            for e in EPOCHS:
                f, i, n = L[e]
                cells.append(f"{f:.6f} / {i:.4f} / {'–' if n is None else f'{n:.3f}'}")
            col = L[20][1] >= 0.25
            verdict.setdefault(lab, []).append(col)
            print(f"| {lab} | {s} | " + " | ".join(cells) + f" | {'yes' if col else 'no'} |")
    print()
    for lab in ("P: real-transition half only", "N: random-pair half only"):
        v = verdict.get(lab)
        if v and all(v):
            print(f"- {lab}: **collapsed** in both seeds (not evaluated for planning)")
        elif v:
            print(f"- {lab}: not collapsed in every seed -> evaluate (see results/exp10_prereg.md)")
