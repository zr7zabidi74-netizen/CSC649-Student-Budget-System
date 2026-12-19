"""Day 15 transformations matching Modules 00 and 04B."""

from pathlib import Path
import json, joblib, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/early_warning.joblib"
QUEST = json.loads((ROOT / "data/questions.json").read_text(encoding="utf8"))


def choices(q):
    return QUEST[q - 1]["choices"]


CATEGORIES = [
    "Food & beverages",
    "Accommodation & utilities",
    "Transport",
    "Academic",
    "Telecommunication",
    "Lifestyle & shopping",
]


def encode(row):
    b = [200, 400, 600, 850, 1250, 1750][row[8]]
    fixed = (
        [0, 50, 150, 300, 500, 700][row[15]] + [0, 25, 75, 150, 250, 350][row[18]]
    ) / b
    share = (
        [0, 50, 150, 250, 350, 475][row[14]]
        + sum([0, 25, 75, 150, 250, 375][row[q]] for q in [16, 17, 19])
    ) / b
    return dict(
        Q9=row[9],
        Q10=row[10],
        Q11=4 - row[11],
        Q12=row[12],
        Q13=row[13],
        fixed_paid_ratio=fixed,
        flex_share=min(1.5, share / max(0.3, 1 - fixed)),
        variable_share=min(1, share),
        rent_paid=int(row[15] > 0),
        phone_paid=int(row[18] > 0),
    )


def inputs(budget, costs, habits):
    if budget <= 0 or len(costs) != 6 or min(costs) < 0 or sum(costs) > budget:
        raise ValueError("Outside day-15 prediction scope")
    row = {
        8: sum(budget >= n for n in (300, 500, 700, 1000, 1500)),
        13: sum(100 * sum(costs) > n * budget for n in (25, 50, 75)),
    }
    for j, a in enumerate(habits, 9):
        row[j] = choices(j).index(a)
    for j, x in enumerate(costs, 14):
        limits = {14: [0, 100, 200, 300, 400], 15: [0, 100, 200, 400, 600]}.get(
            j, [0, 50, 100, 200, 300]
        )
        row[j] = sum(x > n for n in limits)
    return pd.DataFrame([encode(row)])


def verify(model):
    d = pd.read_csv(ROOT / "data/cleaned_data.csv")
    x = pd.DataFrame(
        [
            encode({j: choices(j).index(r[f"Q{j}"]) for j in range(8, 20)})
            for _, r in d.iterrows()
        ]
    )
    full = pd.read_csv(ROOT / "data/features.csv")
    from sklearn.model_selection import train_test_split

    train, test = train_test_split(
        d.index, test_size=0.2, stratify=d.Q20, random_state=42
    )
    assert np.isclose(model.threshold, 0.4)
    assert np.allclose(full[x.columns[:6]], x.iloc[:, :6])
    p = model.predict(x.loc[test])
    assert tuple(pd.crosstab(d.Q20.loc[test], p).values.flatten()) == (41, 14, 9, 28)
    return x, d.Q20, train
