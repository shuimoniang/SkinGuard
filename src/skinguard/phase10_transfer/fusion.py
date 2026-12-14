"""Fixed fold-local transfer heads."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

RECIPES = {
    "T01": ["S04"], "T02": ["Z0"], "T03": ["R1"],
    "T04": ["S04", "Z0"], "T05": ["S04", "R1"],
    "T06": ["S04", "R2"], "T07": ["S04", "R3"], "T08": ["S04", "R4"],
    "T09a": ["S04", "K0"], "T09b": ["S04", "K1"],
    "T10a": ["S06", "R1"], "T10b": ["S06", "Z0"],
    "M02": ["M00", "R1"], "M03": ["M00", "Z0"], "M04": ["M00", "K1"],
}


def fit(x, y, c=1.0):
    scale = StandardScaler().fit(x)
    lr = LogisticRegression(C=c, random_state=20261213, max_iter=2000)
    lr.fit(scale.transform(x), y)
    if lr.n_iter_[0] >= lr.max_iter:
        raise RuntimeError("Unconverged")
    return dict(mean=scale.mean_.tolist(), variance=scale.var_.tolist(),
                scale=scale.scale_.tolist(), coef=lr.coef_[0].tolist(),
                intercept=float(lr.intercept_[0]), C=c, n=len(y))


def apply(head, x):
    return (np.asarray(x)-head["mean"])/head["scale"] @ head["coef"] + head["intercept"]


def design(rows, keys, fields):
    return np.asarray([np.concatenate([np.atleast_1d(rows[s][k]) for k in fields]) for s in keys])
