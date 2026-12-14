"""Trusted adapter. Run from repository root. No evaluation outcomes exported."""
from pathlib import Path
from phase7_common import fp, load, P0, RUN, N, K, encode

PRIVATE = Path(".runtime/phase10_dmy_transfer")
PUBLIC = Path("phase10_dmy_transfer")
OLD = Path(".runtime/phase9_final_rescue")


def slot(case):
    return fp(["phase7", case])[:16]


def freeze(path, data):
    payload = encode(data) + "\n"
    if path.exists():
        if path.read_text() != payload:
            raise ValueError(f"Frozen content differs at {path}")
    else:
        with path.open("x") as stream:
            stream.write(payload)


def prepare():
    if not __debug__:
        raise RuntimeError("Assertions required")
    outer = load(".runtime/phase4/nested_predictions.json")["folds"]
    inner = load(P0 / "inner.json")
    groups = load(OLD / "components.json")
    assert len(groups) == 1512
    seen = set()
    summary = []
    for f, k in enumerate(K):
        fold = outer[str(f)]
        labels = load(RUN / f"fit{f}.json")
        assert labels.keys() == fold["risk_oof"].keys() and set(labels.values()) == {0, 1}
        held = {slot(c) for c in fold["outer_hold"]}
        assert not seen & held
        seen.update(held)
        queries = {slot(c) for c, row in fold["outer_hold"].items() if not row["base"]}
        assert len(queries) == N[f]
        base = load(RUN / f"base{f}.json")["scores"]
        refs = load(OLD / f"refs{f}.json")
        h_scores = refs[str(f)]["valid"]
        assert h_scores.keys() == queries == base["S04"].keys() == base["S06"].keys()
        assert all(row == {a: base[a][s] for a in ("S04", "S06")} for s, row in h_scores.items())
        choices = []
        selected = None
        for j in range(4):
            key = f"{f}-{j}"
            data = inner[key]
            train, cal = data["risk_oof"], data["outer_hold"]
            assert train.keys() == labels.keys() - cal.keys()
            r = {slot(c): labels[c] for c in train}
            c_all = {slot(c) for c in cal}
            parts = [set(r), c_all, held]
            components = [{groups[s] for s in part} for part in parts]
            assert set.union(*parts) == groups.keys()
            assert sum(map(len, components)) == len(set.union(*components))
            cy = {slot(c): labels[c] for c, row in cal.items() if not row["base"]}
            scores = refs[key]["valid"]
            assert scores.keys() == cy.keys()
            assert all(refs[str(f)]["train"][s] == row for s, row in scores.items())
            support = [len({groups[s] for s in r if r[s] == y}) for y in (0, 1)]
            counts = [list(cy.values()).count(y) for y in (0, 1)]
            choices.append(dict(inner=j, cal_counts=counts, library_components=support))
            if selected is None and len(cy) >= 30 and min(counts) >= 5 and min(support) >= 2:
                selected = dict(fold=f, inner=j, library=r, calibration=sorted(c_all),
                                held=sorted(held), cal_y=cy, cal_scores=scores, held_scores=h_scores)
        if selected is None:
            raise RuntimeError("BLOCKED_CALIBRATION")
        directory = PRIVATE / str(f)
        directory.mkdir(exist_ok=True)
        freeze(directory / "roles.json", selected)
        summary.append(dict(fold=f, k=k, candidates=choices, selected=selected["inner"],
                            cal=len(selected["cal_y"]), held=len(queries), sha256=fp(selected),
                            hashes={a: fp(sorted(selected[a])) for a in
                                    ("library", "calibration", "held", "cal_y", "held_scores")}))
    assert seen == groups.keys()
    freeze(PUBLIC / "ROLE_AUDIT.json", dict(folds=summary, core_forwards=10 * sum(
        row["cal"] + row["held"] for row in summary)))


if __name__ == "__main__":
    prepare()
