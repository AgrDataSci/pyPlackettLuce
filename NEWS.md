# pyPlackettLuce news

The first three numbers follow the version of the R package PlackettLuce that this port mirrors. The fourth counts releases of the port for that version.

## 0.4.5.1

- `pltree()` now uses `parm`. The argument was accepted and ignored, so the instability tests always ran on every parameter. It now selects, by name or by 1-based position, the parameters whose instability decides a split, at the same step as `partykit::mob()`, after decorrelation. All parameters are still estimated in every node.
- Names are the items other than `ref` and the tie parameters (`tie2`, `tie3`). A name with no estimating function, such as the reference item, raises an error before the tree grows. With a `worth` formula, give positions.
- Checked against R on the beans tree, by name with `ref = "Local"` and by position (fixture `pltree_parm`). Root test statistics and p-values agree to 1e-5, and splits and item parameters match.
- The R reference values were regenerated with R 4.5.3 and PlackettLuce 0.4.5. They moved by rounding only, apart from one iteration count in the adherence tests.

## 0.4.5.0

- First release. A port of every export of the R package PlackettLuce 0.4.5, tested against values computed in R.
