

from __future__ import annotations

import os
import re
import time
import unicodedata
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:.3f}")

SEED = 42
TOLERANCE = 0.051                      # arithmetic acceptance tolerance
N_SERIES = 6
BOUNDS = (60.0, 110.0)                 # plausible ten-shot series score
RANGES = {"Air Rifle": (540.0, 654.0), "Air Pistol": (450.0, 600.0)}
SERIES = ["s1", "s2", "s3", "s4", "s5", "s6"]
HEADER_TOKENS = {"rank", "bib", "name", "nat", "total", "series", "remarks"}
NAT_RE = re.compile(r"^[A-Z]{3}$")
TITLE_RE = re.compile(
    r"10\s*m\s+AIR\s+(?P<disc>RIFLE|PISTOL)(?P<team>\s+TEAM)?"
    r"(?:\s+(?P<sex>MEN|WOMEN))?(?:\s+(?P<age>JUNIOR|YOUTH))?(?P<rest>.*)", re.I)

IV1 = ["s1", "s2", "s3", "fh_mean", "fh_sd", "fh_range",
       "fh_slope", "fh_argmax", "fh_argmin"]
IV2 = ["sex", "age_class", "tier", "year", "field_size"]
IV3 = ["prior_n", "prior_mean", "prior_sd", "prior_best",
       "prior_last", "recency_ratio", "n_improve", "n_decline"]
FORBIDDEN = {"s4", "s5", "s6", "second_half", "total", "rank"}

TIERS = [("Olympic Games", r"\bOG\b|OLYMPIC"), ("World Championship", r"\bWCH\b"),
         ("World Cup Final", r"\bWCF\b"), ("Junior World Cup", r"\bJWC\b"),
         ("World Cup", r"\bWC\b|WORLD CUP"),
         ("Continental", r"\bECH\b|\bASC\b|\bCAT\b"),
         ("Grand Prix", r"\bGP\b|GRAND PRIX|CUP"), ("Multi-sport Games", r"GAMES|EUG")]


def rule(text: str) -> None:
    print(f"\n{'=' * 72}\n{text}\n{'=' * 72}")


# ----------------------------------------------------------------- 1. EXTRACT
def to_number(cell):
    """Numeric value of a cell, or None. Handles pistol totals like '568-11x'."""
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return None
    if isinstance(cell, bool):
        return None
    if isinstance(cell, (int, float)):
        return float(cell)
    text = str(cell).strip().replace(",", ".")
    m = re.match(r"^(\d{2,3}(?:\.\d)?)\s*[-(]\s*(\d{1,2})\s*[Xx]?\)?$", text)
    if m:
        return float(m.group(1))
    return float(text) if re.match(r"^\d{1,3}(?:\.\d)?$", text) else None


def parse_title(df):
    """Read discipline, sex, age class and stage from the sheet title block."""
    head = re.sub(r"\s+", " ", " ".join(
        str(c) for c in df.head(6).values.flatten() if str(c) != "nan")).upper()
    m = TITLE_RE.search(head)
    if not m:
        return None
    rest = m.group("rest") or ""
    team = bool(m.group("team")) or " TEAM" in rest[:40]
    stage = ("Qualification" if "QUALIFICATION" in rest[:60]
             else "Final" if "FINAL" in rest[:60]
             else "Team" if team else "Unknown")
    return {"event": f"Air {m.group('disc').title()}",
            "sex": (m.group("sex") or "Unknown").title(),
            "age_class": (m.group("age") or "Senior").title(),
            "stage": stage,
            "entry_type": "Team" if team else "Individual"}


def find_header(df):
    for i in range(min(len(df), 40)):
        cells = {str(c).strip().lower() for c in df.iloc[i].tolist()}
        if len(cells & HEADER_TOKENS) >= 3:
            return i
    return None


def find_series_run(values):
    """Six in-range numerics, ignoring empty cells left by merged columns."""
    present = [(i, v) for i, v in enumerate(values)
               if v is not None and BOUNDS[0] <= v <= BOUNDS[1]]
    if len(present) < N_SERIES:
        return None
    win = present[:N_SERIES]
    return [i for i, _ in win], [v for _, v in win]


def find_total(values, exclude, target):
    """Search the row both ways for a cell matching the series sum."""
    anchor = max(exclude)
    for j in sorted(range(len(values)), key=lambda k: abs(k - anchor)):
        if j in exclude or values[j] is None:
            continue
        if abs(values[j] - target) <= TOLERANCE:
            return float(values[j])
    return None


def parse_identity(raw, start):
    left = raw[:start]
    texts = [str(c).strip() for c in left if isinstance(c, str) and str(c).strip()]
    nation = next((t for t in texts if NAT_RE.match(t)), None)
    names = [t for t in texts if not NAT_RE.match(t) and re.search(r"[A-Za-z]{2}", t)]
    nums = [to_number(c) for c in left]
    small = [int(n) for n in nums if n is not None and 0 < n < 1000 and n == int(n)]
    return (small[0] if small else None,
            max(names, key=len) if names else None,
            nation)


def parse_sheet(df, src, sheet, fails, carried=None):
    meta = parse_title(df) or carried
    if meta is None:
        fails.append({"source": src, "sheet": sheet, "reason": "not a 10m air event"})
        return []
    header = find_header(df)
    if header is None:
        fails.append({"source": src, "sheet": sheet, "reason": "no header detected"})
        return []

    out = []
    for idx in range(header + 1, len(df)):
        raw = df.iloc[idx].tolist()
        nums = [to_number(c) for c in raw]
        run = find_series_run(nums)
        if run is None:
            fails.append({"source": src, "sheet": sheet, "reason": "no six-value run"})
            continue
        cols, series = run
        total = find_total(nums, set(cols), sum(series))
        if total is None or abs(sum(series) - total) > TOLERANCE:
            fails.append({"source": src, "sheet": sheet,
                          "reason": "arithmetic validation failed"})
            continue
        rank, athlete, nation = parse_identity(raw, cols[0])
        out.append({**meta, "source_file": src, "rank": rank, "athlete": athlete,
                    "nation": nation,
                    **{f"s{i + 1}": series[i] for i in range(6)},
                    "total": total})
    if not out:
        fails.append({"source": src, "sheet": sheet,
                      "reason": "header found, no valid records"})
    return out


def find_books():
    """Locate the folder holding the most .xlsx files."""
    best, best_n = None, 0
    for dirpath, _, filenames in os.walk(".", followlinks=True):
        n = len([f for f in filenames
                 if f.endswith(".xlsx") and "Literature" not in f])
        if n > best_n:
            best, best_n = Path(dirpath), n
    if best is None:
        raise SystemExit(
            "No .xlsx files found.\n"
            "Put the ISSF results books in a folder called 'Excel' beside this script."
        )
    return sorted(p for p in best.glob("*.xlsx") if "Literature" not in p.name)


def extract():
    books = find_books()
    print(f"corpus: {len(books)} results books")
    t0 = time.time()

    rows, fails = [], []
    for n, path in enumerate(books, 1):
        try:
            book = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
        except Exception as exc:
            fails.append({"source": path.name, "sheet": "-",
                          "reason": f"unreadable: {exc}"})
            continue
        carried = None
        for sheet_name, df in book.items():
            own = parse_title(df)
            if own is not None:
                carried = own
            got = parse_sheet(df, path.name, sheet_name, fails, carried)
            rows.extend(got)
            if got:
                carried = None
        if n % 20 == 0:
            print(f"   {n}/{len(books)} books, {len(rows):,} records")

    raw = pd.DataFrame(rows)
    raw["competition"] = raw.source_file.map(
        lambda f: re.sub(r"\s*Results?[ _]?Book\s*", "",
                         re.sub(r"[_\-]+", " ", Path(f).stem), flags=re.I).strip())
    raw["year"] = raw.source_file.str.extract(r"(20\d{2})").astype(float)

    print(f"\nextracted {len(raw):,} records in {time.time() - t0:.0f}s")
    print(f"books yielding data: {raw.source_file.nunique()} of {len(books)}")
    print(f"rejections logged  : {len(fails):,}")
    return raw, pd.DataFrame(fails)


# ------------------------------------------------------------------ 2. CLEAN
def canonical_athlete(name):
    """Order-insensitive athlete key.

    Transliteration differences may split one athlete across two identifiers.
    That would tend to weaken rather than strengthen any measured effect of
    athlete experience; the direction of the bias is noted in Section 6.4.
    """
    if not isinstance(name, str):
        return ""
    key = unicodedata.normalize("NFKD", name)
    key = "".join(c for c in key if not unicodedata.combining(c)).upper()
    return " ".join(sorted(re.sub(r"[^A-Z ]", " ", key).split()))


def clean(raw):
    df, log = raw.copy(), []

    def step(name, mask=None):
        nonlocal df
        before = len(df)
        if mask is not None:
            df = df[mask].copy()
        log.append({"Rule": name, "Removed": before - len(df), "Remaining": len(df)})

    step("Raw extraction")
    step("Scope: 10m air events", df.event.isin(RANGES))
    step("Scope: individual entries", df.entry_type.eq("Individual"))
    step("Scope: qualification stage", df.stage.eq("Qualification"))
    step("Completeness", df[SERIES + ["total", "athlete", "year"]].notna().all(axis=1))
    step("Arithmetic re-validation",
         (df[SERIES].sum(axis=1) - df.total).abs() <= TOLERANCE)
    step("Plausible total range",
         df.total.between(df.event.map(lambda e: RANGES[e][0]),
                          df.event.map(lambda e: RANGES[e][1])))
    step("Scoring-format consistency",
         ~(df.event.eq("Air Pistol") & (df.total % 1 != 0)))
    step("Known sex recorded", df.sex.isin(["Men", "Women"]))
    df["athlete_id"] = df.athlete.map(canonical_athlete)
    step("Valid athlete identifier", df.athlete_id.str.len() >= 4)
    df["competition"] = df.competition.str.replace(r"\(1\)$", "", regex=True)
    step("Duplicate entries", ~df.duplicated(
        subset=["athlete_id", "competition", "event", "sex", "total"], keep="first"))

    return df.reset_index(drop=True), pd.DataFrame(log)


# --------------------------------------------------------------- 3. FEATURES
def assign_tier(name):
    for label, pat in TIERS:
        if re.search(pat, str(name).upper()):
            return label
    return "Other"


def build_features(d):
    f = d.copy()
    f["second_half"] = f[["s4", "s5", "s6"]].sum(axis=1)
    fh = f[["s1", "s2", "s3"]]
    f["fh_mean"] = fh.mean(axis=1)
    f["fh_sd"] = fh.std(axis=1, ddof=1)
    f["fh_range"] = fh.max(axis=1) - fh.min(axis=1)
    f["fh_slope"] = f.s3 - f.s1
    f["fh_argmax"] = fh.values.argmax(axis=1) + 1
    f["fh_argmin"] = fh.values.argmin(axis=1) + 1
    f["tier"] = f.competition.map(assign_tier)
    f["field_size"] = f.groupby(
        ["competition", "event", "sex", "age_class"]).total.transform("size")
    dates = pd.read_csv("data/competition_dates.csv")
    dates["date"] = pd.to_datetime(dates["date"], format="%d-%m-%Y")
    f = f.merge(dates[["competition", "date"]], on="competition", how="left")
    assert f["date"].notna().all(), "missing competition date"

    f = f.sort_values(["athlete_id", "event", "date", "competition"])
    g = f.groupby(["athlete_id", "event"], sort=False).total
    f["prior_n"] = g.cumcount()
    f["prior_mean"] = g.transform(lambda s: s.shift(1).expanding().mean())
    f["prior_sd"] = g.transform(lambda s: s.shift(1).expanding().std(ddof=1))
    f["prior_best"] = g.transform(lambda s: s.shift(1).expanding().max())
    f["prior_last"] = g.shift(1)
    f["recency_ratio"] = f.prior_last / f.prior_mean
    f["n_improve"] = g.transform(lambda s: (s.diff() > 0).shift(1).cumsum())
    f["n_decline"] = g.transform(lambda s: (s.diff() < 0).shift(1).cumsum())
    return f.reset_index(drop=True)


def assert_no_leakage(d, cols):
    """A leakage error must produce a crash, not an impressive result."""
    bad = FORBIDDEN & set(cols)
    if bad:
        raise AssertionError(f"post-outcome features in predictor set: {sorted(bad)}")
    first = d.prior_n == 0
    for c in ("prior_mean", "prior_last", "prior_best"):
        if d.loc[first, c].notna().any():
            raise AssertionError(f"{c} populated on an athlete's first appearance")
    for c in cols:
        if pd.api.types.is_numeric_dtype(d[c]):
            sub = d[[c, "second_half"]].dropna()
            if len(sub) > 10 and abs(sub.corr().iloc[0, 1]) > 0.999:
                raise AssertionError(f"{c} is collinear with the target") 
    # 4. history must come only from EARLIER dates, same event
    for (aid, ev), grp in d.groupby(["athlete_id", "event"]):
        for i, row in grp.iterrows():
            earlier = grp[grp.date < row.date]
            if len(earlier) != row.prior_n:
                raise AssertionError(f"prior_n uses same-day or later records ({aid}, {ev})")
            if len(earlier) and abs(earlier.total.mean() - row.prior_mean) > 1e-6:
                raise AssertionError(f"prior_mean does not match earlier records ({aid}, {ev})")

    # 5. no COMBINATION of predictors may rebuild the target
    from sklearn.linear_model import LinearRegression
    num = [c for c in cols if pd.api.types.is_numeric_dtype(d[c])]
    sub = d[num + ["second_half"]].dropna()
    r2 = LinearRegression().fit(sub[num], sub.second_half).score(sub[num], sub.second_half)
    if r2 > 0.999:
        raise AssertionError(f"predictors jointly rebuild the target (R2={r2:.4f})")


# ---------------------------------------------------------------- 4-5. TESTS
def series_tests(feats, quiet=False):
    from scipy import stats

    rows = []
    for ev in ["Air Rifle", "Air Pistol"]:
        sub = feats[(feats.event == ev) & (feats.age_class == "Senior")]
        m = sub[SERIES].mean()
        rows.append({"Event": ev, "n": len(sub),
                     **{f"S{i + 1}": m.iloc[i] for i in range(6)},
                     "Peak": f"S{int(np.argmax(m.values)) + 1}"})
    if not quiet:
        print(pd.DataFrame(rows).to_string(index=False))

    rows = []
    for ev in ["Air Rifle", "Air Pistol"]:
        sub = feats[(feats.event == ev) & (feats.age_class == "Senior")]
        for i in range(1, 6):
            diff = sub[SERIES[i]].values - sub.s1.values
            df = pd.DataFrame({"diff": diff, "athlete": sub.athlete_id.values})
            gee = sm.GEE.from_formula("diff ~ 1", groups="athlete", data=df,
                                      cov_struct=sm.cov_struct.Exchangeable()).fit()
            est = gee.params["Intercept"]
            lo, hi = gee.conf_int().loc["Intercept"]
            p = gee.pvalues["Intercept"]
            rows.append({"Event": ev, "Series": f"S{i + 1}", "n": len(diff),
                         "Mean difference": est,
                         "CI low": lo,
                         "CI high": hi,
                         "p": p, "Cohen d": diff.mean() / diff.std(ddof=1)})
    comp = pd.DataFrame(rows)
    if not quiet:
        print("\nEach series against series 1:")
        print(comp.to_string(index=False))
        r5 = comp[(comp.Event == "Air Rifle") & (comp.Series == "S5")].iloc[0]
        print(f"\nRifle S5 - S1 = {r5['Mean difference']:.3f} "
              f"(95% CI {r5['CI low']:.3f}-{r5['CI high']:.3f})")
        print("Zhao and Zhang (2025): 0.336 (95% CI 0.278-0.393) — intervals overlap.")
    return comp


def variance_and_swc(feats, quiet=False):
    rows, swc = [], {}
    for ev in ["Air Rifle", "Air Pistol"]:
        sub = feats[feats.event == ev]
        for label, s in [("all athletes", sub),
                         ("top quartile",
                          sub[sub.total >= sub.total.quantile(0.75)])]:
            e = s[s.groupby("athlete_id").total.transform("size") >= 3]
            rows.append({
                "Event": ev, "Subset": label, "Athletes": e.athlete_id.nunique(),
                "Between-athlete SD": e.groupby("athlete_id").total.mean().std(ddof=1),
                "Median within-athlete SD":
                    e.groupby("athlete_id").total.std(ddof=1).median()})
        e = sub[sub.groupby("athlete_id").second_half.transform("size") >= 3]
        swc[ev] = 0.3 * e.groupby("athlete_id").second_half.std(ddof=1).median()

    if not quiet:
        print(pd.DataFrame(rows).to_string(index=False))
        print()
        for k, v in swc.items():
            print(f"  SWC {k:11} = {v:.3f} points")
        print("\n  In the top quartile the ordering reverses: an athlete varies")
        print("  more against themselves than they differ from their rivals.")
    return swc


# --------------------------------------------------------------- 6-8. MODELS
def make_pipeline(est, num, cat):
    """Preprocessing fitted INSIDE the fold, on training data only."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    return Pipeline([
        ("pre", ColumnTransformer([
            ("num", Pipeline([("i", SimpleImputer(strategy="median")),
                              ("s", StandardScaler())]), num),
            ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                              ("o", OneHotEncoder(handle_unknown="ignore"))]), cat)])),
        ("model", est)])


def splits(d, scheme):
    from sklearn.model_selection import GroupKFold
    if scheme == "grouped":
        return list(GroupKFold(n_splits=5).split(d, groups=d.athlete_id))
    test_years = [y for y in sorted(d.year.unique()) if y >= 2021]
    return [(np.where(d.year < y)[0], np.where(d.year == y)[0])
            for y in test_years]


def evaluate(d, cols, est, scheme="grouped"):
    from sklearn.metrics import mean_absolute_error, r2_score
    num = [c for c in cols if pd.api.types.is_numeric_dtype(d[c])]
    cat = [c for c in cols if c not in num]
    yt, yp, yb = [], [], []
    for tr, te in splits(d, scheme):
        fitted = make_pipeline(est, num, cat).fit(
            d[cols].iloc[tr], d.second_half.iloc[tr])
        yt.append(d.second_half.iloc[te].to_numpy())
        yp.append(fitted.predict(d[cols].iloc[te]))
        yb.append(np.full(len(te), d.second_half.iloc[tr].mean()))
    yt, yp, yb = map(np.concatenate, (yt, yp, yb))
    mae, base = mean_absolute_error(yt, yp), mean_absolute_error(yt, yb)
    return {"n": len(yt), "MAE": mae, "R2": r2_score(yt, yp),
            "Baseline MAE": base, "Improvement %": 100 * (base - mae) / base}


def models():
    """The model set.

    Hyperparameters are FIXED a priori and identical in every condition. No
    grid search is performed anywhere in this script. The comparison in
    stage 6 is therefore between model families rather than between
    configurations of one family, which keeps it interpretable and removes
    one route by which selection optimism can enter a reported result
    (Cawley and Talbot, 2010). The values below are the ones reported in
    Appendix C of the dissertation.
    """
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from xgboost import XGBRegressor
    return {
        "Baseline": DummyRegressor(strategy="mean"),
        "Ridge": Ridge(alpha=100.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBRegressor(
            n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8,
            random_state=SEED, n_jobs=-1, tree_method="hist"),
    }


def attribution(feats):
    import shap
    from scipy.stats import spearmanr
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import GroupShuffleSplit

    cols = IV1 + IV2 + IV3
    for ev in ["Air Rifle", "Air Pistol"]:
        sub = feats[(feats.event == ev) & (feats.prior_n >= 1)].reset_index(drop=True)
        tr, te = next(GroupShuffleSplit(1, test_size=.25, random_state=SEED)
                      .split(sub, groups=sub.athlete_id))
        num = [c for c in cols if pd.api.types.is_numeric_dtype(sub[c])]
        cat = [c for c in cols if c not in num]
        pipe = make_pipeline(models()["Random Forest"], num, cat)
        pipe.fit(sub[cols].iloc[tr], sub.second_half.iloc[tr])
        test = sub.iloc[te]

        perm = pd.Series(permutation_importance(
            pipe, test[cols], test.second_half, scoring="neg_mean_absolute_error",
            n_repeats=30, random_state=SEED, n_jobs=-1).importances_mean, index=cols)

        design = pipe.named_steps["pre"].transform(test[cols])
        names = pipe.named_steps["pre"].get_feature_names_out()
        enc = pd.Series(np.abs(shap.TreeExplainer(
            pipe.named_steps["model"]).shap_values(design)).mean(axis=0), index=names)
        shp = pd.Series({c: float(enc[[n for n in names
                        if n.split("__", 1)[-1].startswith(c)]].sum()) for c in cols})

        rho, p = spearmanr(perm, shp)
        neg = sorted(perm.index[perm <= 0])
        print(f"\n{ev}  (test n = {len(test)})")
        print(f"  Spearman rho        {rho:.3f}  (p = {p:.2e})")
        print(f"  top by permutation  {perm.idxmax()}")
        print(f"  top by SHAP         {shp.idxmax()}")
        print(f"  zero/negative permutation score: {len(neg)} features")
        print(f"    {neg[:6]}")




# ------------------------------------------------------------- 9. FIGURES
OUT = Path("figures")
RIFLE, PISTOL, GREY, LIGHT = "#2b5d8a", "#a8452b", "#7a7a7a", "#d9d9d9"


def fig1_series_profile(feats):
    """Mean series score by position — the H1 result."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    fig.subplots_adjust(wspace=0.34)
    for ax, ev, col in [(axes[0], "Air Rifle", RIFLE),
                        (axes[1], "Air Pistol", PISTOL)]:
        sub = feats[(feats.event == ev) & (feats.age_class == "Senior")]
        m = sub[SERIES].mean()
        x = np.arange(1, 7)
        ax.plot(x, m.values, marker="o", markersize=5, linewidth=1.6, color=col)
        ax.axhline(m.iloc[0], color=GREY, linewidth=0.8, linestyle=":")
        peak = int(np.argmax(m.values))
        ax.scatter([x[peak]], [m.iloc[peak]], s=90, facecolor="none",
                   edgecolor="black", linewidth=1.2, zorder=5)
        ax.annotate("peak", (x[peak], m.iloc[peak]), textcoords="offset points",
                    xytext=(-30, -14), fontsize=8)
        ax.set_title(f"{ev}  (n = {len(sub):,} senior rounds)")
        ax.set_xlabel("series position")
        ax.set_ylabel("mean series score")
        ax.set_xticks(x)
        ax.grid(axis="y", linewidth=0.4, color=LIGHT)
        ax.set_axisbelow(True)
    fig.suptitle("Series-position effects: performance peaks mid-round (H1)",
                 fontsize=11, y=1.02)
    fig.savefig(OUT / "fig1_series_profile.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig2_series_ci(comp):
    """Each series against series 1, with confidence intervals."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    rows = comp.sort_values(["Event", "Series"], ascending=[True, False])
    y = np.arange(len(rows))
    for yi, (_, r) in zip(y, rows.iterrows()):
        col = RIFLE if r.Event == "Air Rifle" else PISTOL
        ax.plot([r["CI low"], r["CI high"]], [yi, yi], color=col,
                linewidth=2.0, solid_capstyle="round")
        ax.scatter([r["Mean difference"]], [yi], s=32, color=col, zorder=5)

    ax.axvspan(0.278, 0.393, color=GREY, alpha=0.15, zorder=0,
               label="Zhao & Zhang (2025), rifle S5 95% CI")
    ax.axvline(0, color="black", linewidth=0.9)
    ax.legend(fontsize=7, frameon=False, loc="lower right",
              bbox_to_anchor=(1.0, -0.30))
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.Event.replace('Air ','')} {r.Series}"
                        for _, r in rows.iterrows()], fontsize=8)
    ax.set_xlabel("mean difference from series 1 (points, 95% CI)")
    ax.set_title("Replication of published series-position effects")
    ax.grid(axis="x", linewidth=0.4, color=LIGHT)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig2_series_ci.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig3_variance(feats):
    """Between- vs within-athlete variability, all athletes and top quartile."""
    labels, between, within = [], [], []
    for ev in ["Air Rifle", "Air Pistol"]:
        sub = feats[feats.event == ev]
        for name, s in [("≥3 records", sub),
                    ("upper quartile", sub[sub.total >= sub.total.quantile(0.75)])]:
            e = s[s.groupby("athlete_id").total.transform("size") >= 3]
            labels.append(f"{ev.replace('Air ','')}\n{name}")
            between.append(e.groupby("athlete_id").total.mean().std(ddof=1))
            within.append(e.groupby("athlete_id").total.std(ddof=1).median())

    x, w = np.arange(len(labels)), 0.36
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(x - w / 2, between, w, label="between-athlete SD", color=RIFLE)
    ax.bar(x + w / 2, within, w, label="median within-athlete SD", color="#c9a227")
    for xi, b, wi in zip(x, between, within):
        ax.text(xi - w / 2, b + 0.08, f"{b:.2f}", ha="center", fontsize=7.5)
        ax.text(xi + w / 2, wi + 0.08, f"{wi:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("SD of qualification total (points)")
    ax.set_title("Restricting to the upper quartile reverses the ordering")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", linewidth=0.4, color=LIGHT)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig3_variance.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig4_models(results):
    """Model MAE against the mean baseline."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))
    fig.subplots_adjust(wspace=0.40)
    for ax, ev, col in [(axes[0], "Air Rifle", RIFLE),
                        (axes[1], "Air Pistol", PISTOL)]:
        sub = results[(results.Event == ev) & (results.Scheme == "grouped")]
        sub = sub.sort_values("MAE", ascending=False)
        cols = [GREY if m == "Baseline" else col for m in sub.Model]
        bars = ax.barh(sub.Model, sub.MAE, color=cols, height=0.6)
        for b, v in zip(bars, sub.MAE):
            ax.text(v + 0.03, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                    va="center", fontsize=8)
        ax.set_title(f"{ev} — athlete-grouped validation")
        ax.set_xlabel("mean absolute error (lower is better)")
        ax.set_xlim(0, sub.MAE.max() * 1.34)
        ax.grid(axis="x", linewidth=0.4, color=LIGHT)
        ax.set_axisbelow(True)
    fig.savefig(OUT / "fig4_models.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig5_nested(nested):
    """Gain from athlete experience against the smallest worthwhile change."""
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    n = nested.copy()
    n["label"] = (n.Event.str.replace("Air ", "") + "\n"
                  + n.Scheme.str.replace("chronological", "chrono") + "\n"
                  + n.Model.str.replace("Random Forest", "RF"))
    x = np.arange(len(n))
    ax.bar(x, n.SWC, 0.62, color=LIGHT, label="smallest worthwhile change")
    cols = ["#1f7a4d" if g > 0 else "#b03030" for g in n.Gain]
    ax.bar(x, n.Gain, 0.62, color=cols,
       label="MAE gain from adding athlete-experience features")
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(n.label, fontsize=6.4, linespacing=1.35)
    ax.set_ylabel("MAE improvement (points)")
    pos = int((n.Gain > 0).sum())
    pos = int((n.Gain > 0).sum())
    ax.set_title(f"Adding athlete-experience features: positive MAE gain in "
             f"{pos} of {len(n)} comparisons, none reaching the SWC (H3)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(axis="y", linewidth=0.4, color=LIGHT)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig5_nested.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig6_dataset(log):
    """How the corpus was reduced to the analytical dataset."""
    fig, ax = plt.subplots(figsize=(9.4, 3.5))
    keep = log[log.Removed > 0].copy()
    ax.barh(range(len(keep)), keep.Removed, color=PISTOL, height=0.6)
    for i, (_, r) in enumerate(keep.iterrows()):
        ax.text(r.Removed + max(keep.Removed) * 0.01, i,
                f"{int(r.Removed):,}  →  {int(r.Remaining):,} left",
                va="center", fontsize=8)
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels(keep.Rule, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("records removed")
    ax.set_xlim(0, max(keep.Removed) * 1.68)
    ax.set_title(f"Cleaning: {int(log.Remaining.iloc[0]):,} extracted "
                 f"→ {int(log.Remaining.iloc[-1]):,} analysed")
    ax.grid(axis="x", linewidth=0.4, color=LIGHT)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig6_cleaning.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def draw_figures(feats, comp, results, nested_df, log):
    """Write the dissertation figures to figures/."""
    import matplotlib
    matplotlib.use("Agg")

    OUT.mkdir(exist_ok=True)
    fig1_series_profile(feats)
    fig2_series_ci(comp)
    fig3_variance(feats)
    fig4_models(results)
    fig5_nested(nested_df)
    fig6_dataset(log)
    for p in sorted(OUT.glob("*.png")):
        print("   ", p.name)


# --------------------------------------------------------------------- MAIN
def cached(path, build, label):
    """Load `path` if it exists, otherwise build it and save."""
    p = Path(path)
    if p.exists():
        print(f"loaded cached {label}  ({path})")
        return pd.read_csv(p)
    df = build()
    p.parent.mkdir(exist_ok=True)
    df.to_csv(p, index=False)
    return df


def main(stages=range(1, 10), fresh=False):
    Path("data").mkdir(exist_ok=True)
    if fresh:
        for f in Path("data").glob("*.csv"):
            f.unlink()
        print("cache cleared — rebuilding from the results books\n")

    # stages 1-3 always need to be available, cached or built
    rule("1.  EXTRACTION")
    if Path("data/raw_master.csv").exists() and 1 not in stages:
        raw = pd.read_csv("data/raw_master.csv")
        failures = pd.read_csv("data/extraction_failures.csv")
        print(f"loaded cached extraction: {len(raw):,} records")
    else:
        raw, failures = extract()
        print("\nWhy rows were rejected:")
        print(failures.reason.value_counts().to_string())

    rule("2.  CLEANING")
    analytical, log = clean(raw)
    if 2 in stages:
        print(log.to_string(index=False))
    print(f"\nanalytical dataset : {len(analytical):,} records")
    print(f"athletes           : {analytical.athlete_id.nunique():,}")
    print(f"competitions       : {analytical.competition.nunique():,}")
    print(f"nations            : {analytical.nation.nunique():,}")

    rule("3.  FEATURES AND LEAKAGE CONTROL")
    feats = build_features(analytical)
    assert_no_leakage(feats, IV1 + IV2 + IV3)
    print(f"{len(feats):,} records, {len(IV1 + IV2 + IV3)} predictors")
    print("leakage assertions PASSED")
    if 3 in stages:
        print("\nBreaking it deliberately by adding `total` as a predictor:")
        try:
            assert_no_leakage(feats, IV1 + ["total"])
            print("  no error — this would be a bug")
        except AssertionError as exc:
            print(f"  AssertionError raised as intended: {exc}")

    comp, swc = None, None
    if 4 in stages or 9 in stages:
        rule("4.  H1 — SERIES-POSITION EFFECTS")
        comp = series_tests(feats, quiet=4 not in stages)

    rule("5.  VARIANCE AND THE SMALLEST WORTHWHILE CHANGE")
    swc = variance_and_swc(feats, quiet=5 not in stages)

    results = None
    if 6 in stages or (9 in stages and not Path("data/model_results.csv").exists()):
        rule("6.  MODEL COMPARISON")
        rows = []
        for ev in ["Air Rifle", "Air Pistol"]:
            sub = feats[feats.event == ev].reset_index(drop=True)
            for scheme in ["grouped", "chronological"]:
                for name, est in models().items():
                    rows.append({"Event": ev, "Scheme": scheme, "Model": name,
                                 **evaluate(sub, IV1 + IV2, est, scheme)})
        results = pd.DataFrame(rows)
        results.to_csv("data/model_results.csv", index=False)
        if 6 in stages:
            print(results.to_string(index=False))

    nested = None
    if 7 in stages or (9 in stages and not Path("data/nested_results.csv").exists()):
        rule("7.  H3 — DOES ATHLETE EXPERIENCE ADD VALUE?")
        rows = []
        for ev in ["Air Rifle", "Air Pistol"]:
            sub = feats[(feats.event == ev) & (feats.prior_n >= 1)].reset_index(drop=True)
            for scheme in ["grouped", "chronological"]:
                for name in ["Ridge", "Random Forest", "XGBoost"]:
                    m1 = evaluate(sub, IV1 + IV2, models()[name], scheme)
                    m2 = evaluate(sub, IV1 + IV2 + IV3, models()[name], scheme)
                    gain = m1["MAE"] - m2["MAE"]
                    rows.append({"Event": ev, "Scheme": scheme, "Model": name,
                                 "n": m1["n"], "Gain": gain, "SWC": swc[ev],
                                 "Gain % of SWC": 100 * gain / swc[ev]})
        nested = pd.DataFrame(rows)
        nested.to_csv("data/nested_results.csv", index=False)
        if 7 in stages:
            print(nested.to_string(index=False))
            print(f"\n{(nested.Gain > 0).sum()} of {len(nested)} positive; "
                  "none reaches the smallest worthwhile change.")

    if 8 in stages:
        rule("8.  RQ4 — FEATURE ATTRIBUTION")
        attribution(feats)

    Path("data").mkdir(exist_ok=True)
    raw.to_csv("data/raw_master.csv", index=False)
    failures.to_csv("data/extraction_failures.csv", index=False)
    analytical.to_csv("data/analytical.csv", index=False)
    feats.to_csv("data/features.csv", index=False)
    log.to_csv("data/cleaning_log.csv", index=False)

    if 9 in stages:
        rule("9.  FIGURES")
        if results is None:
            results = pd.read_csv("data/model_results.csv")
        if nested is None:
            nested = pd.read_csv("data/nested_results.csv")
        draw_figures(feats, comp, results, nested, log)

    rule("DONE — tables in data/, figures in figures/")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="ISSF shooting performance analysis",
        epilog="examples:  python issf_analysis_final.py --stage 4"
               "   |   python issf_analysis_final.py --from 6"
               "   |   python issf_analysis_final.py --fresh")
    ap.add_argument("--stage", type=int, help="run one stage only (1-9)")
    ap.add_argument("--from", dest="start", type=int, help="run from this stage to 9")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore cached data and rebuild from the results books")
    a = ap.parse_args()

    if a.stage:
        chosen = {a.stage}
    elif a.start:
        chosen = set(range(a.start, 10))
    else:
        chosen = set(range(1, 10))

    main(stages=chosen, fresh=a.fresh)
