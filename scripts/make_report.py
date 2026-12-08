"""Build reports/report.docx (and report.pdf if LibreOffice is available).

Run after scripts/validate.py, scripts/train_predict.py and score.py.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.shared import Inches, Pt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from freight_rate.data import TARGET, Cleaner, daily_feature_medians, flag_label_outliers, load_csv  # noqa: E402
from freight_rate.features import build_features  # noqa: E402
from freight_rate.models import LinearModel  # noqa: E402

FIG = ROOT / "reports" / "figures"


def figures(train, validation):
    FIG.mkdir(parents=True, exist_ok=True)
    daily = daily_feature_medians(train, validation)
    clean = Cleaner().fit(train, daily).transform(train)
    X = build_features(clean)
    y = np.log(clean[TARGET].to_numpy())
    resid = y - LinearModel(robust=True).fit(X, y).predict(X)
    outlier = flag_label_outliers(clean, resid).to_numpy()

    # 1. label outliers
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    ax.hist(resid, bins=200, color="#064A56")
    ax.set_yscale("log")
    ax.axvline(0.35, color="crimson", ls="--"); ax.axvline(-0.35, color="crimson", ls="--")
    ax.set_xlabel("log(posted_rate) residual vs robust linear baseline")
    ax.set_ylabel("rows (log scale)")
    ax.set_title(f"Label outliers: {outlier.sum()} rows beyond +/-0.35 dropped from training")
    fig.tight_layout(); fig.savefig(FIG / "label_outliers.png"); plt.close(fig)

    # 2. time structure: daily mean residual of a model WITHOUT trend / quarter-end terms
    no_time = [c for c in X.columns]
    import freight_rate.models as M
    saved = list(M.LINEAR_COLUMNS)
    M.LINEAR_COLUMNS[:] = [c for c in saved if c not in ("t_days", "qend_ramp")]
    r2 = y - LinearModel(robust=True).fit(X, y).predict(X)
    M.LINEAR_COLUMNS[:] = saved
    s = pd.Series(r2[~outlier], index=clean["date"].to_numpy()[~outlier]).groupby(level=0).mean()
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    ax.plot(s.index, s.values * 100, color="#064A56", lw=1.2)
    for q in ("2025-03-31", "2025-06-30", "2025-09-30"):
        ax.axvline(pd.Timestamp(q), color="grey", ls=":", lw=1)
    ax.set_ylabel("daily mean residual (%)")
    ax.set_title("Price level after distance/equipment/weight/market: upward trend + quarter-end ramps")
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "time_structure.png"); plt.close(fig)

    # 3. market index weekly cycle
    fig, ax = plt.subplots(figsize=(7, 2.8), dpi=150)
    ax.plot(daily.index, daily["market_index"], color="#064A56", lw=1)
    ax.axvline(pd.Timestamp("2025-11-01"), color="crimson", ls="--", lw=1)
    ax.text(pd.Timestamp("2025-11-03"), daily["market_index"].max() * 0.97, "validation period", color="crimson", fontsize=8)
    ax.set_title("Daily median market_index (train + validation features)")
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "market_index.png"); plt.close(fig)
    return int(outlier.sum())


def table(doc, frame):
    t = doc.add_table(rows=1, cols=len(frame.columns))
    t.style = "Light Grid Accent 1"
    for i, c in enumerate(frame.columns):
        t.rows[0].cells[i].text = str(c)
    for _, row in frame.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = f"{v:.2f}" if isinstance(v, float) else str(v)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)


def main():
    train = load_csv("train_test.csv")
    validation = load_csv("validation.csv")
    n_out = figures(train, validation)
    res = pd.read_csv(ROOT / "artifacts" / "validation_results.csv")
    clean = res[res["subset"] == "clean labels"][["fold", "model", "n", "MAE", "RMSE", "MAPE_%", "MedAPE_%"]]
    raw = res[(res["subset"] == "all labels") & res["model"].str.startswith("hybrid (final)")][["fold", "n", "MAE", "RMSE", "MAPE_%", "MedAPE_%"]]
    short = {"A: train Jan-Jun -> test Jul-Aug": "A (test Jul-Aug)", "B: train Jan-Aug -> test Sep-Oct": "B (test Sep-Oct)",
             "random 5-fold (for contrast only)": "random 5-fold (contrast)",
             "B, 8 cities removed from training (unseen-city check)": "B, 8 unseen cities"}
    clean = clean.assign(fold=clean["fold"].map(short).fillna(clean["fold"]))
    raw = raw.assign(fold=raw["fold"].map(short).fillna(raw["fold"]))
    final = clean[clean["model"].str.startswith("hybrid (final)") & clean["fold"].str.match(r"^[AB] \(")]
    mape = final["MAPE_%"].tolist()

    doc = Document()
    for s in doc.styles:
        if s.name == "Normal":
            s.font.size = Pt(10)
    doc.add_heading("Freight Rate Prediction: Validation and Data-Split Report", 0)
    doc.add_paragraph("Machine Learning Engineer assessment, Spotter. Candidate: Ashutosh Shukla.")

    doc.add_heading("1. Summary", 1)
    doc.add_paragraph(
        f"Final model: a regularised linear model on log(rate) (distance, weight and quote_signal splines, equipment, "
        f"coordinates, market_index, a quarter-end ramp, day of week and a linear time trend) plus a LightGBM model fitted "
        f"on its residuals using lane/load attributes only. On out-of-time validation (train on the past, predict the next "
        f"two months) it reaches {mape[0]:.2f}% and {mape[1]:.2f}% MAPE on the two folds (clean labels), against about 8% "
        f"for a rate-per-mile baseline. The 12,000 validation predictions and the December chart were produced by a model "
        f"refitted on all of train_test.csv (Jan-Oct 2025)."
    )

    doc.add_heading("2. Data findings and cleaning", 1)
    for b in [
        "train_test.csv: 48,000 loads, 1 Jan - 31 Oct 2025. validation.csv: 12,000 loads, 1 Nov - 31 Dec 2025. "
        "So the task is forecasting forward in time, which drives the split design below.",
        f"Label outliers: about 1.4% of posted_rate values ({n_out} rows) sit at roughly 0.15-0.5x or 2.3-12x the price "
        "implied by the other features (clean rows have a residual std of ~3.4%). The gap is bimodal, so they look like "
        "entry errors. They are flagged with a robust (Huber) linear baseline, fitted on the training rows only, and "
        "dropped from training. Metrics are reported on clean rows and on all rows.",
        "weight: 300 missing, 292 negative (train). Negative values mirror the positive distribution, including the "
        "5,000 / 47,500 clip points, so they are treated as sign errors (absolute value). Missing values get the "
        "equipment median, and missing / at-cap flags are kept as features (1,204 rows sit at the 47,500 cap).",
        "market_index: 374 missing (train), 249 (validation). It is a market-wide daily level with a strong weekly cycle "
        "(within-day std ~0.025), so missing values are filled with the same day's median.",
        "distance: consistent per lane (within ~6%). Distances are floored at 70 miles (48 rows); a flag is added.",
        "Cities: each city has one coordinate pair. 8 validation cities (1,447 validation loads) never appear in "
        "training, so the model uses coordinates, not city names.",
        "Time structure: after controlling for distance, equipment, weight and market_index, price level has a steady "
        "upward trend (~0.02% per day) and a ramp of about +4% over the last ~3 weeks of each quarter "
        "(March, June, September), then resets at the start of the next quarter (figure 2).",
    ]:
        doc.add_paragraph(b, style="List Bullet")
    for f, w in (("label_outliers.png", 6), ("time_structure.png", 6), ("market_index.png", 6)):
        doc.add_picture(str(FIG / f), width=Inches(w))

    doc.add_heading("3. Validation and split approach", 1)
    for b in [
        "Because validation is the two months after the training data, a random split would leak future market "
        "conditions into training and overstate accuracy. I used rolling-origin (expanding window) splits that mimic "
        "the real task: Fold A trains on Jan-Jun and tests on Jul-Aug; Fold B trains on Jan-Aug and tests on Sep-Oct. "
        "Fold B contains a quarter end, like the Nov-Dec validation set.",
        "Everything learned from data (outlier filter, imputation medians, model) is fitted inside each training fold "
        "only. The daily market_index medians use features only (never the label).",
        "An extra check removes 8 random cities from Fold B's training data and scores test loads that touch them, "
        "mimicking the unseen validation cities.",
        "A random 5-fold split is shown only for contrast.",
        "Model selection used the average clean-label MAPE across folds A and B, plus a check that the December chart "
        "behaves sensibly.",
    ]:
        doc.add_paragraph(b, style="List Bullet")
    doc.add_paragraph("Results on clean labels (MAE/RMSE in $):")
    table(doc, clean)
    doc.add_paragraph("Final model on all labels, including the label outliers (large RMSE is driven by those rows):")
    table(doc, raw)

    doc.add_heading("4. Model choice", 1)
    for b in [
        "Pricing is close to multiplicative (rate ~ distance^0.87 x equipment x market x time), so the target is "
        "log(rate) and predictions are exp()-ed back.",
        "Trees cannot extrapolate a time trend, and the validation period lies after all training dates. A standalone "
        "LightGBM scored 2.9-3.2% MAPE out of time. The linear backbone carries the trend, quarter-end, market and "
        "day-of-week effects and extrapolates them. The residual LightGBM adds non-linear lane/distance/weight effects.",
        "Ablation: when the residual LightGBM also saw market and calendar columns it scored about the same on average but "
        "was less stable between folds, and on December dates it partly cancelled the quarter-end effect (it was "
        "extrapolating interactions it had never seen), so those columns were removed from it.",
        "Removing the time trend made results much worse (fold MAPE went from 2.1% / 1.4% to 2.8% / 3.7% in an earlier "
        "iteration), so the trend is kept.",
    ]:
        doc.add_paragraph(b, style="List Bullet")

    doc.add_heading("5. December chart (score.py)", 1)
    doc.add_paragraph(
        "Inputs are fixed (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb), so only the date changes. "
        "The chart file has no market_index or quote_signal, so each day uses that date's median from validation.csv "
        "(features only). The weekly wave comes from the weekly market_index cycle, and the climb into late December is "
        "the learned quarter-end ramp plus trend. For reference, the same lane in training (Dry Van, about 360 miles, "
        "17,900-26,800 lb) posted $796-$864 in October 2025."
    )
    doc.add_picture(str(ROOT / "scorer_results" / "candidate_december.png"), width=Inches(6.5))

    doc.add_heading("6. Limitations and tradeoffs", 1)
    for b in [
        "The trend and quarter-end effect are extrapolated from 10 months and 3 quarter ends. With only 3 months of "
        "history (train Jan-Mar, test April) they are not separately identifiable and error jumps to ~12.8% median APE, "
        "so the model needs enough history. No year-end holiday effect can be learned from Jan-Oct data.",
        "Both folds show a small level bias (+0.5% / -0.9%), mostly from estimating the trend slope.",
        "The outlier threshold (0.35 in log space) was set from the clear gap in the residual distribution. If Spotter "
        "scores on raw labels, those rows will dominate RMSE whatever model is used.",
    ]:
        doc.add_paragraph(b, style="List Bullet")

    out = ROOT / "reports" / "report.docx"
    doc.save(out)
    try:
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(out.parent), str(out)],
                       check=True, capture_output=True, timeout=180)
    except Exception as exc:  # pragma: no cover
        print("PDF conversion skipped:", exc)
    print("wrote", out)


if __name__ == "__main__":
    main()
