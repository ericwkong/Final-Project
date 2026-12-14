"""INST414 final project: test the incremental value of market regimes.

Run: python analysis.py --csv fredgraph.zip
Use --download to attempt the public FRED export instead. Data are not bundled:
FRED's S&P 500 series carries redistribution restrictions.
"""
from pathlib import Path
import argparse
import json
import urllib.request
import warnings
from zipfile import ZipFile, is_zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

URL = ("https://fred.stlouisfed.org/graph/fredgraph.csv?"
       "id=SP500,VIXCLS,DGS10&cosd=2017-01-01&coed=2025-12-31")
FEATURES = ["return_1d", "return_5d", "return_20d", "volatility_20d",
            "vix", "vix_change", "yield_lag", "yield_change"]
REGIME_FEATURES = ["return_5d", "return_20d", "volatility_20d", "vix"]
SEED = 42
COLORS = ["#16805d", "#d08b25", "#b64a50"]
REGIMES = ["Calm / rising", "Volatile / declining", "Severe downturn"]
MODELS = ["Always up", "Regular tree", "Cluster-enhanced tree"]

def load_data(path):
    # FRED may export two CSVs by frequency in a ZIP; join them by date.
    if is_zipfile(path):
        with ZipFile(path) as z:
            parts = []
            for name in z.namelist():
                if not name.lower().endswith(".csv"):
                    continue
                with z.open(name) as member:
                    part = pd.read_csv(member, na_values=[".", "", "NA"])
                part.columns = [str(c).strip().upper() for c in part.columns]
                date_col = next((c for c in ["OBSERVATION_DATE", "DATE"] if c in part), None)
                if date_col is None:
                    raise ValueError(f"Missing date field in {name}")
                part = part.rename(columns={date_col:"OBSERVATION_DATE"})
                if part.OBSERVATION_DATE.duplicated().any():
                    raise ValueError(f"Duplicate observations in {name}")
                parts.append(part)
        if not parts:
            raise ValueError("No CSV files in FRED ZIP.")
        raw = parts[0]
        for part in parts[1:]:
            raw = raw.merge(part, on="OBSERVATION_DATE", how="outer", validate="one_to_one")
    else:
        raw = pd.read_csv(path, na_values=[".", "", "NA"])
    raw.columns = [str(c).strip().upper() for c in raw.columns]
    date = next((c for c in ["OBSERVATION_DATE", "DATE"] if c in raw), None)
    if date is None or not {"SP500", "VIXCLS", "DGS10"}.issubset(raw):
        raise ValueError("CSV must have observation_date (or DATE), SP500, VIXCLS, DGS10.")
    raw[date] = pd.to_datetime(raw[date], errors="raise")
    raw = raw.set_index(date).sort_index().loc["2017-01-01":"2025-12-31",
                                              ["SP500", "VIXCLS", "DGS10"]]
    for c in raw: raw[c] = pd.to_numeric(raw[c], errors="raise")
    duplicates = int(raw.index.duplicated().sum())
    if duplicates:
        raise ValueError(f"{duplicates} duplicate dates: inspect before proceeding.")
    # FRED series may include non-trading weekdays and can have missing yields.
    trade = raw.dropna(subset=["SP500"]).copy()
    if not trade.index.is_monotonic_increasing or not trade.index.is_unique:
        raise ValueError("Trading dates must be sorted and unique.")
    if len(trade) < 2100 or trade.index.min().year != 2017 or trade.index.max().year != 2025:
        raise ValueError("Incomplete dataset; expected approximately 2,262 trading dates in 2017–2025.")
    if len(trade) != 2262:
        warnings.warn(f"Expected 2,262 preliminary trading days, found {len(trade):,}. Verify the CSV coverage before publication.")
    if (trade.SP500 <= 0).any():
        raise ValueError("S&P 500 prices must be positive.")
    # Only prior known yield values fill gaps; do not fill market closures or VIX.
    trade["yield_filled"] = trade.DGS10.ffill()
    trade["return_1d"] = trade.SP500.pct_change(fill_method=None) * 100
    trade["return_5d"] = trade.SP500.pct_change(5, fill_method=None) * 100
    trade["return_20d"] = trade.SP500.pct_change(20, fill_method=None) * 100
    trade["volatility_20d"] = trade.return_1d.rolling(20).std()
    trade["vix"] = trade.VIXCLS
    trade["vix_change"] = trade.VIXCLS.diff()
    trade["yield_lag"] = trade.yield_filled.shift(1)
    trade["yield_change"] = trade.yield_lag.diff()
    # The label is aligned with the next actual trading session BEFORE dropping rows.
    trade["next_date"] = trade.index.to_series().shift(-1)
    next_close = trade.SP500.shift(-1)
    trade["target"] = np.where(next_close.notna(), (next_close > trade.SP500).astype(float), np.nan)
    valid = trade.dropna(subset=FEATURES + ["target", "next_date"]).copy()
    valid["target"] = valid.target.astype(int)
    # Chronological split uses the date of the outcome, not merely the predictors.
    train = valid[valid.next_date < pd.Timestamp("2024-01-01")].copy()
    test = valid[valid.next_date >= pd.Timestamp("2024-01-01")].copy()
    if train.empty or test.empty or train.next_date.max() >= test.next_date.min():
        raise ValueError("Invalid chronological split.")
    if not (valid.next_date > valid.index).all():
        raise ValueError("Target must occur after prediction date.")
    audit = {"raw_rows": len(raw), "raw_missing": raw.isna().sum().astype(int).to_dict(),
             "duplicate_dates": duplicates, "trading_days": len(trade),
             "first_trading_date": str(trade.index.min().date()),
             "last_trading_date": str(trade.index.max().date()),
             "missing_yields_on_trading_dates": int(trade.DGS10.isna().sum()),
             "missing_vix_on_trading_dates": int(trade.VIXCLS.isna().sum()),
             "observed_movements": int(trade.target.notna().sum()),
             "observed_up_days": int(trade.target.sum()),
             "observed_unchanged": int((next_close == trade.SP500).sum()),
             "labeled_rows": len(valid), "train_rows": len(train), "test_rows": len(test),
             "train_up": int(train.target.sum()), "test_up": int(test.target.sum())}
    return train, test, audit

def fit_clusters(train, test):
    # Fit both scaling and cluster centers on training data only.
    scaler = StandardScaler()
    tr = scaler.fit_transform(train[REGIME_FEATURES])
    te = scaler.transform(test[REGIME_FEATURES])
    km = KMeans(n_clusters=3, init="k-means++", n_init=20, max_iter=300, random_state=SEED)
    km.fit(tr)
    # Stable human-readable labels ordered by average volatility (least to most).
    centroids = scaler.inverse_transform(km.cluster_centers_)
    order = np.argsort(centroids[:, REGIME_FEATURES.index("volatility_20d")])
    mapping = {int(old): int(new) for new, old in enumerate(order)}
    tr_labels = np.array([mapping[int(x)] for x in km.labels_])
    te_labels = np.array([mapping[int(x)] for x in km.predict(te)])
    return tr_labels, te_labels

def matrix(frame, regime=None):
    X = frame[FEATURES].to_numpy()
    if regime is not None:
        # One-hot encoding avoids implying that cluster IDs are ordinal.
        X = np.column_stack([X, np.eye(3)[regime]])
    return X

def validation(train):
    # Refit clusters on each earlier fold. The validation labels never affect
    # the scaler or centroids. Tune each tree using identical depth/leaf grids.
    params = [(d, leaf) for d in [2, 3, 4, 5, 6, None] for leaf in [10, 20, 40, 80]]
    scores = {name: {p: [] for p in params} for name in MODELS[1:]}
    for i, j in TimeSeriesSplit(n_splits=5).split(train):
        a, b = train.iloc[i], train.iloc[j]
        ra, rb = fit_clusters(a, b)
        for name, ra_i, rb_i in [(MODELS[1], None, None), (MODELS[2], ra, rb)]:
            A, B = matrix(a, ra_i), matrix(b, rb_i)
            for d, leaf in params:
                model = DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, random_state=SEED)
                model.fit(A, a.target)
                scores[name][d, leaf].append(balanced_accuracy_score(b.target, model.predict(B)))
    # Deterministic tie-break: simpler depth, then larger leaf size.
    def sort_key(p, name):
        depth, leaf = p
        return (-np.mean(scores[name][p]), depth or 9999, -leaf)
    choices = {}
    for name in MODELS[1:]:
        p = min(params, key=lambda q: sort_key(q, name))
        choices[name] = {"max_depth": p[0], "min_samples_leaf": p[1],
                         "mean_cv_balanced_accuracy": float(np.mean(scores[name][p]))}
    return choices

def rate(y, pred):
    return {"n": len(y), "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()}

def summarize_clusters(train, labels):
    out=[]
    for c in range(3):
        sub = train.iloc[np.flatnonzero(labels == c)]
        out.append({"regime": REGIMES[c], "n": len(sub),
                    "return_5d": float(sub.return_5d.mean()),
                    "return_20d": float(sub.return_20d.mean()),
                    "volatility_20d": float(sub.volatility_20d.mean()),
                    "vix": float(sub.vix.mean()), "next_day_up": float(sub.target.mean())})
    return out

def plot_results(results, out):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 160, "savefig.bbox": "tight"})
    clusters = results["clusters"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    labels = [x["regime"] + f'\n(n={x["n"]:,})' for x in clusters]
    for ax, metric, title, suffix in [(axs[0], "return_20d", "Average recent 20-day return", "%"),
                                       (axs[1], "vix", "Average VIX", "")]:
        bars = ax.bar(labels, [x[metric] for x in clusters], color=COLORS)
        ax.axhline(0, color="gray", lw=.7)
        ax.bar_label(bars, labels=[f'{x[metric]:.2f}{suffix}' for x in clusters], padding=3)
        ax.set_title(title)
        ax.margins(y=.20)
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("Different market conditions in the 2017–2023 training set", weight="bold")
    fig.tight_layout()
    fig.savefig(out/"01_cluster_profiles.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(3); w=.35
    for idx, (metric, lab, color) in enumerate([("accuracy","Accuracy","#3b6fa0"),
                                               ("balanced_accuracy","Balanced accuracy","#c98234")]):
        values = [100*results["models"][m][metric] for m in MODELS]
        bars = ax.bar(x + (idx-.5)*w, values, width=w, label=lab, color=color)
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_xticks(x, MODELS)
    ax.set_ylim(0,100); ax.set_ylabel("Score (%)")
    ax.set_title("Next-day direction prediction on held-out 2024–2025 data", weight="bold")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out/"02_model_comparison.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    rows=results["per_regime"]; x=np.arange(3); w=.24
    for k,(name,color) in enumerate(zip(MODELS,["#a1a7b0","#3b6fa0","#16805d"])):
        vals=[100*r["models"][name]["accuracy"] if r["n"] else np.nan for r in rows]
        b=ax.bar(x+(k-1)*w,vals,w,label=name,color=color)
        ax.bar_label(b,labels=[f'{v:.1f}%' if np.isfinite(v) else "" for v in vals],fontsize=8,padding=2)
    ax.set_xticks(x,[r["regime"]+f'\n(n={r["n"]:,})' for r in rows]); ax.set_ylim(0,100); ax.set_xlim(-.5,2.5)
    for i,r in enumerate(rows):
        if not r["n"]: ax.text(i,46,"No test days",ha="center",color="#666666",style="italic")
    ax.set_ylabel("Accuracy (%)"); ax.set_title("Performance by market condition (held-out data)",weight="bold")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=3,fontsize=9)
    fig.tight_layout(); fig.savefig(out/"04_accuracy_by_regime.png"); plt.close(fig)

    fig, axs=plt.subplots(1,3,figsize=(11,3.8))
    vmax=max(max(max(row) for row in results["models"][n]["confusion_matrix"]) for n in MODELS)
    for ax,name in zip(axs,MODELS):
        cm=np.array(results["models"][name]["confusion_matrix"])
        ax.imshow(cm,vmin=0,vmax=vmax,cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>vmax/2 else "black")
        ax.set_xticks([0,1],["Not up","Up"]); ax.set_yticks([0,1],["Not up","Up"])
        ax.set_xlabel("Predicted"); ax.set_title(name)
    axs[0].set_ylabel("Actual")
    fig.suptitle("What each model gets right and wrong",weight="bold")
    fig.tight_layout(); fig.savefig(out/"03_confusion_matrices.png"); plt.close(fig)

def run(csv_path, out):
    train, test, audit=load_data(csv_path)
    choices=validation(train)
    tr_regime, te_regime=fit_clusters(train,test)
    clusters=summarize_clusters(train,tr_regime)
    preds={"Always up":np.full(len(test), int(train.target.mode().iloc[0]))}
    for name, a,b in [(MODELS[1],None,None),(MODELS[2],tr_regime,te_regime)]:
        opts={k:v for k,v in choices[name].items() if k != "mean_cv_balanced_accuracy"}
        model=DecisionTreeClassifier(**opts,random_state=SEED)
        model.fit(matrix(train,a),train.target)
        preds[name]=model.predict(matrix(test,b))
    metrics={name:rate(test.target,p) for name,p in preds.items()}
    # Secondary check: hold tree settings fixed at the regular tree's training-only
    # selected settings. This is diagnostic, not a replacement for the primary test.
    fixed_opts={k:v for k,v in choices[MODELS[1]].items() if k != "mean_cv_balanced_accuracy"}
    matched=DecisionTreeClassifier(**fixed_opts,random_state=SEED)
    matched.fit(matrix(train,tr_regime),train.target)
    sensitivity={"settings":fixed_opts,
                 "identical_test_predictions":bool(np.array_equal(matched.predict(matrix(test,te_regime)), preds[MODELS[1]])),
                 "cluster_split_nodes":int(np.sum(matched.tree_.feature >= len(FEATURES))),
                 "cluster_enhanced_with_regular_settings":rate(test.target,matched.predict(matrix(test,te_regime)))}
    per_regime=[]
    for c,name in enumerate(REGIMES):
        mask=te_regime==c
        per_regime.append({"regime":name,"n":int(mask.sum()),
              "up":int(test.target.to_numpy()[mask].sum()),
              "models":{m: {"accuracy":float(accuracy_score(test.target.to_numpy()[mask],p[mask]))}
                        for m,p in preds.items()} if mask.any() else {}})
    results={"audit":audit,"clusters":clusters,"validation":choices,
             "models":metrics,"per_regime":per_regime,"matched_settings_check":sensitivity}
    out.mkdir(exist_ok=True,parents=True)
    (out/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    plot_results(results,out)
    print(json.dumps(results,indent=2,allow_nan=False))
    return results

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path,default=Path("fredgraph.csv"))
    parser.add_argument("--download",action="store_true",help="Download from FRED before analysis")
    parser.add_argument("--out",type=Path,default=Path("results"))
    args=parser.parse_args()
    if args.download:
        with urllib.request.urlopen(URL,timeout=45) as response:
            args.csv.write_bytes(response.read())
    run(args.csv,args.out)
