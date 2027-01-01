"""Train, compare and register the medal predictor, tracking everything in W&B.

    python train.py                 # baselines + 20 random-search trials
    python train.py --trials 60     # longer search
    python train.py --wandb-sweep   # same search as a native W&B sweep (needs to be online)
"""
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import wandb
from sklearn.calibration import calibration_curve
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from olympics import tracking
from olympics.data import DATA_DIR, FILES, ROOT, load
from olympics.model import FEATURES, MedalModel, Predictor, base_frame, context, groups_of, scores

OUT = ROOT / "artifacts"
SPACE = {"learning_rate": [0.02, 0.03, 0.05, 0.08, 0.12], "max_iter": [100, 200, 300, 400],
         "max_leaf_nodes": [7, 15, 31], "min_samples_leaf": [20, 40, 80], "l2_regularization": [0.0, 1.0, 5.0, 20.0]}
BASELINES = [("logreg", {}), ("random_forest", {"n_estimators": 300, "min_samples_leaf": 5})]


def cross_validate(kind, params, X, y, groups, run):
    """5-fold grouped CV. Logs per-fold scores and, for boosting, mean train/validation loss curves."""
    folds, oof, curves = [], np.zeros(len(y)), []
    for tr, va in GroupKFold(5).split(X, y, groups):
        model = MedalModel(kind, params).fit(X.iloc[tr], y[tr], groups[tr])
        oof[va] = model.proba(X.iloc[va])
        folds.append(scores(y[va], oof[va]))
        if kind == "hist_gb":
            sides = []
            for idx in (tr, va):
                Z = model.encoder.transform(X.iloc[idx])
                sides.append([log_loss_fast(y[idx], p[:, 1]) for p in model.estimator.staged_predict_proba(Z)])
            curves.append(sides)
    if curves:
        for i, (a, b) in enumerate(np.mean(curves, axis=0).T):
            run.log({"iteration": i + 1, "train/log_loss": a, "val/log_loss": b})
    summary = {f"cv/{k}": float(np.mean([f[k] for f in folds])) for k in folds[0]}
    summary |= {f"cv/{k}_std": float(np.std([f[k] for f in folds])) for k in folds[0]}
    run.log(summary)
    return summary, oof


def log_loss_fast(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--wandb-sweep", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    d = load()
    e = d.entries.dropna(subset=["age"]).reset_index(drop=True)
    ctx, y, groups = context(d.entries), e["medallist"].to_numpy(), groups_of(e)
    X = base_frame(e, ctx)
    print(f"{len(X)} athlete-discipline rows, {y.mean():.1%} medallists")

    # The test groups are set aside once and only touched by the final model.
    dev, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(X, y, groups))
    Xd, yd, gd = X.iloc[dev].reset_index(drop=True), y[dev], groups[dev]

    with tracking.start("dataset", name=f"dataset-{stamp}", group=stamp) as run:
        art = wandb.Artifact("paris-2024-dataset", type="dataset", metadata={
            "rows": len(X), "medal_rate": float(y.mean()), "source": "kaggle piterfm/paris-2024-olympic-summer-games"})
        for n in FILES:
            art.add_file(str(next(DATA_DIR.rglob(f"{n}.csv"))), name=f"{n}.csv")
        run.log_artifact(art)

    results = []

    def trial(kind, params, name, run):
        summary, oof = cross_validate(kind, params, Xd, yd, gd, run)
        results.append({"name": name, "kind": kind, "params": params, **summary})
        print(f"{name:20s} AUC {summary['cv/roc_auc']:.3f}  PR-AUC {summary['cv/pr_auc']:.3f}  "
              f"log-loss {summary['cv/log_loss']:.4f}", flush=True)

    for kind, params in BASELINES:
        with tracking.start("baseline", name=kind, group=stamp, config={"model": kind, **params}) as run:
            trial(kind, params, kind, run)

    if args.wandb_sweep:
        sweep = wandb.sweep({"method": "bayes", "metric": {"name": "cv/log_loss", "goal": "minimize"},
                             "parameters": {k: {"values": v} for k, v in SPACE.items()}},
                            project=tracking.PROJECT, entity=tracking.ENTITY)

        def agent():
            with wandb.init(job_type="sweep", group=stamp) as run:
                trial("hist_gb", dict(run.config), run.name, run)
        wandb.agent(sweep, agent, count=args.trials)
    else:
        rng = np.random.default_rng(42)
        for i in range(args.trials):
            params = {k: rng.choice(v).item() for k, v in SPACE.items()}
            name = f"hist_gb-{i + 1:02d}"
            with tracking.start("sweep", name=name, group=stamp, config={"model": "hist_gb", **params}) as run:
                trial("hist_gb", params, name, run)

    board = pd.DataFrame(results).sort_values("cv/log_loss")
    best = board.iloc[0]
    kind, params = best["kind"], best["params"]
    print("Selected on CV log-loss:", best["name"], params)

    # One model per fold: their average is the prediction, their spread the uncertainty.
    models = [MedalModel(kind, params).fit(Xd.iloc[tr], yd[tr], gd[tr]) for tr, _ in GroupKFold(5).split(Xd, yd, gd)]
    p = np.mean([m.proba(X.iloc[test]) for m in models], axis=0)
    yt = y[test]
    final = scores(yt, p)
    base = log_loss_fast(yt, np.full(len(yt), yd.mean()))
    top = np.argsort(-p)[:max(1, len(p) // 10)]
    frac, pred = calibration_curve(yt, p, n_bins=8, strategy="quantile")
    rng = np.random.default_rng(0)
    imp = {}
    for f in FEATURES:  # permutation importance on the test rows, after encoding
        drop = []
        for m in models:
            Z = m.encoder.transform(X.iloc[test])
            b = scores(yt, m.estimator.predict_proba(Z)[:, 1])["roc_auc"]
            Z[f] = rng.permutation(Z[f].to_numpy())
            drop.append(b - scores(yt, m.estimator.predict_proba(Z)[:, 1])["roc_auc"])
        imp[f] = float(np.mean(drop))

    meta = {"version": stamp, "model": kind, "params": params, "test": final, "test_log_loss_no_model": base,
            "test_rows": len(yt), "train_rows": len(yd), "medal_rate": float(y.mean()),
            "top_decile_precision": float(yt[top].mean()),
            "calibration": {"predicted": pred.tolist(), "observed": frac.tolist()}, "importance": imp,
            "height_coverage": float(X["height"].notna().mean()),
            "leaderboard": json.loads(board.drop(columns="params").to_json(orient="records"))}
    background = Xd.sample(min(300, len(Xd)), random_state=0).reset_index(drop=True)
    joblib.dump(Predictor(models, ctx, background, p, meta), OUT / "model.joblib", compress=3)
    (OUT / "metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    with tracking.start("final-model", name=f"final-{stamp}", group=stamp, config={"model": kind, **params}) as run:
        run.log({f"test/{k}": v for k, v in final.items()} | {"test/top_decile_precision": meta["top_decile_precision"]})
        run.log({"test/roc": wandb.plot.roc_curve(yt, np.c_[1 - p, p], labels=["no medal", "medal"]),
                 "test/pr": wandb.plot.pr_curve(yt, np.c_[1 - p, p], labels=["no medal", "medal"]),
                 "test/importance": wandb.Table(data=sorted(imp.items(), key=lambda t: -t[1]),
                                                columns=["feature", "auc_drop"]),
                 "leaderboard": wandb.Table(dataframe=board.assign(params=board["params"].map(json.dumps)))})
        art = wandb.Artifact(tracking.MODEL_NAME, type="model", metadata={"test": final, "params": params})
        art.add_file(str(OUT / "model.joblib"))
        art.add_file(str(OUT / "metrics.json"))
        run.log_artifact(art, aliases=["latest", "best"])
        if run.settings.mode == "online":
            try:
                run.link_artifact(art, f"wandb-registry-model/{tracking.MODEL_NAME}")
                print("Linked to the W&B Model Registry")
            except Exception as exc:
                print("The model is saved as a W&B artifact, but linking it to the Registry failed:", exc)

    print("Test:", {k: round(v, 4) for k, v in final.items()}, f"| log-loss without a model {base:.4f}",
          f"| top 10% precision {meta['top_decile_precision']:.1%}")


if __name__ == "__main__":
    main()
