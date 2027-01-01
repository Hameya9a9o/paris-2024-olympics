"""Medal predictor: will this athlete win a medal in this discipline?

Two precautions keep the scores honest:
* Team-mates share one result, so every split is grouped by country x discipline.
* Country / discipline medal rates are computed from training rows only, and for the
  training rows themselves from *other* groups, so an athlete's own result never leaks in.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = {
    "age": "Age", "female": "Gender", "height": "Height", "n_events": "Number of events entered",
    "delegation": "Size of the national delegation", "team_in_discipline": "National squad in this discipline",
    "field": "Athletes competing in the discipline", "nations": "Nations competing in the discipline",
    "country_rate": "Country's medal record (Paris 2024)", "discipline_rate": "Medal odds in this discipline",
}
FEATURES = list(LABELS)
SMOOTH = 20.0


def context(entries):
    """Counts known before the Games start (entry lists), used as features and by the app."""
    return {
        "delegation": entries.groupby("country_code")["code"].nunique().to_dict(),
        "team_in_discipline": entries.groupby(["country_code", "discipline"])["code"].nunique().to_dict(),
        "field": entries.groupby("discipline")["code"].nunique().to_dict(),
        "nations": entries.groupby("discipline")["country_code"].nunique().to_dict(),
    }


def base_frame(entries, ctx):
    e = entries
    return pd.DataFrame({
        "age": e["age"].astype(float), "female": e["gender"].eq("Female").astype(float),
        "height": e["height"].astype(float), "n_events": e["events"].map(len).clip(lower=1).astype(float),
        "delegation": e["country_code"].map(ctx["delegation"]).astype(float),
        "team_in_discipline": [float(ctx["team_in_discipline"][k]) for k in zip(e.country_code, e.discipline)],
        "field": e["discipline"].map(ctx["field"]).astype(float),
        "nations": e["discipline"].map(ctx["nations"]).astype(float),
        "country_code": e["country_code"], "discipline": e["discipline"],
    }).reset_index(drop=True)


def groups_of(entries):
    return (entries["country_code"] + "|" + entries["discipline"]).to_numpy()


class RateEncoder:
    """Smoothed medal rate per country and per discipline."""
    COLS = {"country_rate": "country_code", "discipline_rate": "discipline"}

    def fit(self, X, y):
        y = pd.Series(np.asarray(y, float), index=X.index)
        self.prior = float(y.mean())
        self.maps = {}
        for out, col in self.COLS.items():
            g = y.groupby(X[col]).agg(["sum", "count"])
            self.maps[out] = ((g["sum"] + SMOOTH * self.prior) / (g["count"] + SMOOTH)).to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        for out, col in self.COLS.items():
            X[out] = X[col].map(self.maps[out]).fillna(self.prior).astype(float)
        return X[FEATURES]

    def fit_transform_grouped(self, X, y, groups):
        y, out = np.asarray(y), []
        for tr, te in GroupKFold(5).split(X, y, groups):
            out.append(RateEncoder().fit(X.iloc[tr], y[tr]).transform(X.iloc[te]))
        self.fit(X, y)
        return pd.concat(out).loc[X.index]


def make_estimator(kind, params, seed=42):
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                             LogisticRegression(max_iter=2000, **params))
    if kind == "random_forest":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             RandomForestClassifier(random_state=seed, n_jobs=-1, **params))
    if kind == "hist_gb":
        return HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **params)
    raise ValueError(kind)


class MedalModel:
    """Encoder + estimator."""
    def __init__(self, kind, params):
        self.kind, self.params = kind, params

    def fit(self, X, y, groups):
        self.encoder = RateEncoder()
        Z = self.encoder.fit_transform_grouped(X, y, groups)
        self.estimator = make_estimator(self.kind, self.params).fit(Z, y)
        return self

    def proba(self, X):
        return self.estimator.predict_proba(self.encoder.transform(X))[:, 1]


def scores(y, p):
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p)}


class Predictor:
    """What the app loads: fold ensemble, entry-list context and reference data."""
    def __init__(self, models, ctx, background, reference, meta):
        self.models, self.ctx, self.background = models, ctx, background
        self.reference, self.meta = reference, meta

    def row(self, country, discipline, gender, age, height, n_events):
        c = self.ctx
        return pd.DataFrame([{
            "age": float(age), "female": float(gender == "Female"), "height": float(height) if height else np.nan,
            "n_events": float(n_events), "delegation": float(c["delegation"].get(country, 1)),
            "team_in_discipline": float(c["team_in_discipline"].get((country, discipline), 1)),
            "field": float(c["field"][discipline]), "nations": float(c["nations"][discipline]),
            "country_code": country, "discipline": discipline}])

    def predict(self, X):
        """Mean probability and the spread between the models of the ensemble."""
        p = np.array([m.proba(X)[0] for m in self.models])
        return float(p.mean()), float(p.min()), float(p.max())

    def explain(self, X, permutations=24, seed=0):
        """Shapley values by permutation sampling, in probability points.

        Averaged over reference athletes; contributions sum to prediction - average prediction.
        Works for any model type, including the whole ensemble.
        """
        rng, n = np.random.default_rng(seed), len(FEATURES)
        out = np.zeros(n)
        for model in self.models:
            x = model.encoder.transform(X).to_numpy()[0]
            bg = model.encoder.transform(self.background).to_numpy()
            rows, orders = [], []
            for _ in range(permutations):
                order, cur = rng.permutation(n), bg[rng.integers(len(bg))].copy()
                rows.append(cur.copy())
                for j in order:
                    cur[j] = x[j]
                    rows.append(cur.copy())
                orders.append(order)
            p = model.estimator.predict_proba(pd.DataFrame(np.array(rows), columns=FEATURES))[:, 1]
            p = p.reshape(permutations, n + 1)
            for order, path in zip(orders, p):
                out[order] += np.diff(path)
        return dict(zip(FEATURES, out / (permutations * len(self.models))))
