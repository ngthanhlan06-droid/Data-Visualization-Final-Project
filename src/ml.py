"""Hàm dùng chung cho mô hình: mô hình, CV, chỉ số."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             precision_score, recall_score, brier_score_loss)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from config import SEED, N_FOLDS, TARGET


class MarginLookup(BaseEstimator, ClassifierMixin):
    """Luật theo miền kiến thức (không phải ML): dự đoán lỗ nếu Discount > biên niêm yết đã học
    cho sản phẩm đó trong TẬP TRAIN (sản phẩm lạ: dùng trung vị của Sub-Category).
    Cột 'ListMargin' chỉ được dùng trong fit (từ tập train), KHÔNG dùng khi predict."""
    is_rule = True

    def fit(self, X, y=None):
        m = X["ListMargin"]
        self.prod_ = m.groupby(X["Product ID"]).mean()
        self.sub_ = m.groupby(X["Sub-Category"]).median()
        self.glob_ = m.median()
        self.classes_ = np.array([0, 1])
        return self

    def margin_hat(self, X):
        s = X["Sub-Category"].map(self.sub_).fillna(self.glob_)
        return X["Product ID"].map(self.prod_).fillna(s)

    def predict_proba(self, X):
        z = (X["Discount"] - self.margin_hat(X)).values - 1e-6
        p = 1 / (1 + np.exp(-z / 0.02))
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_models(num, cat, n_trees=300, with_lookup=False):
    oh = OneHotEncoder(handle_unknown="ignore")
    lin = ColumnTransformer([("n", StandardScaler(), num), ("c", oh, cat)])
    tre = ColumnTransformer([("n", "passthrough", num), ("c", oh, cat)])
    m = {
        "Dummy": Pipeline([("p", tre), ("m", DummyClassifier(strategy="prior"))]),
        "LogReg": Pipeline([("p", lin), ("m", LogisticRegression(
            max_iter=2000, random_state=SEED))]),
        "Tree": Pipeline([("p", tre), ("m", DecisionTreeClassifier(
            max_depth=5, random_state=SEED))]),
        "RF": Pipeline([("p", tre), ("m", RandomForestClassifier(
            n_estimators=n_trees, min_samples_leaf=3,
            n_jobs=1, random_state=SEED))]),
    }
    if with_lookup:
        m["Lookup"] = MarginLookup()
    return m


def splitter(n=N_FOLDS):
    return StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED)


def _metrics(name, k, y, p, rule):
    pred = (p >= 0.5).astype(int)
    return dict(model=name, fold=k, AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p),
                F1=f1_score(y, pred), Precision=precision_score(y, pred, zero_division=0),
                Recall=recall_score(y, pred),
                Brier=np.nan if rule else brier_score_loss(y, p))


def run_cv(df, models, cols, groups, cv=None, y_col=TARGET):
    """CV có nhóm. Trả về (bảng chỉ số theo fold, dict xác suất out-of-fold)."""
    cv = cv or splitter()
    X, y = df[cols], df[y_col].values
    oof = {k: np.zeros(len(df)) for k in models}
    rows = []
    for name, model in models.items():
        for k, (tr, te) in enumerate(cv.split(X, y, groups)):
            mm = clone(model).fit(X.iloc[tr], y[tr])
            p = mm.predict_proba(X.iloc[te])[:, 1]
            oof[name][te] = p
            rows.append(_metrics(name, k, y[te], p, getattr(model, "is_rule", False)))
    return pd.DataFrame(rows), oof


def summarise(res, order=None):
    s = res.groupby("model").agg(["mean", "std"]).drop(columns="fold")
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.loc[order] if order else s
