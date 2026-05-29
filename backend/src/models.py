import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score, confusion_matrix

try:
    import xgboost as xgb
    XGB = True
except ImportError:
    XGB = False

try:
    import lightgbm as lgb
    LGB = True
except ImportError:
    LGB = False


def _metrics(y_true, y_pred, y_proba):
    return {
        "accuracy":  round(float(accuracy_score(y_true, y_pred)), 4),
        "f1":        round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc":   round(float(roc_auc_score(y_true, y_proba)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "cm":        confusion_matrix(y_true, y_pred).tolist(),
    }


class BaseModel:
    name = "base"
    _model = None

    def fit(self, X_tr, y_tr, X_va=None, y_va=None, progress_cb=None):
        t0 = time.time()
        self._model.fit(X_tr, y_tr)
        self._fit_time = round(time.time() - t0, 2)
        return self

    def predict(self, X):        return self._model.predict(X)
    def predict_proba(self, X):  return self._model.predict_proba(X)

    def evaluate(self, X, y):
        p = self.predict(X)
        pb = self.predict_proba(X)[:, 1]
        return _metrics(y, p, pb)

    @property
    def importances(self):
        m = self._model
        if hasattr(m, "feature_importances_"):
            return m.feature_importances_.tolist()
        if hasattr(m, "coef_"):
            return np.abs(m.coef_[0]).tolist()
        return None


class LogisticModel(BaseModel):
    name = "Logistic Regression"
    def __init__(self): self._model = LogisticRegression(
        C=0.5, max_iter=2000, class_weight="balanced",
        solver="lbfgs", random_state=42)

class RFModel(BaseModel):
    name = "Random Forest"
    def __init__(self): self._model = RandomForestClassifier(
        n_estimators=500,
        max_depth=10,
        min_samples_leaf=15,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1, random_state=42)

class GBModel(BaseModel):
    name = "Gradient Boosting"
    def __init__(self): self._model = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        max_features="sqrt",
        min_samples_leaf=10,
        random_state=42)

if XGB:
    class XGBModel(BaseModel):
        name = "XGBoost"
        def __init__(self):
            self._model = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                             subsample=0.8, colsample_bytree=0.8,
                                             eval_metric="logloss", random_state=42, verbosity=0)
        def fit(self, X_tr, y_tr, X_va=None, y_va=None, progress_cb=None):
            eval_set = [(X_va, y_va)] if X_va is not None else None
            self._model.fit(X_tr, y_tr, eval_set=eval_set, verbose=False)
            return self

if LGB:
    class LGBModel(BaseModel):
        name = "LightGBM"
        def __init__(self):
            self._model = lgb.LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                              class_weight="balanced", random_state=42, verbose=-1)
        def fit(self, X_tr, y_tr, X_va=None, y_va=None, progress_cb=None):
            cb = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
            es = [(X_va, y_va)] if X_va is not None else None
            self._model.fit(X_tr, y_tr, eval_set=es, callbacks=cb if es else None)
            return self


def get_models():
    m = {
        "Logistic Regression": LogisticModel,
        "Random Forest":       RFModel,
        "Gradient Boosting":   GBModel,
    }
    if XGB: m["XGBoost"]  = XGBModel
    if LGB: m["LightGBM"] = LGBModel
    return m
