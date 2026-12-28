import json
from pathlib import Path
import warnings

from catboost import CatBoostClassifier, Pool
import joblib
from lightgbm import LGBMClassifier, early_stopping
import numba as nb
import numpy as np
import optuna
import polars as pl
from rich import print
from scipy.optimize import minimize
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection._split import _BaseKFold
from xgboost import XGBClassifier

from .config import DEFAULT_FEATURES

warnings.filterwarnings('ignore', category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class PurgedEmbargoSplit(_BaseKFold):
    """Purged K-Fold cross-validation with post-test embargo buffer (AFML Ch. 7.4, Snippet 7.3)."""

    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.005) -> None:
        super().__init__(n_splits=n_splits, shuffle=False, random_state=None)
        self.embargo_pct = embargo_pct

    def split(self, X: pl.DataFrame, y: np.ndarray | None = None, groups: np.ndarray | None = None):
        if groups is None:
            raise ValueError('Groups must be provided to isolate contiguous time blocks.')

        if ('t' not in X.columns) or ('t1' not in X.columns):
            raise ValueError("DataFrame must contain 't' and 't1' barrier timestamps.")

        t0 = X['t'].to_numpy()
        t1 = X['t1'].to_numpy()

        unique_groups = np.unique(groups)
        n_groups = len(unique_groups)
        group_splits = np.array_split(np.arange(n_groups), self.n_splits)
        embargo_step = (np.max(t0) - np.min(t0)) * self.embargo_pct

        for fold_idx in range(self.n_splits):
            test_groups = unique_groups[group_splits[fold_idx]]
            test_mask = np.isin(groups, test_groups)
            test_indices = np.where(test_mask)[0]

            if len(test_indices) == 0:
                continue

            test_t1_max = t1[test_indices].max()
            embargo_limit = test_t1_max + embargo_step

            train_indices = np.where(~test_mask)[0]
            valid_train_mask = _compute_mask(
                t0[train_indices],
                t1[train_indices],
                t0[test_indices],
                t1[test_indices],
                test_t1_max,
                embargo_limit,
            )
            yield train_indices[valid_train_mask].ravel(), test_indices.ravel()


@nb.njit(fastmath=True)
def _compute_mask(
    train_t0: np.ndarray,
    train_t1: np.ndarray,
    test_t0: np.ndarray,
    test_t1: np.ndarray,
    test_t1_max: float,
    embargo_limit: float,
) -> np.ndarray:
    """Purge training intervals overlapping test intervals and apply embargo window."""
    n_train = len(train_t0)
    n_test = len(test_t0)
    valid_mask = np.ones(n_train, dtype=nb.boolean)

    for i in range(n_train):
        if test_t1_max < train_t0[i] <= embargo_limit:
            valid_mask[i] = False
            continue
        for j in range(n_test):
            if (train_t0[i] <= test_t1[j]) and (train_t1[i] >= test_t0[j]):
                valid_mask[i] = False
                break
    return valid_mask


def _build_classifier(name: str, params: dict | None = None):
    p = params or {}
    if name == 'lgb':
        return LGBMClassifier(**{
            'objective': 'binary',
            'metric': 'binary_logloss',
            'n_estimators': 1200,
            'learning_rate': 0.02,
            'num_leaves': 15,
            'max_depth': 4,
            'min_child_samples': 50,
            'subsample': 0.8,
            'subsample_freq': 1,
            'colsample_bytree': 0.7,
            'reg_alpha': 1.0,
            'reg_lambda': 5.0,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1,
            **p,
        })
    if name == 'xgb':
        return XGBClassifier(**{
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'tree_method': 'hist',
            'n_estimators': 1200,
            'learning_rate': 0.02,
            'max_depth': 4,
            'min_child_weight': 20.0,
            'subsample': 0.8,
            'colsample_bytree': 0.7,
            'reg_alpha': 0.1,
            'reg_lambda': 2.0,
            'early_stopping_rounds': 50,
            'random_state': 42,
            **p,
        })
    if name == 'cat':
        return CatBoostClassifier(**{
            'loss_function': 'Logloss',
            'eval_metric': 'Logloss',
            'iterations': 1500,
            'bootstrap_type': 'Bernoulli',
            'allow_writing_files': False,
            'learning_rate': 0.025,
            'depth': 4,
            'l2_leaf_reg': 5.0,
            'subsample': 0.8,
            'random_seed': 42,
            'verbose': 0,
            **p,
        })
    raise ValueError(f'Unknown model: {name}')


def _fit_fold(name: str, clf, X_tr, y_tr, w_tr, X_va, y_va) -> np.ndarray:
    if name == 'lgb':
        clf.fit(
            X_tr,
            y_tr,
            sample_weight=w_tr,
            eval_X=X_va,
            eval_y=y_va,
            callbacks=[early_stopping(50, verbose=False)],
        )
        return clf.predict_proba(X_va)[:, 1]
    if name == 'xgb':
        clf.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_va, y_va)], verbose=False)
        return clf.predict_proba(X_va)[:, 1]
    va_pool = Pool(X_va, y_va)
    clf.fit(Pool(X_tr, y_tr, weight=w_tr), eval_set=va_pool, early_stopping_rounds=50, verbose=False)
    return clf.predict_proba(va_pool)[:, 1]



def _prepare_xy(dataset: pl.DataFrame, features: list[str] | None, n_splits: int, fee_rate: float = 0.0011):
    feats = [c for c in (features or DEFAULT_FEATURES) if c in dataset.columns]
    X_df = dataset.select(feats + ['t', 't1'])
    X_np = dataset.select(feats).to_numpy()
    if 'meta_label' in dataset.columns:
        y = dataset['meta_label'].to_numpy().astype(np.int32)
    else:
        y = ((dataset['ret'].to_numpy().astype(np.float64) - fee_rate) > 0.0).astype(np.int32)
    w = dataset['sample_weight'].to_numpy() if 'sample_weight' in dataset.columns else None
    groups = np.concatenate([
        np.full(len(idx), i) for i, idx in enumerate(np.array_split(np.arange(len(dataset)), n_splits))
    ])
    return feats, X_df, X_np, y, w, groups


def objective(
    trial: optuna.Trial,
    model: str,
    X_df: pl.DataFrame,
    X_np: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None,
    groups: np.ndarray,
    n_splits: int = 5,
    metric: str = 'logloss',
) -> float:
    if model == 'lgb':
        p = {
            'learning_rate': trial.suggest_float('learning_rate', 0.008, 0.05, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 7, 31),
            'max_depth': trial.suggest_int('max_depth', 3, 6),
            'min_child_samples': trial.suggest_int('min_child_samples', 30, 200),
            'subsample': trial.suggest_float('subsample', 0.6, 0.95),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 0.95),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 15.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.5, 25.0, log=True),
        }
    elif model == 'xgb':
        p = {
            'learning_rate': trial.suggest_float('learning_rate', 0.008, 0.05, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 6),
            'min_child_weight': trial.suggest_float('min_child_weight', 5.0, 100.0, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 0.95),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 0.95),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 1.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 15.0, log=True),
        }
    else:
        p = {
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.06, log=True),
            'depth': trial.suggest_int('depth', 3, 6),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1.0, 30.0, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 0.95),
        }

    fold_scores = []
    for tr, va in PurgedEmbargoSplit(n_splits=n_splits).split(X_df, y, groups):
        preds = _fit_fold(
            model,
            _build_classifier(model, p),
            X_np[tr],
            y[tr],
            w[tr] if w is not None else None,
            X_np[va],
            y[va],
        )
        if metric == 'auc':
            fold_scores.append(float(roc_auc_score(y[va], preds)))
        else:
            fold_scores.append(-float(log_loss(y[va], np.clip(preds, 1e-6, 1 - 1e-6), sample_weight=w[va] if w is not None else None)))

    return float(np.mean(fold_scores))


def run_optuna_tuning(
    dataset: pl.DataFrame,
    features: list[str] | None = None,
    n_trials: int = 20,
    n_splits: int = 5,
    metric: str = 'logloss',
    cache_path: str | Path | None = None,
    force: bool = False,
) -> dict:
    """Tune binary Meta-Labeling classifiers using Purged Embargo K-Fold CV."""
    if cache_path and Path(cache_path).exists() and not force:
        return json.loads(Path(cache_path).read_text(encoding='utf-8'))

    _, X_df, X_np, y, w, groups = _prepare_xy(dataset, features, n_splits)
    best_params = {}
    for name in ('lgb', 'xgb', 'cat'):
        study = optuna.create_study(direction='maximize')
        study.optimize(
            lambda t: objective(t, name, X_df, X_np, y, w, groups, n_splits, metric),
            n_trials=n_trials,
            show_progress_bar=True,
        )
        best_params[name] = study.best_params
        print(f'[Optuna {name.upper()}] Best Score ({metric.upper()}): {study.best_value:.4f}')

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(json.dumps(best_params, indent=4), encoding='utf-8')
    return best_params


def train_meta_ensemble(
    dataset: pl.DataFrame,
    features: list[str] | None = None,
    n_splits: int = 5,
    params_dict: dict | None = None,
    fee_rate: float = 0.0011,
) -> tuple[np.ndarray, dict]:
    """
    Train out-of-fold binary Meta-Labeling ensemble (LightGBM + XGBoost + CatBoost)
    weighted by sample uniqueness and blended via log-loss minimization (AFML Ch. 3.6 & 6).
    """
    feats, X_df, X_np, y, w, groups = _prepare_xy(dataset, features, n_splits, fee_rate=fee_rate)
    net_ret = dataset['ret'].to_numpy().astype(np.float64) - fee_rate
    p_custom = params_dict or {}
    names = ('lgb', 'xgb', 'cat')
    oofs = {m: np.zeros(len(dataset), dtype=np.float64) for m in names}
    models = {m: [] for m in names}

    for tr, va in PurgedEmbargoSplit(n_splits=n_splits).split(X_df, y, groups):
        for m in names:
            clf = _build_classifier(m, p_custom.get(m))
            pred_va = _fit_fold(m, clf, X_np[tr], y[tr], w[tr] if w is not None else None, X_np[va], y[va])
            oofs[m][va] = pred_va
            models[m].append(clf)

    mat = np.column_stack([oofs[m] for m in names])
    res = minimize(
        lambda wt: log_loss(y, np.clip(mat @ wt, 1e-6, 1 - 1e-6), sample_weight=w),
        [1 / 3] * 3,
        bounds=[(0.15, 0.7)] * 3,
        constraints={'type': 'eq', 'fun': lambda wt: np.sum(wt) - 1},
    )
    weights = tuple(float(x) for x in res.x / np.sum(res.x))
    oof_blend = mat @ np.array(weights)

    print(f"{'Model':8s} | {'ROC-AUC':>8} | {'LogLoss':>8} | {'Top10% Ret':>10} | {'Precision@90':>12}")
    print('-' * 60)
    for label, p in [
        ('LGB', oofs['lgb']),
        ('XGB', oofs['xgb']),
        ('CAT', oofs['cat']),
        ('BLEND', oof_blend),
    ]:
        auc = float(roc_auc_score(y, p))
        ll = float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), sample_weight=w))
        q90 = np.percentile(p, 90)
        top10_ret = float(np.mean(net_ret[p >= q90]) * 100)
        prec90 = float(np.mean(y[p >= q90]) * 100)
        print(f'{label:8s} | {auc:8.4f} | {ll:8.4f} | {top10_ret:+9.3f}% | {prec90:11.1f}%')

    print(f'Weights -> LGB: {weights[0]:.2f} | XGB: {weights[1]:.2f} | CAT: {weights[2]:.2f}')
    return oof_blend, {'models': models, 'features': feats, 'weights': weights, 'task': 'meta_classification'}


def predict_meta_ensemble(df_new: pl.DataFrame, artifacts: dict) -> np.ndarray:
    """Predict calibrated Meta-Labeling success probability p in [0, 1]."""
    X_np = df_new.select(artifacts['features']).fill_null(0.0).to_numpy()
    preds = [
        np.mean([m.predict_proba(X_np)[:, 1] for m in artifacts['models'][k]], axis=0)
        for k in ('lgb', 'xgb', 'cat')
    ]
    return np.array(artifacts['weights']) @ np.vstack(preds)


def save_ensemble(artifacts: dict, path: str | Path, extra_meta: dict | None = None) -> None:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    meta_path = p / 'meta.json'

    joblib.dump(artifacts['models'], p / 'models.joblib')

    meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
    meta.update({
        'features': artifacts['features'],
        'weights': list(artifacts['weights']),
        'task': artifacts.get('task', 'meta_classification'),
    })
    if extra_meta:
        meta.update(extra_meta)
    meta_path.write_text(json.dumps(meta, indent=4, ensure_ascii=False), encoding='utf-8')


def load_ensemble(path: str | Path) -> dict:
    p = Path(path)
    meta = json.loads((p / 'meta.json').read_text(encoding='utf-8'))
    return {
        'models': joblib.load(p / 'models.joblib'),
        'features': meta['features'],
        'weights': tuple(meta['weights']),
        'task': meta.get('task', 'meta_classification'),
    }


def get_feature_importance(artifacts: dict) -> pl.DataFrame:
    imps = {}
    for k, attr in [('lgb', 'feature_importances_'), ('xgb', 'feature_importances_'), ('cat', 'get_feature_importance')]:
        arr = np.mean(
            [getattr(m, attr)() if callable(getattr(m, attr)) else getattr(m, attr) for m in artifacts['models'][k]],
            axis=0,
        )
        imps[k] = arr / (np.sum(arr) + 1e-8)
    mean_imp = (imps['lgb'] + imps['xgb'] + imps['cat']) / 3.0
    return pl.DataFrame({'feature': artifacts['features'], 'mean': mean_imp, **imps}).sort('mean', descending=True)
