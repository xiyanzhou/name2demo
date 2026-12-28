"""Offline linear (L-BFGS-B) and residual GBDT (LightGBM -> FlatTree) trainers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix


def softmax_f64(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z_max = np.max(z, axis=-1, keepdims=True)
    e = np.exp(z - z_max)
    return e / np.sum(e, axis=-1, keepdims=True)


def log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z_max = np.max(z, axis=-1, keepdims=True)
    s = z - z_max
    return s - np.log(np.sum(np.exp(s), axis=-1, keepdims=True))


def sigmoid_f64(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


@dataclass
class SparseDenseLinearModel:
    num_buckets: int
    dense_dim: int
    num_classes: int
    w_sparse: np.ndarray
    w_dense: np.ndarray
    bias: np.ndarray

    def predict_logits(
        self,
        offsets: np.ndarray,
        indices: np.ndarray,
        values: np.ndarray,
        dense: np.ndarray,
    ) -> np.ndarray:
        n = len(offsets) - 1
        x_sp = csr_matrix((values.astype(np.float64), indices, offsets), shape=(n, self.num_buckets))
        out = (
            x_sp @ self.w_sparse.astype(np.float64)
            + dense.astype(np.float64) @ self.w_dense.astype(np.float64)
            + self.bias.astype(np.float64)[None, :]
        )
        return out if self.num_classes > 1 else out[:, 0]


def fit_sparse_dense_logreg(
    offsets: np.ndarray,
    indices: np.ndarray,
    values: np.ndarray,
    dense: np.ndarray,
    targets: np.ndarray,
    sample_weights: np.ndarray,
    *,
    num_buckets: int,
    l2_sparse: float = 1e-5,
    l2_dense: float = 1e-4,
    max_iter: int = 200,
    lbfgs_m: int = 20,
    tol: float = 1e-7,
    verbose: bool = True,
    name: str = "logreg",
) -> SparseDenseLinearModel:
    n = len(offsets) - 1
    x_sp = csr_matrix((values.astype(np.float64), indices, offsets), shape=(n, num_buckets))
    x_sp_t = x_sp.T.tocsr()
    dense64 = np.asarray(dense, dtype=np.float64)
    dense64_t = np.ascontiguousarray(dense64.T)
    d = dense64.shape[1]

    y = np.asarray(targets, dtype=np.float64)
    is_binary = y.ndim == 1
    c = 1 if is_binary else y.shape[1]
    if is_binary:
        y = y[:, None]

    w = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
    w_norm = w / max(float(np.sum(w)), 1e-12)

    n_sp = num_buckets * c
    n_dn = d * c
    theta0 = np.zeros(n_sp + n_dn + c, dtype=np.float64)
    if is_binary:
        p_pos = float(np.clip(np.sum(w_norm * y[:, 0]), 1e-4, 1.0 - 1e-4))
        theta0[n_sp + n_dn] = math.log(p_pos / (1.0 - p_pos))
    else:
        p_cls = np.clip(np.sum(w_norm[:, None] * y, axis=0), 1e-4, 1.0)
        p_cls /= p_cls.sum()
        theta0[n_sp + n_dn :] = np.log(p_cls) - np.mean(np.log(p_cls))

    eval_count = [0]

    def loss_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        ws = vec[:n_sp].reshape(num_buckets, c)
        wd = vec[n_sp : n_sp + n_dn].reshape(d, c)
        b = vec[n_sp + n_dn :]
        logits = x_sp @ ws + dense64 @ wd + b[None, :]

        if is_binary:
            z = logits[:, 0]
            bce = np.maximum(z, 0.0) - z * y[:, 0] + np.log1p(np.exp(-np.abs(z)))
            data_loss = float(np.sum(w_norm * bce))
            diff = (w_norm * (sigmoid_f64(z) - y[:, 0]))[:, None]
        else:
            lsm = log_softmax_f64(logits)
            data_loss = float(np.sum(w_norm * (-np.sum(y * lsm, axis=-1))))
            diff = w_norm[:, None] * (np.exp(lsm) - y)

        reg = 0.5 * l2_sparse * float(np.sum(ws * ws)) + 0.5 * l2_dense * float(np.sum(wd * wd))
        g = np.empty_like(vec)
        g[:n_sp] = (x_sp_t @ diff + l2_sparse * ws).ravel()
        g[n_sp : n_sp + n_dn] = (dense64_t @ diff + l2_dense * wd).ravel()
        g[n_sp + n_dn :] = np.sum(diff, axis=0)

        eval_count[0] += 1
        if verbose and (eval_count[0] == 1 or eval_count[0] % 40 == 0):
            print(f"[{name}] eval={eval_count[0]:3d} loss={data_loss + reg:.6f} ||g||_inf={np.max(np.abs(g)):.3e}", flush=True)
        return data_loss + reg, g

    res = minimize(
        loss_and_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "maxcor": lbfgs_m, "ftol": 1e-10, "gtol": tol},
    )

    ws = res.x[:n_sp].reshape(num_buckets, c)
    wd = res.x[n_sp : n_sp + n_dn].reshape(d, c)
    b = res.x[n_sp + n_dn :]
    if verbose:
        print(f"[{name}] nit={res.nit} loss={res.fun:.6f}", flush=True)
    return SparseDenseLinearModel(
        num_buckets=num_buckets,
        dense_dim=d,
        num_classes=c,
        w_sparse=ws.astype(np.float32),
        w_dense=wd.astype(np.float32),
        bias=b.astype(np.float32),
    )


@dataclass
class FlatTree:
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray

    def predict_batch(self, x: np.ndarray) -> np.ndarray:
        nodes = np.zeros(x.shape[0], dtype=np.int32)
        feat, thr, left, right = self.feature, self.threshold, self.left, self.right
        while True:
            f_idx = feat[nodes]
            active = f_idx >= 0
            if not np.any(active):
                break
            rows = np.flatnonzero(active)
            an = nodes[rows]
            go_left = x[rows, f_idx[rows]] <= thr[an]
            nodes[rows] = np.where(go_left, left[an], right[an])
        return self.value[nodes].astype(np.float64)

    def predict_one(self, x: np.ndarray) -> float:
        node = 0
        while True:
            f = int(self.feature[node])
            if f < 0:
                return float(self.value[node])
            node = int(self.left[node]) if float(x[f]) <= float(self.threshold[node]) else int(self.right[node])


@dataclass
class CompactGBDT:
    num_classes: int
    learning_rate: float
    trees: list[list[FlatTree]] = field(default_factory=list)

    def predict_delta(self, x: np.ndarray) -> np.ndarray:
        x32 = np.asarray(x, dtype=np.float32)
        out = np.zeros((x32.shape[0], self.num_classes), dtype=np.float64)
        for rnd in self.trees:
            for k in range(self.num_classes):
                out[:, k] += rnd[k].predict_batch(x32)
        return out if self.num_classes > 1 else out[:, 0]

    def predict_delta_one(self, x: np.ndarray) -> np.ndarray | float:
        out = np.zeros(self.num_classes, dtype=np.float64)
        for rnd in self.trees:
            for k in range(self.num_classes):
                out[k] += rnd[k].predict_one(x)
        return out if self.num_classes > 1 else float(out[0])


def _lgb_tree_dict_to_flat(tree_struct: dict[str, Any]) -> FlatTree:
    feat_list: list[int] = []
    thr_list: list[float] = []
    left_list: list[int] = []
    right_list: list[int] = []
    val_list: list[float] = []

    def _visit(node: dict[str, Any]) -> int:
        nid = len(feat_list)
        if "split_feature" not in node:
            feat_list.append(-1)
            thr_list.append(0.0)
            left_list.append(0)
            right_list.append(0)
            val_list.append(float(node["leaf_value"]))
            return nid
        if node.get("decision_type", "<=") != "<=":
            raise ValueError(f"Unsupported LightGBM decision_type {node.get('decision_type')!r}")
        feat_list.append(int(node["split_feature"]))
        thr_list.append(float(np.float32(node["threshold"])))
        left_list.append(0)
        right_list.append(0)
        val_list.append(0.0)
        left_list[nid] = _visit(node["left_child"])
        right_list[nid] = _visit(node["right_child"])
        return nid

    _visit(tree_struct)
    return FlatTree(
        feature=np.asarray(feat_list, dtype=np.int16),
        threshold=np.asarray(thr_list, dtype=np.float32),
        left=np.asarray(left_list, dtype=np.uint16),
        right=np.asarray(right_list, dtype=np.uint16),
        value=np.asarray(val_list, dtype=np.float32),
    )


def fit_residual_gbdt(
    x_train: np.ndarray,
    base_margin_train: np.ndarray,
    targets_train: np.ndarray,
    weights_train: np.ndarray,
    *,
    x_val: np.ndarray | None = None,
    base_margin_val: np.ndarray | None = None,
    targets_val: np.ndarray | None = None,
    weights_val: np.ndarray | None = None,
    n_rounds: int = 80,
    learning_rate: float = 0.06,
    max_depth: int = 4,
    num_leaves: int = 16,
    l2_reg: float = 12.0,
    min_child_hess: float = 40.0,
    min_gain: float = 1e-4,
    subsample: float = 0.8,
    colsample: float = 0.8,
    max_bins: int = 127,
    early_stopping_rounds: int = 15,
    seed: int = 42,
    name: str = "gbdt",
    verbose: bool = True,
) -> CompactGBDT:
    x_tr = np.asarray(x_train, dtype=np.float32)
    n = x_tr.shape[0]
    y_tr = np.asarray(targets_train, dtype=np.float64)
    is_binary = y_tr.ndim == 1
    c = 1 if is_binary else y_tr.shape[1]

    w_tr = np.asarray(weights_train, dtype=np.float64).reshape(-1)
    w_tr = w_tr * (n / max(float(np.sum(w_tr)), 1e-12))

    bm_tr = np.asarray(base_margin_train, dtype=np.float64)
    if is_binary and bm_tr.ndim == 2:
        bm_tr = bm_tr[:, 0]
    init_tr = bm_tr.copy() if is_binary else bm_tr.ravel(order="F")

    has_val = x_val is not None and targets_val is not None and base_margin_val is not None
    if has_val:
        x_va = np.asarray(x_val, dtype=np.float32)
        y_va = np.asarray(targets_val, dtype=np.float64)
        w_va = np.ones(len(x_va), dtype=np.float64) if weights_val is None else np.asarray(weights_val, dtype=np.float64)
        w_va_norm = w_va / max(float(np.sum(w_va)), 1e-12)
        bm_va = np.asarray(base_margin_val, dtype=np.float64)
        if is_binary and bm_va.ndim == 2:
            bm_va = bm_va[:, 0]
        init_va = bm_va.copy() if is_binary else bm_va.ravel(order="F")

    def _loss(m: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        wn = w / max(float(np.sum(w)), 1e-12)
        if is_binary:
            return float(np.sum(wn * (np.maximum(m, 0.0) - m * y + np.log1p(np.exp(-np.abs(m))))))
        return float(np.sum(wn * (-np.sum(y * log_softmax_f64(m), axis=-1))))

    if is_binary:
        def _fobj(preds: np.ndarray, _ds: lgb.Dataset):
            p = sigmoid_f64(preds)
            return w_tr * (p - y_tr), np.maximum(w_tr * p * (1.0 - p), 1e-6 * w_tr)

        def _feval(preds: np.ndarray, _ds: lgb.Dataset):
            return ("soft_bce", _loss(preds, y_va, w_va_norm), False)
    else:
        def _fobj(preds: np.ndarray, _ds: lgb.Dataset):
            p = softmax_f64(preds.reshape(n, c, order="F"))
            g = (w_tr[:, None] * (p - y_tr)).ravel(order="F")
            h = np.maximum(w_tr[:, None] * p * (1.0 - p), 1e-6 * w_tr[:, None]).ravel(order="F")
            return g, h

        def _feval(preds: np.ndarray, _ds: lgb.Dataset):
            return ("soft_ce", _loss(preds.reshape(len(x_va), c, order="F"), y_va, w_va_norm), False)

    dtrain = lgb.Dataset(x_tr, label=np.zeros(n, dtype=np.float32), init_score=init_tr, free_raw_data=False)
    valid_sets = [lgb.Dataset(x_va, label=np.zeros(len(x_va), dtype=np.float32), init_score=init_va, reference=dtrain, free_raw_data=False)] if has_val else None

    params: dict[str, Any] = {
        "objective": _fobj,
        "num_class": c,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "num_leaves": num_leaves,
        "lambda_l2": l2_reg,
        "min_sum_hessian_in_leaf": min_child_hess,
        "min_gain_to_split": min_gain,
        "subsample": subsample,
        "subsample_freq": 1,
        "feature_fraction": colsample,
        "max_bin": max_bins,
        "seed": seed,
        "n_jobs": -1,
        "verbose": -1,
        "boost_from_average": False,
    }

    callbacks = []
    if has_val and early_stopping_rounds > 0:
        callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))
    if verbose:
        callbacks.append(lgb.log_evaluation(period=15))

    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=n_rounds,
        valid_sets=valid_sets,
        valid_names=["val"] if has_val else None,
        feval=_feval if has_val else None,
        callbacks=callbacks,
    )

    best_iter = booster.best_iteration if (has_val and booster.best_iteration and booster.best_iteration > 0) else n_rounds
    tree_infos = booster.dump_model(num_iteration=best_iter)["tree_info"]
    rounds = [[_lgb_tree_dict_to_flat(tree_infos[r * c + k]["tree_structure"]) for k in range(c)] for r in range(best_iter)]
    model = CompactGBDT(num_classes=c, learning_rate=learning_rate, trees=rounds)

    check_x = x_va[:2000] if has_val else x_tr[:2000]
    max_diff = float(np.max(np.abs(booster.predict(check_x, raw_score=True, num_iteration=best_iter) - model.predict_delta(check_x))))
    if max_diff > 5e-4:
        raise RuntimeError(f"LightGBM -> FlatTree parity diff too large: {max_diff}")
    if verbose:
        print(f"[{name}] {best_iter} rounds ({best_iter * c} trees), parity max_diff={max_diff:.2e}", flush=True)
    return model
