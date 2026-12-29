"""Offline linear (L-BFGS-B), generative Witten-Bell char-LM, and residual GBDT trainers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from training.features import LM_ALPHABET_SIZE, encode_lm_symbols

LM_MAX_ORDER = 5
LM_POWERS = tuple(LM_ALPHABET_SIZE ** k for k in range(LM_MAX_ORDER + 1))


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
class QuantizedCharNgramLM:
    """Compact exact-key Witten-Bell variable-order character n-gram LM (orders 1..5).

    All n-gram keys (`m in 2..5`) and context keys (`k in 1..4`) are packed losslessly
    into sorted `uint32` arrays (zero hash collisions because `29^5 < 2^25`).
    Log-probabilities `log P_wb(ch | ctx, c)` and backoff weights `log(1 - lambda(ctx, c))`
    are stored as quantized negative log-probabilities in `[0, max_neg_logp]` (`uint8`).
    """

    num_classes: int
    temp: float
    max_neg_logp: float
    unigram_logp: np.ndarray  # float32 (29, C)
    ngram_keys: np.ndarray  # uint32 (N_ng,) sorted
    ngram_nlogp_q: np.ndarray  # uint8 (N_ng, C)
    ctx_keys: np.ndarray  # uint32 (N_ctx,) sorted
    ctx_bo_q: np.ndarray  # uint8 (N_ctx, C)

    def _build_dicts(self) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        ng_d = getattr(self, "_ng_dict", None)
        cx_d = getattr(self, "_cx_dict", None)
        if ng_d is None or cx_d is None:
            scale = -float(self.max_neg_logp) / 255.0
            ng_vals = self.ngram_nlogp_q.astype(np.float64) * scale
            cx_vals = self.ctx_bo_q.astype(np.float64) * scale
            ng_d = {int(k): ng_vals[i] for i, k in enumerate(self.ngram_keys)}
            cx_d = {int(k): cx_vals[i] for i, k in enumerate(self.ctx_keys)}
            self._ng_dict = ng_d
            self._cx_dict = cx_d
        return ng_d, cx_d

    def score_log_likelihood_one(self, name: str) -> tuple[list[float], float]:
        """Return `(total_ll[0..C], max_per_char_ll)` matching Rust inference."""
        c = self.num_classes
        if not name:
            return [0.0] * c, 0.0
        ng_d, cx_d = self._build_dicts()
        syms = encode_lm_symbols(name)
        n_syms = len(syms)
        uni = self.unigram_logp
        tot = [0.0] * c

        for pos in range(1, n_syms):
            ch = syms[pos]
            max_m = min(pos + 1, LM_MAX_ORDER)
            bo = [0.0] * c
            hit = False
            for m in range(max_m, 1, -1):
                start = pos - m + 1
                acc_ctx = 0
                for j in range(start, pos):
                    acc_ctx = acc_ctx * LM_ALPHABET_SIZE + syms[j]
                ng_key = (m << 25) | (acc_ctx * LM_ALPHABET_SIZE + ch)
                row = ng_d.get(ng_key)
                if row is not None:
                    for k in range(c):
                        tot[k] += bo[k] + float(row[k])
                    hit = True
                    break
                ctx_key = ((m - 1) << 20) | acc_ctx
                brow = cx_d.get(ctx_key)
                if brow is not None:
                    for k in range(c):
                        bo[k] += float(brow[k])
            if not hit:
                urow = uni[ch]
                for k in range(c):
                    tot[k] += bo[k] + float(urow[k])

        n_pred = max(n_syms - 1, 1)
        best_norm = max(tot) / n_pred
        return tot, best_norm

    def score_batch(self, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        n = len(names)
        ll = np.zeros((n, self.num_classes), dtype=np.float64)
        best_norm = np.zeros(n, dtype=np.float64)
        for i, nm in enumerate(names):
            t, bn = self.score_log_likelihood_one(nm)
            ll[i] = t
            best_norm[i] = bn
        return ll, best_norm

    def predict_race_probs_one(self, name: str, log_pi: Sequence[float]) -> tuple[list[float], float]:
        tot, best_norm = self.score_log_likelihood_one(name)
        inv_t = 1.0 / float(self.temp)
        logits = [tot[k] * inv_t + float(log_pi[k]) for k in range(5)]
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        s = sum(exps)
        return [e / s for e in exps], best_norm

    def predict_gender_logit_one(self, name: str) -> tuple[float, float]:
        tot, best_norm = self.score_log_likelihood_one(name)
        return (tot[0] - tot[1]) / float(self.temp), best_norm


def fit_char_ngram_lm(
    names: Sequence[str],
    targets: np.ndarray,
    sample_weights: np.ndarray,
    *,
    max_ngrams: int = 60_000,
    min_total_count: float = 2.0,
    wb_discount: float = 1.5,
    wb_tau: float = 0.25,
    max_neg_logp: float = 12.0,
    temp: float = 1.0,
    verbose: bool = True,
    name: str = "char_lm",
) -> QuantizedCharNgramLM:
    """Fit an interpolated Witten-Bell character n-gram LM (orders 1..5) per class.

    `targets` is `(N, C)` soft probabilities (for gender, pass `(N, 2)` `[p_female, 1 - p_female]`).
    Each class `c` maintains its own properly normalized generative LM `P(name | class=c)`,
    completely immune to class imbalance.
    """
    y = np.asarray(targets, dtype=np.float64)
    if y.ndim == 1:
        y = np.stack([y, 1.0 - y], axis=-1)
    c = y.shape[1]
    w = np.asarray(sample_weights, dtype=np.float64).reshape(-1)

    # Equalize total fractional mass per class so Witten-Bell interpolation weights
    # lambda_c(ctx) are unbiased across majority and minority classes.
    yw = y * w[:, None]
    cls_mass = np.sum(yw, axis=0)
    ref_mass = float(np.mean(cls_mass))
    cls_scale = ref_mass / np.maximum(cls_mass, 1e-12)

    uni = np.zeros((LM_ALPHABET_SIZE, c), dtype=np.float64)
    # Per-order raw count maps: ng_payload -> list[float] of length c
    order_counts: list[dict[int, list[float]]] = [{}, {}, {}, {}]  # idx 0->m=2, ..., 3->m=5
    A = LM_ALPHABET_SIZE

    for i, nm in enumerate(names):
        if not nm:
            continue
        wi = float(w[i])
        if wi <= 0.0:
            continue
        yi = y[i]
        wv = [wi * float(yi[k]) * float(cls_scale[k]) for k in range(c)]
        syms = encode_lm_symbols(nm)
        n_s = len(syms)
        for pos in range(1, n_s):
            ch = syms[pos]
            for k in range(c):
                uni[ch, k] += wv[k]
            payload = ch
            mult = A
            max_m = min(pos + 1, LM_MAX_ORDER)
            for m in range(2, max_m + 1):
                payload += syms[pos - m + 1] * mult
                mult *= A
                d_m = order_counts[m - 2]
                row = d_m.get(payload)
                if row is None:
                    d_m[payload] = list(wv)
                else:
                    for k in range(c):
                        row[k] += wv[k]

    # Order 1: smoothed unigrams
    uni_smooth = uni + 1e-3
    uni_smooth[0, :] = 1e-6  # BOS never predicted
    uni_probs = uni_smooth / np.sum(uni_smooth, axis=0, keepdims=True)
    uni_logp = np.log(np.clip(uni_probs, 1e-9, 1.0)).astype(np.float32)

    # Bottom-up recursive Witten-Bell interpolation (m = 2..5)
    # prev_probs maps payload (order m-1) -> tuple[float, ...] of length c
    prev_probs: dict[int, list[float]] = {ch: [float(uni_probs[ch, k]) for k in range(c)] for ch in range(A)}

    all_kept_ng: list[tuple[float, int, list[float]]] = []  # (total_cnt, ng_key, probs)
    ctx_bo_all: dict[int, list[float]] = {}  # ctx_key -> [1 - lambda_c]

    for m in range(2, LM_MAX_ORDER + 1):
        d_m = order_counts[m - 2]
        # Group by context payload = payload // A
        ctx_groups: dict[int, list[tuple[int, list[float]]]] = {}
        for payload, cnts in d_m.items():
            ctx_p = payload // A
            grp = ctx_groups.get(ctx_p)
            if grp is None:
                ctx_groups[ctx_p] = [(payload, cnts)]
            else:
                grp.append((payload, cnts))

        cur_probs: dict[int, list[float]] = {}
        mod_lower = LM_POWERS[m - 1]
        for ctx_p, entries in ctx_groups.items():
            n_c = [0.0] * c
            t_c = [0.0] * c
            for _, cnts in entries:
                for k in range(c):
                    v = cnts[k]
                    if v > 0.0:
                        n_c[k] += v
                        t_c[k] += 1.0 if v >= wb_tau else (v / wb_tau)

            lam = [0.0] * c
            one_m_lam = [1.0] * c
            for k in range(c):
                if n_c[k] > 0.0:
                    lv = n_c[k] / (n_c[k] + wb_discount * max(t_c[k], 1e-6))
                    lv = min(max(lv, 0.0), 1.0 - 1e-5)
                    lam[k] = lv
                    one_m_lam[k] = 1.0 - lv

            ctx_key = ((m - 1) << 20) | ctx_p
            ctx_bo_all[ctx_key] = one_m_lam

            for payload, cnts in entries:
                lower_p = prev_probs[payload % mod_lower]
                p_wb = [0.0] * c
                tot_cnt = 0.0
                for k in range(c):
                    tot_cnt += cnts[k]
                    p_mle = (cnts[k] / n_c[k]) if n_c[k] > 0.0 else 0.0
                    p_wb[k] = max(lam[k] * p_mle + one_m_lam[k] * lower_p[k], 1e-9)
                cur_probs[payload] = p_wb
                if tot_cnt >= min_total_count:
                    ng_key = (m << 25) | payload
                    all_kept_ng.append((tot_cnt, ng_key, p_wb))

        prev_probs = cur_probs

    # Keep top max_ngrams by total count
    if len(all_kept_ng) > max_ngrams:
        all_kept_ng.sort(key=lambda x: -x[0])
        all_kept_ng = all_kept_ng[:max_ngrams]
    all_kept_ng.sort(key=lambda x: x[1])

    # Keep only contexts that have at least one kept ngram
    kept_ctx_set: set[int] = set()
    for _, ng_key, _ in all_kept_ng:
        m = ng_key >> 25
        payload = ng_key & 0x1FFFFFF
        kept_ctx_set.add(((m - 1) << 20) | (payload // A))
    kept_ctx_keys = sorted(kept_ctx_set)

    inv_scale = 255.0 / max_neg_logp
    n_ng = len(all_kept_ng)
    ng_keys_arr = np.empty(n_ng, dtype=np.uint32)
    ng_q_arr = np.empty((n_ng, c), dtype=np.uint8)
    for i, (_, ng_key, p_wb) in enumerate(all_kept_ng):
        ng_keys_arr[i] = ng_key
        for k in range(c):
            nlp = -math.log(max(p_wb[k], 1e-9))
            q = int(round(min(max(nlp, 0.0), max_neg_logp) * inv_scale))
            ng_q_arr[i, k] = min(max(q, 0), 255)

    n_cx = len(kept_ctx_keys)
    cx_keys_arr = np.empty(n_cx, dtype=np.uint32)
    cx_q_arr = np.empty((n_cx, c), dtype=np.uint8)
    for i, ctx_key in enumerate(kept_ctx_keys):
        cx_keys_arr[i] = ctx_key
        oml = ctx_bo_all[ctx_key]
        for k in range(c):
            nlp = -math.log(max(oml[k], 1e-9))
            q = int(round(min(max(nlp, 0.0), max_neg_logp) * inv_scale))
            cx_q_arr[i, k] = min(max(q, 0), 255)

    if verbose:
        print(f"[{name}] fitted Witten-Bell LM: ngrams={n_ng:,}, contexts={n_cx:,}, C={c}", flush=True)

    return QuantizedCharNgramLM(
        num_classes=c,
        temp=float(np.float32(temp)),
        max_neg_logp=float(np.float32(max_neg_logp)),
        unigram_logp=uni_logp,
        ngram_keys=ng_keys_arr,
        ngram_nlogp_q=ng_q_arr,
        ctx_keys=cx_keys_arr,
        ctx_bo_q=cx_q_arr,
    )


def fit_lm_temperature(
    ll: np.ndarray,
    targets: np.ndarray,
    sample_weights: np.ndarray,
    *,
    log_prior: np.ndarray | None = None,
    min_temp: float = 0.4,
    max_temp: float = 8.0,
) -> float:
    """Convex 1D temperature fit for generative LM logits `ll / T + log_prior`."""
    z = np.asarray(ll, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    w = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
    wn = w / max(float(np.sum(w)), 1e-12)
    is_binary = y.ndim == 1
    if is_binary:
        diff_z = z[:, 0] - z[:, 1]
        def _obj(vec: np.ndarray) -> tuple[float, np.ndarray]:
            beta = float(vec[0])
            s = beta * diff_z
            bce = np.maximum(s, 0.0) - s * y + np.log1p(np.exp(-np.abs(s)))
            p = sigmoid_f64(s)
            return float(np.sum(wn * bce)), np.array([float(np.sum(wn * (p - y) * diff_z))], dtype=np.float64)
    else:
        lp = np.zeros(z.shape[1], dtype=np.float64) if log_prior is None else np.asarray(log_prior, dtype=np.float64)
        def _obj(vec: np.ndarray) -> tuple[float, np.ndarray]:
            beta = float(vec[0])
            s = beta * z + lp[None, :]
            lsm = log_softmax_f64(s)
            p = np.exp(lsm)
            loss = float(np.sum(wn * (-np.sum(y * lsm, axis=-1))))
            grad = float(np.sum(wn[:, None] * (p - y) * z))
            return loss, np.array([grad], dtype=np.float64)

    res = minimize(
        _obj,
        np.array([0.5], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(1.0 / max_temp, 1.0 / min_temp)],
        options={"maxiter": 60, "ftol": 1e-11},
    )
    return float(1.0 / float(np.clip(res.x[0], 1.0 / max_temp, 1.0 / min_temp)))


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
        thr_f64 = float(node["threshold"])
        thr_f32 = np.float32(thr_f64)
        if float(thr_f32) > thr_f64:
            thr_f32 = np.nextafter(thr_f32, np.float32(-np.inf))
        thr_list.append(float(thr_f32))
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
    # Guard against LightGBM stopping at iter 1 with zero improvement over base margin
    if has_val:
        base_val_loss = _loss(bm_va, y_va, w_va_norm)
        best_val_pred = bm_va + booster.predict(x_va, raw_score=True, num_iteration=best_iter)
        best_val_loss = _loss(best_val_pred, y_va, w_va_norm)
        if best_val_loss >= base_val_loss - 1e-6:
            if verbose:
                print(f"[{name}] 0 rounds kept (val loss {best_val_loss:.6f} >= base {base_val_loss:.6f})", flush=True)
            return CompactGBDT(num_classes=c, learning_rate=learning_rate, trees=[])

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
