"""Gradient-boosted regression trees written from scratch (numpy only).

Built up step by step in notebooks/01-gbdt-from-scratch.ipynb.

Notation used throughout, for any group of rows (a bucket, a leaf, one side of a split):
    g = prediction - label   per row; negative means the prediction is too low
    G = sum of g             over the group
    N = number of rows       in the group
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_CODES = 256  # every possible uint8 code


class Bucketizer:
    """Turn each float feature into small integer codes ("binning").

    Code 0 = missing (NaN). Codes 1..k = quantile buckets of the training values, k <= max_buckets.
    A tree then only has to try cuts between buckets instead of between all distinct values.
    """

    def __init__(self, max_buckets: int = 250):
        self.max_buckets = max_buckets

    def fit(self, X: np.ndarray) -> Bucketizer:
        qs = np.linspace(0, 1, self.max_buckets + 1)[1:-1]  # interior quantiles
        self.edges_: list[np.ndarray] = []
        for j in range(X.shape[1]):
            col = X[:, j][~np.isnan(X[:, j])]
            # np.unique: heavily tied features (e.g. counts) get fewer, wider buckets
            self.edges_.append(np.unique(np.quantile(col, qs)) if col.size else np.empty(0))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        codes = np.zeros(X.shape, dtype=np.uint8)
        for j, edges in enumerate(self.edges_):
            ok = ~np.isnan(X[:, j])
            codes[ok, j] = np.searchsorted(edges, X[ok, j], side="right") + 1
        return codes


def build_hist(
    B: np.ndarray,
    g: np.ndarray,
    rows: np.ndarray | None = None,
    features: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per feature and bucket: G = sum of g, N = number of rows. Both have shape (features, 256).

    B holds the bucket codes (rows, features). `rows` limits the count to the rows of one leaf.
    `features` limits it to some features: line i of G and N is then feature features[i].
    """
    if features is None:
        features = np.arange(B.shape[1])
    G = np.empty((len(features), N_CODES))
    N = np.empty((len(features), N_CODES), dtype=np.int64)
    g_rows = g if rows is None else g[rows]
    for i, j in enumerate(features):
        codes = B[:, j] if rows is None else B[rows, j]
        G[i] = np.bincount(codes, weights=g_rows, minlength=N_CODES)
        N[i] = np.bincount(codes, minlength=N_CODES)
    return G, N


def soft_threshold(G, l1):
    """Shrink G toward 0 by l1. If |G| <= l1 the result is 0: too little evidence to act on."""
    return np.sign(G) * np.maximum(np.abs(G) - l1, 0.0)


def leaf_score(G, N, l1, l2):
    """How useful it is to give this group its own prediction (one group, not a whole split).

    Without l1/l2 it is G^2 / N = N * (average g)^2: large when |G| is large, with either sign,
    relative to the number of rows. Errors that cancel out give a score near 0.
    """
    return soft_threshold(G, l1) ** 2 / (N + l2)


def leaf_value(G, N, l1, l2):
    """What one leaf adds to the prediction. Without l1/l2: the average of (label - prediction)."""
    return -soft_threshold(G, l1) / (N + l2)


def best_split(
    G: np.ndarray, N: np.ndarray, l1: float, l2: float, min_rows: int = 20
) -> tuple[float, int, int]:
    """Best (gain, feature, code) over all features and cuts. Rows with code <= `code` go left.

    gain = score(left) + score(right) - score(parent). Without l1/l2 this equals
    N_left * N_right / N * (average g left - average g right)^2, so it is largest when the two
    sides have very different average errors AND both sides have many rows.
    A gain <= 0 (or -inf: no cut leaves min_rows on both sides) means: do not split.
    """
    G_left, N_left = G.cumsum(axis=1)[:, :-1], N.cumsum(axis=1)[:, :-1]
    G_all, N_all = G[0].sum(), N[0].sum()  # every feature has the same totals
    G_right, N_right = G_all - G_left, N_all - N_left
    with np.errstate(divide="ignore", invalid="ignore"):  # empty sides when l2=0; masked below
        gain = (
            leaf_score(G_left, N_left, l1, l2)
            + leaf_score(G_right, N_right, l1, l2)
            - leaf_score(G_all, N_all, l1, l2)
        )
    gain[(N_left < min_rows) | (N_right < min_rows)] = -np.inf
    j, code = np.unravel_index(gain.argmax(), gain.shape)
    return float(gain[j, code]), int(j), int(code)


NO_SPLIT = (-np.inf, -1, -1)  # same shape as a best_split result, never chosen


@dataclass(eq=False)  # two leaves are equal only if they are the same object
class Leaf:
    """A leaf while the tree is still growing. Thrown away once the tree is finished."""

    node: int  # its position in the tree's node lists
    depth: int  # number of questions asked to get here (root = 0)
    rows: np.ndarray  # which training rows are in it
    hist: tuple[np.ndarray, np.ndarray] | None  # (G, N) from build_hist; None if it can't split
    split: tuple[float, int, int]  # its best (gain, feature, code)


class Tree:
    """One regression tree, grown leaf by leaf: always split the leaf with the highest gain.

    The finished tree is five lists with one entry per node; node 0 is the root.
        feature[k], code[k]   the question at node k: "is feature <= code?" (feature -1 = leaf)
        left[k], right[k]     node to go to for yes / no
        value[k]              the prediction, if node k is a leaf
    """

    def __init__(
        self,
        l1: float = 0.0,
        l2: float = 1.0,
        max_leaves: int = 210,
        max_depth: int = 8,
        min_rows: int = 20,
    ):
        self.l1, self.l2 = l1, l2
        self.max_leaves, self.max_depth, self.min_rows = max_leaves, max_depth, min_rows

    def fit(
        self,
        B: np.ndarray,
        g: np.ndarray,
        rows: np.ndarray | None = None,
        features: np.ndarray | None = None,
    ) -> Tree:
        """Grow the tree. `rows` / `features`: use only these (default: all of them)."""
        rows = np.arange(len(g)) if rows is None else rows
        self.features = np.arange(B.shape[1]) if features is None else features
        self.feature, self.code, self.left, self.right = [], [], [], []
        self.value, self.gain, self.n_rows = [], [], []

        # Start: one leaf holding every row.
        leaves = [self._new_leaf(0, rows, build_hist(B, g, rows, self.features))]

        # Grow: split the most promising leaf, again and again.
        while len(leaves) < self.max_leaves:
            best = max(leaves, key=lambda leaf: leaf.split[0])
            if best.split[0] <= 0:
                break  # no leaf has a split worth making
            leaves.remove(best)
            leaves += self._split(best, B, g)

        # Finish: give every remaining leaf its value.
        for leaf in leaves:
            self.value[leaf.node] = leaf_value(g[leaf.rows].sum(), len(leaf.rows), self.l1, self.l2)
        return self

    def _new_leaf(self, depth: int, rows: np.ndarray, hist) -> Leaf:
        """Add a node to the tree and find its best split."""
        node = len(self.feature)
        for column, empty in (
            (self.feature, -1),
            (self.code, -1),
            (self.left, -1),
            (self.right, -1),
            (self.value, 0.0),
            (self.gain, 0.0),
            (self.n_rows, len(rows)),
        ):
            column.append(empty)
        split = NO_SPLIT
        if hist is not None:
            gain, i, code = best_split(*hist, self.l1, self.l2, self.min_rows)
            split = (gain, int(self.features[i]), code)  # line i of the histogram -> real feature
        return Leaf(node, depth, rows, hist, split)

    def _split(self, leaf: Leaf, B: np.ndarray, g: np.ndarray) -> tuple[Leaf, Leaf]:
        """Turn a leaf into a question with two new leaves below it."""
        gain, j, code = leaf.split
        goes_left = B[leaf.rows, j] <= code
        rows_left, rows_right = leaf.rows[goes_left], leaf.rows[~goes_left]

        hist_left = hist_right = None  # leaves at max_depth never split, so they need no histogram
        if leaf.depth + 1 < self.max_depth:
            # Count only the smaller side. The other one is parent - smaller.
            small_is_left = len(rows_left) <= len(rows_right)
            small_rows = rows_left if small_is_left else rows_right
            small = build_hist(B, g, small_rows, self.features)
            large = (leaf.hist[0] - small[0], leaf.hist[1] - small[1])
            hist_left, hist_right = (small, large) if small_is_left else (large, small)

        new_left = self._new_leaf(leaf.depth + 1, rows_left, hist_left)
        new_right = self._new_leaf(leaf.depth + 1, rows_right, hist_right)

        k = leaf.node
        self.feature[k], self.code[k], self.gain[k] = j, code, gain
        self.left[k], self.right[k] = new_left.node, new_right.node
        return new_left, new_right

    def predict(self, B: np.ndarray) -> np.ndarray:
        """Send all rows down the tree together; each ends in one leaf and gets its value."""
        out = np.empty(len(B))
        todo = [(0, np.arange(len(B)))]  # (node, rows that reached it)
        while todo:
            k, rows = todo.pop()
            if self.feature[k] == -1:
                out[rows] = self.value[k]
            else:
                goes_left = B[rows, self.feature[k]] <= self.code[k]
                todo.append((self.left[k], rows[goes_left]))
                todo.append((self.right[k], rows[~goes_left]))
        return out

    @property
    def n_leaves(self) -> int:
        return self.feature.count(-1)

    def show(self, names: list[str], max_depth: int = 2, k: int = 0, indent: str = "") -> None:
        """Print the top of the tree. The first branch under a question is "yes", then "no"."""
        if self.feature[k] == -1:
            print(f"{indent}leaf: {self.value[k]:+.4f}  ({self.n_rows[k]:,} rows)")
        elif max_depth == 0:
            print(f"{indent}...  ({self.n_rows[k]:,} rows, split further)")
        else:
            question = f"{names[self.feature[k]]} <= {self.code[k]}?"
            print(f"{indent}{question}  (gain {self.gain[k]:.1f}, {self.n_rows[k]:,} rows)")
            for child in (self.left[k], self.right[k]):
                self.show(names, max_depth - 1, child, indent + "    ")


class GBDT:
    """Many trees added together. Each new tree is trained on the errors the previous ones left.

    prediction = base + learning_rate * (tree 1 + tree 2 + ...)

    learning_rate  how much of each tree's correction to use. Smaller needs more trees.
    max_trees      upper limit; early stopping normally ends training sooner.
    patience       stop after this many trees without a new best error on valid.
    feature_share  share of the features each tree may use, drawn at random for every tree.
    row_share      share of the training rows each tree sees, drawn at random for every tree.
    seed           makes the random draws repeatable.
    tree_settings  passed on to Tree: l1, l2, max_leaves, max_depth, min_rows.
    """

    def __init__(
        self,
        learning_rate: float = 0.2,
        max_trees: int = 1000,
        patience: int = 50,
        feature_share: float = 1.0,
        row_share: float = 1.0,
        seed: int = 0,
        **tree_settings,
    ):
        self.learning_rate, self.max_trees, self.patience = learning_rate, max_trees, patience
        self.feature_share, self.row_share, self.seed = feature_share, row_share, seed
        self.tree_settings = tree_settings

    def fit(
        self, B: np.ndarray, y: np.ndarray, B_valid: np.ndarray, y_valid: np.ndarray, log_every=10
    ) -> GBDT:
        """Train on (B, y). (B_valid, y_valid) only decides how many trees to keep."""
        rng = np.random.default_rng(self.seed)
        y, y_valid = y.astype(np.float64), y_valid.astype(np.float64)

        self.base = y.mean()
        self.trees: list[Tree] = []
        self.history: list[tuple[float, float]] = []  # (train error, valid error) after each tree
        self.best_n, best_error = 0, np.mean((y_valid - self.base) ** 2)

        pred = np.full(len(y), self.base)
        pred_valid = np.full(len(y_valid), self.base)
        while len(self.trees) < self.max_trees:
            g = pred - y  # the errors left by all trees so far
            rows = self._sample(rng, len(y), self.row_share)
            features = self._sample(rng, B.shape[1], self.feature_share)
            tree = Tree(**self.tree_settings).fit(B, g, rows, features)

            self.trees.append(tree)
            pred += self.learning_rate * tree.predict(B)
            pred_valid += self.learning_rate * tree.predict(B_valid)
            self.history.append((np.mean((y - pred) ** 2), np.mean((y_valid - pred_valid) ** 2)))

            n = len(self.trees)
            if self.history[-1][1] < best_error:
                self.best_n, best_error = n, self.history[-1][1]
            if log_every and n % log_every == 0:
                train_error, valid_error = self.history[-1]
                print(f"tree {n:>4}  train {train_error:.5f}  valid {valid_error:.5f}", flush=True)
            if n - self.best_n >= self.patience:
                break
        return self

    @staticmethod
    def _sample(rng: np.random.Generator, n: int, share: float) -> np.ndarray:
        """A random share of 0..n-1, without repeats, in increasing order."""
        if share >= 1:
            return np.arange(n)
        return np.sort(rng.choice(n, size=max(1, round(share * n)), replace=False))

    def predict(self, B: np.ndarray, n_trees: int | None = None) -> np.ndarray:
        """Predict with the best number of trees found on valid (or with the first n_trees)."""
        n_trees = self.best_n if n_trees is None else n_trees
        out = np.full(len(B), self.base)
        for tree in self.trees[:n_trees]:
            out += self.learning_rate * tree.predict(B)
        return out
