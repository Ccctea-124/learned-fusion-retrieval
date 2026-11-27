"""Two ways of combining the retrievers.

RRF needs no fitting, so it is the reference that overlap between the two splits
cannot inflate. The logistic head is the part that is trained, and it is trained
on the training queries only.
"""
import numpy as np

import config

FEATURE_NAMES = ["bm25_z", "dense_z", "bm25_rank", "dense_rank"]


def reciprocal_rank_fusion(first, second, k=config.RRF_K, depth=config.DEPTH):
    """Rank positions from both lists, one point per list, 1/(k+rank).

    `first` and `second` are document positions, best first. Ties are broken by
    the order in which a document was first seen, which keeps the result stable.
    """
    scores = {}
    for ranked in (first, second):
        for position, doc in enumerate(ranked):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + position + 1)
    ordered = sorted(scores.items(), key=lambda item: -item[1])
    return [doc for doc, _ in ordered[:depth]]


def _z(values):
    spread = values.std()
    return (values - values.mean()) / (spread if spread > 1e-9 else 1.0)


class FusionHead:
    """Logistic regression over four features of a candidate document.

    The candidate set is the union of both retrievers' top `DEPTH`. Fitting on the
    full corpus would make the task easy in a way the deployed system is not, so
    candidates are restricted the same way at train and test time.
    """

    def __init__(self, depth=config.DEPTH, c=1.0):
        from sklearn.linear_model import LogisticRegression

        self.depth = depth
        self.model = LogisticRegression(max_iter=2000, class_weight="balanced", C=c)

    def features(self, bm25_scores, dense_scores, bm25_ranks, dense_ranks, candidates):
        return np.column_stack(
            [
                _z(bm25_scores[candidates]),
                _z(dense_scores[candidates]),
                bm25_ranks[candidates] / self.depth,
                dense_ranks[candidates] / self.depth,
            ]
        ).astype(np.float32)

    @staticmethod
    def candidates(bm25_ranks, dense_ranks, depth=config.DEPTH):
        return np.union1d(
            np.where(bm25_ranks < depth)[0], np.where(dense_ranks < depth)[0]
        )

    def fit(self, rows, labels):
        self.model.fit(rows, labels)
        return self

    def weights(self):
        return {
            name: float(weight)
            for name, weight in zip(FEATURE_NAMES, self.model.coef_[0])
        }

    def rank(self, rows, candidates, depth=config.DEPTH):
        probability = self.model.predict_proba(rows)[:, 1]
        order = np.argsort(-probability)[:depth]
        return candidates[order]
