"""Selection rules shared by the two opt-in ranking modes."""

import numpy as np


def check_strict_eligibility(value):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("strict_eligibility must be boolean")


def _group_rows(groups, size):
    if groups is None:
        yield "all", np.arange(size)
        return
    labels = np.asarray(groups, dtype=object)
    if labels.shape != (size,) or np.ma.is_masked(groups):
        raise ValueError("groups must have one label per row")
    rows = {}
    for i, label in enumerate(labels):
        if label is None or label != label:
            raise ValueError("groups cannot contain missing labels")
        try:
            rows.setdefault(label, []).append(i)
        except TypeError as exc:
            raise ValueError("groups must contain scalar labels") from exc
    for label, indices in rows.items():
        yield label, np.asarray(indices)


def select_eligible(er, groups, masks, quota):
    if not isinstance(er, np.ndarray) or er.ndim not in (1, 2) or er.dtype.kind not in "iuf":
        raise ValueError("er must be a real numeric vector or matrix")
    scores = er[:, None] if er.ndim == 1 else er
    # A masked boolean index can still select its underlying True values.
    eligible = np.ma.filled(np.isfinite(scores), False)
    if masks is not None:
        mask = np.asarray(masks)
        if mask.shape != (len(er),) or mask.dtype != bool or np.ma.is_masked(masks):
            raise ValueError("masks must be a boolean vector with one value per row")
        eligible &= mask[:, None]

    weights = np.zeros(scores.shape, dtype=float if 1 in scores.shape else er.dtype)
    for label, rows in _group_rows(groups, len(er)):
        required = quota(len(rows))
        if not required:
            continue
        for col in range(scores.shape[1]):
            candidates = rows[eligible[rows, col]]
            if len(candidates) < required:
                raise ValueError(
                    f"group {label}, column {col} requires {required}, eligible {len(candidates)}"
                )
            # Reverse both sides of a stable sort to retain input order on ties
            # without negating or converting integer scores.
            reverse = candidates[::-1]
            order = np.argsort(scores[reverse, col], kind="stable")[::-1]
            weights[reverse[order[:required]], col] = 1
    return weights.reshape(er.shape)
