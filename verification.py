"""Evaluation and per-writer noise calibration."""

from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import roc_curve, silhouette_score
from sklearn.svm import SVC

from models import Delta_Encoder
from training import pairs

METHODS = {
    "baseline": "--",
    "de-g": "d-",
    "de-f": "-d",
    "de-both": "dd",
    "noise-g": "n-",
    "noise-f": "-n",
    "noise-both": "nn",
    "combination": "nd",
}
INTERVALS = {
    "msds": [[0.0093, 0.42023], [0.5693, 1.1472]],
    "mcyt": [[0.0086, 0.4282], [0.5606, 1.1653]],
}


def calibrate(aux, rng, steps=20, count=20, copies=10, repeats=10):
    results = []
    for writer in aux:
        for _ in range(repeats):
            g, f = [x.flatten(0, 1).numpy() for x in writer.unbind(1)]
            for real in (g, f):
                start = perf_counter()
                low = rng.uniform(0.01, 2, count)
                pos = np.stack([low, rng.uniform(low, 2)], axis=1)
                velocity = rng.random(pos.shape)
                best = pos.copy()
                scores = np.full(count, np.inf)
                base = np.repeat(g, copies, axis=0)
                labels = np.repeat([0, 1], [len(real), len(base)])
                for _ in range(steps):
                    for i, (lo, hi) in enumerate(np.sort(pos, axis=1)):
                        synth = base + rng.standard_normal(
                            base.shape, dtype=np.float32
                        ) * float(rng.uniform(lo, hi))
                        score = abs(silhouette_score(np.vstack([real, synth]), labels))
                        if score < scores[i]:
                            scores[i] = score
                            best[i] = pos[i]
                    winner = best[scores.argmin()].copy()
                    velocity = (
                        (3 - np.sqrt(5)) / 2 * velocity
                        + (1 + np.sqrt(5)) / 2 * rng.random((count, 1)) * (best - pos)
                        + rng.random((count, 1)) * (winner - pos)
                    )
                    pos += velocity
                    pos[pos < 0] = 0.01
                results.append([*np.sort(winner), scores.min(), perf_counter() - start])
    return np.mean(np.array(results).reshape(-1, 2, 4), axis=0).tolist()


def eer(labels, scores):
    far, tpr, _ = roc_curve(labels, scores, pos_label=1)
    frr = 1 - tpr
    i = np.argmin(abs(far - frr))
    return (far[i] + frr[i]) / 2


class Evaluation:
    def __init__(self, x, a, out, intervals, paper):
        self.test = x[a:]
        self.paper = paper
        self.intervals = intervals
        self.encoders = []
        for k, key in enumerate("gf"):
            model = Delta_Encoder()
            model.load_state_dict(
                torch.load(out / f"{key}.pt", map_location="cpu", weights_only=True)
            )
            self.encoders.append((model.eval(), *pairs(x[:a], k)))

    @torch.no_grad()
    def augment(self, ref, kind, k, d, rng):
        if kind == "n":
            sigma = float(rng.uniform(*self.intervals[k]))
            noise = rng.standard_normal((d * len(ref), ref.size(1)), dtype=np.float32)
            return ref.repeat_interleave(d, dim=0) + torch.from_numpy(noise) * sigma
        model, t, y = self.encoders[k]
        idx = rng.choice(len(t), size=d, replace=False).repeat(len(ref))
        return model(t[idx], y[idx], ref.repeat(d, 1))

    def run(self, method, r, d, seed):
        rng = np.random.default_rng(seed)
        gm, fm = METHODS[method]
        values = []
        for session in self.test.unbind(1):
            current = []
            for i, (g, f) in enumerate(session):
                ref = g[:r]
                pos = (
                    ref
                    if gm == "-"
                    else torch.cat([ref, self.augment(ref, gm, 0, d, rng)])
                )
                if fm == "-":
                    neg = torch.cat([session[:i, 0, 0], session[i + 1 :, 0, 0]])
                else:
                    neg = self.augment(ref, fm, 1, d, rng)
                weights = {1: len(neg) / len(pos), -1: 1} if self.paper else "balanced"
                clf = SVC(kernel="rbf", gamma="scale", class_weight=weights)
                clf.fit(
                    torch.cat([pos, neg]).numpy(),
                    np.repeat([1, -1], [len(pos), len(neg)]),
                )
                scores = clf.decision_function(torch.cat([g[r:], f]).numpy())
                current.append(eer(np.repeat([1, -1], [len(g) - r, len(f)]), scores))
            values.append(100 * np.mean(current))
        return values
