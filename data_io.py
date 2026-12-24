"""Build tensors indexed by writer, session, class, sample, channel and time."""

import re

import numpy as np
import torch
from torch.nn.functional import interpolate


def features(a, paper):
    x, y, p, t = a.T
    dt = np.diff(t)
    dt[dt <= 0] = 1
    vx, vy = np.diff(x) / dt, np.diff(y) / dt
    v = np.sqrt(vx**2 + vy**2)
    theta = np.arctan2(vy, vx)
    dv = np.diff(v) / dt[:-1]
    omega = np.diff(theta) / dt[:-1]
    ac = v[:-1] * omega
    channels = [
        p[:-2],
        vx[:-1],
        vy[:-1],
        v[:-1],
        theta[:-1],
        np.cos(theta[:-1]),
        np.sin(theta[:-1]),
        dv,
        omega,
        ac,
        np.sqrt(dv**2 + ac**2),
    ]
    z = torch.tensor(np.stack(channels), dtype=torch.float32)

    def norm(z):
        lo = z.amin(1, keepdim=True)
        span = z.amax(1, keepdim=True) - lo
        return torch.where(span == 0, 0.5, (z - lo) / span)

    if paper:
        z = norm(z)
    z = interpolate(z[None], size=512, mode="linear", align_corners=False)[0]
    return z if paper else norm(z)


def read(path, ms):
    a = np.loadtxt(path, skiprows=1, ndmin=2)
    if len(a) < 3 or a.shape[1] < 4 or not np.isfinite(a).all():
        raise ValueError(f"Invalid trajectory: {path}")
    return a[:, :4] if ms else np.trunc(a[:, [0, 1, -1, 2]])


def mcyt_files(root):
    seen = set()
    writers = []
    for folder, count in [("Development", 230), ("Evaluation", 100)]:
        groups = {}
        for file in (root / folder).rglob("*.txt"):
            match = re.match(r"u(\d+)_([gs])[_-]?(\d+)", file.name, re.IGNORECASE)
            if not match:
                continue
            w, k, i = match.groups()
            samples = groups.setdefault(int(w), {"g": {}, "s": {}})[k.lower()]
            if int(i) in samples:
                raise ValueError(f"Duplicate sample: {file}. Isolate MCYT first.")
            samples[int(i)] = file
        if len(groups) != count or seen.intersection(groups):
            raise ValueError(
                f"Expected {count} distinct MCYT writers in {folder}, found {len(groups)}. Check global IDs."
            )
        seen.update(groups)
        for w, classes in sorted(groups.items()):
            files = []
            for k in "gs":
                if len(classes[k]) != 25:
                    raise ValueError(f"Expected 25 {k} samples for writer {w}")
                files.extend(f for _, f in sorted(classes[k].items()))
            writers.append(files)
    return writers


def load(root, ms, paper):
    if ms:
        writers = [
            [
                root / f"session{s}" / str(w) / "series" / f"{k}_{w}_{i}.txt"
                for s in (1, 2)
                for k in "gf"
                for i in range(10)
            ]
            for w in range(402)
        ]
    else:
        writers = mcyt_files(root)
    x = torch.empty(len(writers), 2 if ms else 1, 2, 10 if ms else 25, 11, 512)
    for row, files in zip(x, writers):
        for slot, path in zip(row.flatten(0, 2), files, strict=True):
            slot.copy_(features(read(path, ms), paper))
    return x
