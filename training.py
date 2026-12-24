"""Fit shared representations using the development and auxiliary writers only."""

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from models import CNNModel_1D_subnet, Delta_Encoder


def pairs(aux, forged):
    # Merge sessions within a writer before sampling pairs.
    g, f = [a.flatten(1, 2) for a in aux.unbind(2)]
    n = g.size(1)
    if forged:
        i, j = torch.cartesian_prod(torch.arange(n), torch.arange(n)).T
        return f[:, j].flatten(0, 1), g[:, i].flatten(0, 1)
    i, j = torch.triu_indices(n, n, offset=1)
    return g[:, i].flatten(0, 1), g[:, j].flatten(0, 1)


def development(x):
    w, s, c, n = x.shape[:4]
    ids = torch.arange(w).repeat_interleave(s * c * n)
    labels = torch.arange(c).repeat_interleave(n).repeat(w * s)
    return TensorDataset(x.flatten(0, 3), ids, labels.float())


def train(x, split, args, out):
    w, a, n = split
    dev = x[:w]
    device = args.device
    cnn = CNNModel_1D_subnet(11, 7936, w).to(device)
    opt = torch.optim.Adam(cnn.parameters(), lr=0.01)
    loader = DataLoader(development(dev[:, :, :, :n]), batch_size=128, shuffle=True)
    valid = DataLoader(development(dev[:, :, :, n:]), batch_size=128)
    paper = args.profile == "paper"
    logs = []
    for epoch in range(args.epochs):
        if epoch % 10 == 0 and (epoch or not paper):
            opt.param_groups[0]["lr"] *= 0.9
        cnn.train()
        total = 0
        for batch, y, b in loader:
            opt.zero_grad()
            ids, logits, _ = cnn(batch.to(device))
            loss = 0.05 * F.cross_entropy(
                ids, y.to(device)
            ) + 0.95 * F.binary_cross_entropy_with_logits(logits[:, 0], b.to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        cnn.eval()
        correct = detected = 0
        with torch.no_grad():
            for batch, y, b in valid:
                ids, logits, _ = cnn(batch.to(device))
                correct += int((ids.argmax(1).cpu() == y).sum())
                detected += int(((logits[:, 0].cpu() > 0) == b).sum())
        size = len(valid.dataset)
        logs.append(
            [
                "cnn",
                epoch + 1,
                total / len(loader.dataset),
                correct / size,
                detected / size,
            ]
        )
        print(logs[-1], flush=True)
    torch.save(cnn.state_dict(), out / "cnn.pt")
    with torch.no_grad():
        raw = x[w:]
        embeddings = torch.cat(
            [cnn(b.to(device))[2].cpu() for b in raw.flatten(0, 3).split(128)]
        ).reshape(*raw.shape[:4], 1024)
    torch.save(embeddings, out / "embeddings.pt")
    for forged, key in enumerate(["g", "f"]):
        target, ref = pairs(embeddings[:a], forged)
        model = Delta_Encoder().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.01 if paper else 0.001)
        criterion = F.l1_loss if paper else F.mse_loss
        loader = DataLoader(TensorDataset(target, ref), batch_size=128, shuffle=True)
        for epoch in range(args.epochs):
            total = 0
            for t, r in loader:
                t, r = t.to(device), r.to(device)
                opt.zero_grad()
                loss = criterion(model(t, r, r), t)
                loss.backward()
                opt.step()
                total += loss.item() * len(r)
            logs.append([key, epoch + 1, total / len(target), "", ""])
            print(logs[-1], flush=True)
        torch.save(model.state_dict(), out / f"{key}.pt")
    return logs
