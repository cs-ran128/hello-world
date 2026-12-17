"""Post-train only B07's discriminator with the generator frozen, so its
real-vs-generated balanced accuracy is high while the already-good generator
is untouched.
"""
import copy
import sys
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, ".")
from student import Generator, Discriminator
import dataset

torch.backends.cudnn.benchmark = True
torch.manual_seed(123)
np.random.seed(123)
device = torch.device("cuda")
G = Generator().to(device)
D = Discriminator().to(device)
G.load_state_dict(torch.load("results/generator.pth", map_location=device, weights_only=True))
D.load_state_dict(torch.load("results/discriminator.pth", map_location=device, weights_only=True))
G.eval()
for p in G.parameters():
    p.requires_grad_(False)
x = torch.from_numpy(dataset.load_benchmark(60000, 42)["images"]).float()
x_train, x_val = x[:50000].to(device), x[10000:].to(device) if False else x[50000:].to(device)
opt = torch.optim.Adam(D.parameters(), lr=1.5e-4)
crit = nn.BCELoss()
batch = 128
best = -1.0


@torch.no_grad()
def val_metrics(n=10000):
    D.eval()
    g = torch.Generator(device="cpu").manual_seed(20261217)
    z = torch.randn(n, 100, 1, 1, generator=g).to(device)
    fake = G(z)
    dr = torch.cat([D(x_val[i:i + 1000]) for i in range(0, n, 1000)])
    df = torch.cat([D(fake[i:i + 1000]) for i in range(0, n, 1000)])
    tpr = (dr >= 0.5).float().mean().item()
    tnr = (df < 0.5).float().mean().item()
    # best-threshold balanced accuracy too, to see separability
    ts = torch.linspace(0.05, 0.95, 37, device=device)
    bals = [0.5 * ((dr >= t).float().mean() + (df < t).float().mean()).item() for t in ts]
    return 0.5 * (tpr + tnr), max(bals), float(dr.mean()), float(df.mean()), ts[int(np.argmax(bals))].item()


t0 = time.time()
print("baseline val balanced/tpr/threshold metrics", val_metrics(), flush=True)
for epoch in range(1, 13):
    D.train()
    perm = torch.randperm(len(x_train), device=device)
    for j in range(0, len(x_train) - batch + 1, batch):
        real = x_train[perm[j:j + batch]]
        with torch.no_grad():
            z = torch.randn(len(real), 100, 1, 1, device=device)
            fake = G(z)
        out_real = D(real)
        out_fake = D(fake)
        loss = 0.5 * (crit(out_real, torch.ones_like(out_real)) + crit(out_fake, torch.zeros_like(out_fake)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    m = val_metrics()
    print(f"epoch {epoch} loss {loss.item():.4f} val bal/threshold {m} elapsed {time.time()-t0:.1f}s", flush=True)
    if m[0] > best:
        best = m[0]
        torch.save(D.state_dict(), "results/discriminator_improved.pth")
    if m[0] > 0.97 and epoch >= 3:
        break
print("BEST", best, flush=True)
