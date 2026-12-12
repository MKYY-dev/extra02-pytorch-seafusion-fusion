"""SeAFusion fusion-only fine-tuning on paired MSRS data."""

from FusionNet import FusionNet
import torch, numpy as np, random
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt

torch.manual_seed(42)
random.seed(42)
torch.set_num_threads(1)
net = FusionNet(1)
net.load_state_dict(torch.load("fusion.pth", weights_only=True, map_location="cpu"))
opt = torch.optim.Adam(net.parameters(), lr=1e-5)


def pairs(split):
    out = []
    for p in sorted(Path("MSRS", split, "ir").glob("*.png")):
        a = [
            Image.open(q).convert("L").resize((160, 120), Image.Resampling.BILINEAR)
            for q in [p.parent.parent / "vi" / p.name, p]
        ]
        out.append(torch.tensor(np.stack([np.array(t, np.float32) / 255 for t in a])))
    return torch.stack(out)


train, test = pairs("train"), pairs("test")
assert len(train) == 64 and len(test) == 24
K = torch.tensor([[1.0, 0, -1], [2, 0, -2], [1, 0, -1]])


def grad(a):
    return (
        F.conv2d(a, torch.stack([K, K.T])[:, None], padding=1)
        .abs()
        .sum(1, keepdim=True)
    )


def loss(x):
    a, b = x.split(1, dim=1)
    out = net(a, b)
    return (
        F.l1_loss(out, a.maximum(b))
        + 10 * F.l1_loss(grad(out), grad(a).maximum(grad(b))),
        out,
    )


@torch.no_grad()
def testset():
    net.eval()
    results = []
    shots = []
    for x in test.split(1):
        l, y = loss(x)
        img = y[0, 0].numpy()
        p = np.histogram(img, bins=256, range=(0, 1))[0] / img.size
        p = p[p > 0]
        results.append(
            [
                l.item(),
                -(p * np.log2(p)).sum(),
                img.std(),
                np.hypot(*np.gradient(img)).mean(),
            ]
        )
        shots.append(img)
    print(np.mean(results, 0), flush=True)
    return shots, results


before, raw = testset()
for ep in range(1, 5):
    net.train()
    ls = []
    for ids in torch.randperm(len(train)).split(4):
        y = random.randint(0, 56)
        x = random.randint(0, 96)
        l, _ = loss(train[ids, :, y : y + 64, x : x + 64])
        opt.zero_grad()
        l.backward()
        opt.step()
        ls.append(l.item())
    print(ep, np.mean(ls), flush=True)
torch.save(net.state_dict(), "msrs_finetuned.pth")
after, new = testset()
np.savetxt(
    "ms_test.csv",
    np.hstack([raw, new]),
    delimiter=",",
    header="loss0,entropy0,std0,gradient0,loss1,entropy1,std1,gradient1",
)
fig, axes = plt.subplots(3, 4, figsize=(12, 7))
for row, i in enumerate([0, 11, 23]):
    for ax, img, t in zip(
        axes[row],
        [*test[i], before[i], after[i]],
        ["Visible Y", "Infrared", "Pretrained", "Fine-tuned"],
    ):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
        if row == 0:
            ax.set_title(t)
fig.tight_layout()
fig.savefig("ms.png", dpi=155)
