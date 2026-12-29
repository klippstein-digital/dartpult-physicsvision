"""Netz, Zielkarten und Verlust in PyTorch. Eigener Entwurf, Zufallsstart, keine fremden Gewichte."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KANAELE = (24, 48, 96, 160, 224)
BLOECKE = (1, 1, 2, 2, 3)


class Block(nn.Module):
    """Restblock ohne Normierung; der Beitrag startet bei null und wächst beim Lernen."""

    def __init__(self, c: int):
        super().__init__()
        self.a, self.b, self.g = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1), nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + self.g * self.b(F.relu(self.a(F.relu(x))))


class Netz(nn.Module):
    """Eingabe NCHW, RGB 0..255, Seiten durch 16 teilbar. Ausgabe je Pixel: 5 Klassen, 3 Punktkarten (Logits), 2 Richtung."""

    def __init__(self, k=KANAELE, n=BLOECKE):
        super().__init__()
        self.rein = nn.Conv2d(3, k[0], 3, padding=1)
        self.ab = nn.ModuleList(nn.Conv2d(a, b, 3, stride=2, padding=1) for a, b in zip(k, k[1:]))
        self.links = nn.ModuleList(nn.Sequential(*[Block(c) for _ in range(m)]) for c, m in zip(k, n))
        self.auf = nn.ModuleList(nn.Conv2d(b, a, 1) for a, b in zip(k, k[1:]))
        self.rechts = nn.ModuleList(Block(c) for c in k[:-1])
        self.raus = nn.Conv2d(k[0], 10, 3, padding=1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.raus.weight, std=.01)

    def forward(self, x):
        x = self.links[0](self.rein(x / 255.0 - 0.45))
        h = [x]
        for a, l in zip(self.ab, self.links[1:]):
            x = l(a(F.relu(x)))
            h.append(x)
        for i in range(len(self.auf) - 1, -1, -1):
            x = self.rechts[i](h[i] + F.interpolate(self.auf[i](F.relu(x)), scale_factor=2.0, mode="nearest"))
        return self.raus(F.relu(x))


def ziele(inst, tips, X, sig: float = 1.6):
    """Punktkarten (sichtbarer Kontakt, jede Spitze, Drahtkreuz) und Richtungsfeld zum eigenen Kontakt."""
    n = inst.shape[-1]
    g = torch.arange(n, device=tips.device, dtype=torch.float32)

    def karte(p, gilt):
        u, v = p[..., 0], p[..., 1]
        gilt = gilt & (u > -6) & (u < n + 5) & (v > -6) & (v < n + 5)
        e = lambda w: torch.exp(-(g - w[..., None]) ** 2 / (2 * sig ** 2))
        return ((e(v) * gilt[..., None])[..., :, None] * e(u)[..., None, :]).amax(1)

    da = tips[..., 0] > -900
    H = torch.stack([karte(tips, da & (tips[..., 2] > 0)), karte(tips, da), karte(X, torch.ones_like(X[..., 0], dtype=torch.bool))], 1)
    nr = torch.arange(1, 5, device=inst.device).view(1, 4, 1, 1)
    m = ((inst[:, None] == nr) & da[..., None, None]).float()
    dx, dy = tips[..., 0, None, None] - g.view(1, 1, 1, n), tips[..., 1, None, None] - g.view(1, 1, n, 1)
    L = torch.sqrt(dx ** 2 + dy ** 2) + 1e-6
    return H, torch.stack([(m * dx / L).sum(1), (m * dy / L).sum(1)], 1)


def verlust(o, cls, H, V):
    """Wie in der Studie: gewichtete Klassen, stark gewichtete Punkte, Richtung nur auf dem Pfeil."""
    o = o.float()
    w = torch.tensor([0.4, 3.0, 1.5, 1.0, 0.8], device=o.device)
    seg = (F.cross_entropy(o[:, :5], cls, reduction="none") * w[cls]).mean()
    heat = ((1 + 25 * H) * F.binary_cross_entropy_with_logits(o[:, 5:8], H, reduction="none")).mean() * 4
    m = ((cls >= 1) & (cls <= 3)).float()
    richtung = (m * (o[:, 8:] - V).abs().sum(1)).sum() / (m.sum() + 1) * 0.3
    return seg + heat + richtung, torch.stack([seg, heat, richtung]).detach()


def wenden(T: dict, rng) -> dict:
    """Spiegeln, Vertauschen der Achsen und Farbfaktoren. Bilder NCHW als float."""
    x, c, i, t, X = T["im"], T["cls"], T["inst"], T["tips"].clone(), T["X"].clone()
    n = x.shape[-1] - 1
    da = t[..., 0] > -900
    for achse, dim in ((0, -1), (1, -2)):
        if rng.random() < .5:
            x, c, i = x.flip(dim), c.flip(dim), i.flip(dim)
            t[..., achse] = torch.where(da, n - t[..., achse], t[..., achse])
            X[..., achse] = n - X[..., achse]
    if rng.random() < .5:
        x, c, i = x.transpose(-1, -2), c.transpose(-1, -2), i.transpose(-1, -2)
        t, X = t[..., [1, 0, 2]], X.flip(-1)
    f = torch.as_tensor(rng.uniform(.85, 1.18, (len(x), 3, 1, 1)).astype(np.float32), device=x.device)
    return dict(im=(x * f).clamp(0, 255), cls=c, inst=i, tips=t, X=X)


def auf_geraet(b: dict, dev) -> dict:
    k = lambda a: torch.from_numpy(a).to(dev)
    return dict(im=k(b["im"]).permute(0, 3, 1, 2).float(), cls=k(b["cls"]).long(), inst=k(b["inst"]).long(), tips=k(b["tips"]), X=k(b["X"]))


def spitzen(o, tips, schwelle: float = .3, nah: float = 3.0, rand: float = 8.0):
    """Einfache Kontrollzahl: gefundene sichtbare Kontakte, vorhandene Kontakte, falsche Spitzen."""
    h = torch.sigmoid(o[:, 5:6].float())
    n = h.shape[-1]
    pk = ((h > schwelle) & (h == F.max_pool2d(h, 7, 1, 3)))[:, 0].cpu().numpy()
    tips = tips.cpu().numpy()
    da = gef = falsch = 0
    for p, t in zip(pk, tips):
        v, u = np.nonzero(p)
        t = t[t[:, 0] > -900]
        innen = lambda a, b: (a > rand) & (a < n - rand) & (b > rand) & (b < n - rand)
        s = t[(t[:, 2] > 0) & innen(t[:, 0], t[:, 1])]
        d = np.hypot(u[:, None] - t[None, :, 0], v[:, None] - t[None, :, 1]) if len(t) else np.full((len(u), 1), 99.)
        da += len(s)
        gef += sum(bool(len(u)) and np.hypot(u - a[0], v - a[1]).min() < nah for a in s)
        falsch += int(((d.min(1) > 2 * nah) & innen(u, v)).sum()) if len(u) else 0
    return int(gef), int(da), int(falsch)
