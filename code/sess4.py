"""sess4.py - SESS (Zhao et al. 2020) on the pillar detector of semidet3d.py, first-pass check (S-train).

    python p4/sess4.py --model sess
Data, metric, reference and rules are those of semidet3d.py (KITTI object LiDAR, 10 % labelled; the paper uses indoor scenes). No pseudo
labels: student and EMA teacher see different random transformations and point subsets, and the consistency of centres, classes and sizes
of their closest proposals is the unsupervised loss. Compact re-implementation, not the authors' code.
"""
import torch
import torch.nn.functional as F

import semidet3d as S

S.NOTES.clear()
S.NOTES["sess"] = ("SESS (Zhao et al. 2020): consistency of centre, class and size between the proposals of student and EMA teacher under "
                   "different transformations, no pseudo labels")
_target, _focal, _reg, _aug = S.target, S.focal, S.reg_loss, S.aug
box = {}


def pseudo(m, tea, p, t):
    lo, rg = tea(torch.where((torch.rand(p.shape[:2], device=p.device) < 0.2)[..., None], torch.full_like(p, -99.0), p))
    b, s, _ = S.decode(torch.sigmoid(lo), rg)
    box["w"] = s
    return b, s, None, None


def reg_loss(rg, idx, r, w):
    if "w" not in box:
        return _reg(rg, idx, r, w)
    return consistency(rg, r, idx)


def consistency(rg, r, idx):
    """teacher proposals (in the student frame) against the closest student proposals"""
    s, lo = box.pop("w"), box.pop("lo")
    b, q, _ = S.decode(torch.sigmoid(lo), rg)
    tc = torch.stack([(idx // S.S + r[..., 0]) * S.CELL, (idx % S.S + r[..., 1]) * S.CELL - 25.6], -1)
    d = torch.cdist(tc.float(), b[..., 1:3])
    dm, k = d.min(-1)
    g = b.gather(1, k[..., None].expand(-1, -1, 8))
    ds = d.min(1).values
    near = (dm < 2) * s
    c = (near * dm).sum() / near.sum().clamp_min(1) + ((ds < 2) * q * ds).sum() / ((ds < 2) * q).sum().clamp_min(1)
    size = ((g[..., 4:7].log() - r[..., 3:6]).abs().sum(-1) * near).sum() / near.sum().clamp_min(1)
    i = idx[:, None].expand(-1, S.NC, -1)
    ps = torch.sigmoid(lo).flatten(2).gather(2, i)                                                       # student class scores at the teacher centres
    cls = ((ps - box.pop("ts").to(ps.dtype)) ** 2).sum(1).mean()
    return c + size + 2 * cls


def focal(lo, hm, w=None):
    if "w" not in box:
        return _focal(lo, hm, w)
    box["lo"] = lo                                                                                    # the class term is inside the consistency
    return lo.sum() * 0


def target(b, w):
    o = _target(b, w)
    if "w" in box:
        box["ts"] = F.one_hot(b[..., 0].long().clamp(0, S.NC - 1), S.NC).transpose(1, 2) * w[:, None]
    return o


S.pseudo, S.reg_loss, S.focal, S.target = pseudo, reg_loss, focal, target

if __name__ == "__main__":
    import argparse
    _add = argparse.ArgumentParser.add_argument

    def add(self, *a, **k):                                                                            # same command line, other model list
        if a and a[0] == "--model":
            k["choices"] = ["sess"]
        return _add(self, *a, **k)
    argparse.ArgumentParser.add_argument = add
    S.main()
