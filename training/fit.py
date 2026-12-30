"""Train the small temporal classifier, export plain weights and evaluate a fixed candidate."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from vocalgap.features import DIM
from vocalgap.model import Detector, WIDTH, DILATIONS, SIZE
from vocalgap.gaps import find_gaps
from .examples import GROUPS, FRAMES


def block(inputs, kernel, dilation):
    return nn.Sequential(nn.Conv1d(inputs, WIDTH, kernel, padding=(kernel//2)*dilation,
                                  dilation=dilation, bias=False), nn.BatchNorm1d(WIDTH))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = block(DIM, 5, 1)
        self.layers = nn.ModuleList(block(WIDTH, 3, d) for d in DILATIONS)
        self.output = nn.Conv1d(WIDTH, 1, 1)
        self.dropout = nn.Dropout1d(.08)

    def forward(self, x):
        x = self.front(x).relu()
        for layer in self.layers:
            x = (x + self.dropout(layer(x))).relu()
        return self.output(x)[:, 0]


def export(net, path):
    net.eval()
    arrays = []
    for layer in [net.front, *net.layers, net.output]:
        conv = fuse_conv_bn_eval(*layer) if layer is not net.output else layer
        arrays.extend((conv.weight.detach().permute(2, 1, 0).numpy().reshape(-1), conv.bias.detach().numpy()))
    weights = np.concatenate(arrays).astype("<f4")
    assert weights.size == SIZE
    weights.tofile(path)


def data(root, split):
    fields = []
    sources = {}
    for i, group in enumerate(GROUPS):
        with np.load(root / f"{split}-{group}.npz") as cache:
            x, y, rms = [cache[k] for k in ("x", "y", "rms")]
            fields.append((x, y, rms, np.full(len(y), i)))
            sources[group] = dict(files=int(cache["count"]), scenes=len(y),
                                  file_list_sha256=str(cache["file_list_sha256"]))
    x, y, rms, group_id = [np.concatenate(column) for column in zip(*fields)]
    return torch.from_numpy(x.swapaxes(1, 2).copy()).float(), torch.from_numpy(y).float(), rms, group_id, sources


@torch.inference_mode()
def classify(net, samples):
    net.eval()
    return torch.cat([net(batch).sigmoid() for batch in samples.split(32)]).numpy()


def metrics(pred, y):
    yes = y.astype(bool)
    tp = int(np.logical_and(pred, yes).sum())
    fp = int(np.logical_and(pred, ~yes).sum())
    fn = int(np.logical_and(~pred, yes).sum())
    return dict(f1=round(2*tp / max(1, 2*tp+fp+fn), 5), precision=round(tp/max(1,tp+fp), 5),
                recall=round(tp/max(1,tp+fn), 5), frames=int(y.size))


def selection(p, y):
    n, bad, proposed, voiced, covered = 0, 0, 0, 0, 0
    for pred, actual in zip(p, y):
        gaps = find_gaps(pred, np.ones_like(pred), 8)
        covered += int(len(gaps) > 0)
        for g in gaps:
            n += 1
            idx = int(g.cue * 50)
            bad += int(actual[max(0, idx-3):idx+4].any())
            a, b = round(g.start*50), round(g.end*50)
            proposed += b - a
            voiced += int(actual[a:b].sum())
    return dict(scenes=len(y), scenes_with_cues=covered, cues=n, cues_near_voice=bad,
                suggested_frames=proposed, voiced_suggested_frames=voiced)


def report(net, root, split, rms_db):
    x, y, rms, ids, sources = data(root, split)
    y = y.numpy()
    p = classify(net, x)
    result = {"sources": sources}
    for i, group in enumerate((*GROUPS, "all")):
        sel = ids == i if group != "all" else np.ones_like(ids, dtype=bool)
        result[group] = dict(model=metrics(p[sel] >= .5, y[sel]),
                             rms=metrics(rms[sel] >= rms_db, y[sel]),
                             proposals=selection(p[sel], y[sel]),
                             rms_proposals=selection((rms[sel] >= rms_db).astype(float), y[sel]))
    return result


def train(root, out, epochs, seed, threads):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    out.mkdir(exist_ok=False, parents=True)
    x, y, _, _, train_sources = data(root, "train")
    dev_x, dev_y, rms, _, _ = data(root, "dev")
    dev = dev_y.numpy()
    rms_db = max(range(-55, 1), key=lambda k: metrics(rms >= k, dev)["f1"])
    print("Training", list(x.shape), "RMS threshold", rms_db, "dB", flush=True)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00015)
    best, chosen, history = -1, 0, []
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(1, epochs+1):
        start = time.monotonic()
        net.train()
        for idx in torch.randperm(len(x)).split(24):
            loss = loss_fn(net(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.)
            opt.step()
        scheduler.step()
        scores = classify(net, dev_x)
        quality = metrics(scores >= .5, dev)
        history.append(quality)
        if quality["f1"] > best:
            best, chosen = quality["f1"], epoch
            state = copy.deepcopy(net.state_dict())
        print(epoch, quality, f"{time.monotonic()-start:.1f}s", flush=True)
    net.load_state_dict(state)
    binary = out / "vocalgap.bin"
    export(net, binary)
    direct = classify(net, dev_x[:5])
    deployed = Detector(binary)
    delta = max(float(np.max(abs(deployed.forward(item.numpy().T) - wanted)))
                for item, wanted in zip(dev_x[:5], direct))
    if delta > .0001:
        raise ValueError(f"Export differed by {delta}")
    stats = dict(seed=seed, threads=threads, epochs=epochs, selected_epoch=chosen,
                 exported_floats=SIZE, training=train_sources, validation_history=history,
                 rms_db=rms_db, max_export_difference=delta,
                 validation=report(net, root, "dev", rms_db), test=report(net, root, "test", rms_db))
    (out / "scores.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("Selected", chosen, stats["test"]["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--seed", type=int, default=7031)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    train(args.features, args.output, args.epochs, args.seed, args.threads)
