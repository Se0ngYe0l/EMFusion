"""Train the Stage 3 emaciation classifier (EMFusion, or an image-/feature-only baseline).

Defaults are the paper's settings (Sec. 3.4): Adam, lr 5e-4, batch 4, 150 epochs,
cross-entropy, Small model, 11 features, the fixed 80:20 train/test split.

    # EMFusion, Small, 11 features (Table 5 best row)
    python scripts/train_classifier.py --data-root data --out runs/small_11

    # Table 5 grid / Table 6 baselines
    python scripts/train_classifier.py --features 8 --size large --out runs/large_8
    python scripts/train_classifier.py --modality image --out runs/image_only
    python scripts/train_classifier.py --modality meta --size base --out runs/meta_base

    # 5-fold cross-validation over total.csv, folds grouped by fish
    python scripts/train_classifier.py --kfold 5 --group-col fish_id --out runs/cv_small_11

Model selection (--selection):
  val   (default) best epoch on a validation split carved out of train.csv
  test  best epoch on test.csv (test metrics are then not an unbiased estimate)
  last  keep the final epoch
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from emfusion.data import EmaciationDataset  # noqa: E402
from emfusion.metrics import classification_metrics  # noqa: E402
from emfusion.models import SIZES, EMFusion  # noqa: E402


def get_args():
    root = os.environ.get("EMFUSION_DATA_ROOT", "./data")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=root)
    p.add_argument("--mask-dir", default=None, help="default: <data-root>/masks")
    p.add_argument("--train-csv", default=None, help="default: <data-root>/train.csv")
    p.add_argument("--test-csv", default=None, help="default: <data-root>/test.csv")
    p.add_argument("--cv-csv", default=None, help="CSV for --kfold (default: <data-root>/total.csv)")
    p.add_argument("--features", type=int, default=11, choices=[5, 8, 11])
    p.add_argument("--size", default="small", choices=list(SIZES))
    p.add_argument("--modality", default="fusion", choices=["fusion", "image", "meta"])
    p.add_argument("--fusion-dropout", type=float, default=0.1)
    p.add_argument("--preprocess", default="paper", choices=["paper", "full"],
                   help="mask input to the image encoder (see emfusion/data.py)")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--selection", default="val", choices=["val", "test", "last"])
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--kfold", type=int, default=0, help="k > 1 runs k-fold CV instead of the fixed split")
    p.add_argument("--group-col", default=None,
                   help="CSV column identifying the fish; keeps both images of a fish on the same side of every split")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default=os.environ.get("EMFUSION_DEVICE", "cuda:0"))
    p.add_argument("--out", required=True)
    return p.parse_args()


def loader(ds, idx, bs, train, workers):
    sub = Subset(ds, idx) if idx is not None else ds
    n = len(sub)
    # BatchNorm1d cannot train on a batch of 1
    return DataLoader(sub, batch_size=bs, shuffle=train, num_workers=workers,
                      drop_last=train and n % bs == 1)


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    ys, ps = [], []
    for mask, feats, y in dl:
        ps.append(model(mask.to(device), feats.to(device)).argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def split_val(targets, groups, frac, seed):
    idx = np.arange(len(targets))
    if groups is not None:
        tr, va = next(GroupShuffleSplit(1, test_size=frac, random_state=seed).split(idx, targets, groups))
        return tr, va
    return train_test_split(idx, test_size=frac, stratify=targets, random_state=seed)


def fit(args, train_dl, sel_dl, device, desc):
    torch.manual_seed(args.seed)
    model = EMFusion(args.features, args.size, args.modality, args.fusion_dropout, args.preprocess).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    crit = torch.nn.CrossEntropyLoss()

    best, best_state, history = -1.0, None, []
    for ep in tqdm(range(args.epochs), desc=desc):
        model.train()
        tot = n = 0
        for mask, feats, y in train_dl:
            mask, feats, y = mask.to(device), feats.to(device), y.to(device)
            loss = crit(model(mask, feats), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        row = {"epoch": ep + 1, "train_loss": tot / n}
        if sel_dl is not None:
            m = classification_metrics(*predict(model, sel_dl, device))
            row.update(sel_f1=m["f1"], sel_acc=m["accuracy"])
            if m["f1"] > best:
                best = m["f1"]
                best_state = model.checkpoint(epoch=ep + 1, selection=args.selection, sel_f1=best)
        history.append(row)
    if best_state is None:  # --selection last
        best_state = model.checkpoint(epoch=args.epochs, selection="last")
    final = EMFusion.from_checkpoint(best_state).to(device)
    return final, best_state, pd.DataFrame(history)


def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    mask_dir = args.mask_dir or os.path.join(args.data_root, "masks")
    np.random.seed(args.seed)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    if args.kfold > 1:
        ds = EmaciationDataset(args.cv_csv or os.path.join(args.data_root, "total.csv"), mask_dir, args.features,
                               args.preprocess)
        y = ds.targets
        if args.group_col:
            splitter = GroupKFold(args.kfold).split(np.zeros(len(y)), y, ds.data[args.group_col])
        else:
            splitter = StratifiedKFold(args.kfold, shuffle=True, random_state=args.seed).split(np.zeros(len(y)), y)
        results = []
        for k, (tr, va) in enumerate(splitter, 1):
            va_dl = loader(ds, va, args.batch_size, False, args.workers)
            model, ckpt, hist = fit(args, loader(ds, tr, args.batch_size, True, args.workers),
                                    None if args.selection == "last" else va_dl, device, f"fold {k}/{args.kfold}")
            m = classification_metrics(*predict(model, va_dl, device))
            torch.save(ckpt, os.path.join(args.out, f"fold{k}.pth"))
            hist.to_csv(os.path.join(args.out, f"history_fold{k}.csv"), index=False)
            results.append({"fold": k, **{key: m[key] for key in ("accuracy", "precision", "recall", "f1")}})
            print(f"fold {k}: " + "  ".join(f"{key}={m[key]:.4f}" for key in ("precision", "recall", "f1")))
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(args.out, "cv_results.csv"), index=False)
        print(df.drop(columns="fold").agg(["mean", "std"]).round(4).to_string())
        return

    train_ds = EmaciationDataset(args.train_csv or os.path.join(args.data_root, "train.csv"), mask_dir,
                                 args.features, args.preprocess)
    test_ds = EmaciationDataset(args.test_csv or os.path.join(args.data_root, "test.csv"), mask_dir,
                                args.features, args.preprocess)
    test_dl = loader(test_ds, None, args.batch_size, False, args.workers)

    tr_idx, sel_dl = None, None
    if args.selection == "val":
        groups = train_ds.data[args.group_col].to_numpy() if args.group_col else None
        tr_idx, va_idx = split_val(train_ds.targets, groups, args.val_frac, args.seed)
        sel_dl = loader(train_ds, va_idx, args.batch_size, False, args.workers)
    elif args.selection == "test":
        print("warning: --selection test picks the epoch on the test set; test metrics will be optimistic")
        sel_dl = test_dl

    model, ckpt, hist = fit(args, loader(train_ds, tr_idx, args.batch_size, True, args.workers), sel_dl, device, "train")
    m = classification_metrics(*predict(model, test_dl, device))
    torch.save(ckpt, os.path.join(args.out, "best.pth"))
    hist.to_csv(os.path.join(args.out, "history.csv"), index=False)
    with open(os.path.join(args.out, "test_metrics.json"), "w") as f:
        json.dump({"epoch": ckpt["epoch"], **m}, f, indent=2)
    print(f"epoch {ckpt['epoch']}  test precision={m['precision']:.4f}  recall={m['recall']:.4f}  f1={m['f1']:.4f}")


if __name__ == "__main__":
    main()
