import os
from glob import glob


def get_dataset(dataset, root=None):
    """Return a list of ``{"ref_im", "dis_im", "mos"}`` for ``live``, ``tid2013`` or ``pipal``."""
    if dataset not in LOADERS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {list(LOADERS)}.")
    root = root or os.path.join(os.environ.get("ZSIQA_DATA", "data"), dataset)
    items = LOADERS[dataset](root)
    if not items:
        raise FileNotFoundError(f"No {dataset} images found in {root}.")
    return items


def _item(root, ref, dis, mos):
    return {"ref_im": os.path.join(root, ref), "dis_im": os.path.join(root, dis), "mos": float(mos)}


def load_live(root):
    """LIVE release 2, as distributed (realigned DMOS, reference copies excluded)."""
    from scipy.io import loadmat
    dmos = loadmat(os.path.join(root, "dmos_realigned.mat"))
    refs = loadmat(os.path.join(root, "refnames_all.mat"))["refnames_all"][0]
    names = [f"{folder}/img{i + 1}.bmp"
             for folder, n in (("jp2k", 227), ("jpeg", 233), ("wn", 174), ("gblur", 174), ("fastfading", 174))
             for i in range(n)]
    return [_item(root, "refimgs/" + str(ref[0]), name, mos)
            for name, ref, mos, orig in zip(names, refs, dmos["dmos_new"][0], dmos["orgs"][0]) if not orig]


def load_tid2013(root):
    """TID2013, as distributed. The score is ``100 - MOS``."""
    refs = {os.path.basename(p).lower(): os.path.relpath(p, root) for p in glob(os.path.join(root, "reference_images/*"))}
    dists = {os.path.basename(p).lower(): os.path.relpath(p, root) for p in glob(os.path.join(root, "distorted_images/*"))}
    with open(os.path.join(root, "mos_with_names.txt")) as f:
        rows = [line.split() for line in f if line.strip()]
    return [_item(root, refs[name.split("_")[0].lower() + ".bmp"], dists[name.lower()], 100. - float(mos)) for mos, name in rows]


def load_pipal(root):
    """PIPAL training set: ``Train_Ref``, ``Train_Dis`` and ``Train_Label``."""
    items = []
    for path in sorted(glob(os.path.join(root, "Train_Label/*"))):
        with open(path) as f:
            for line in f:
                name, mos = line.strip().split(",")
                items.append(_item(root, "Train_Ref/" + name.split("_")[0] + ".bmp", "Train_Dis/" + name, mos))
    return items


LOADERS = {"live": load_live, "tid2013": load_tid2013, "pipal": load_pipal}
