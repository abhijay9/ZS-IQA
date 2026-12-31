import argparse
import os

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from datasets import get_dataset
from distances import DISTANCES
from utils import PrepareImg, load_img, prepare_image
from zs_iqa import ZS_IQA


class PairDataset(Dataset):
    """Loads image pairs in worker processes, so that the GPU does not wait for them."""

    def __init__(self, items, resizeHW=None, robustness=None, pct_shift=1):
        self.items = items
        self.prepare = PrepareImg(resizeHW).prepare_image if resizeHW else prepare_image
        self.kwargs = dict(robustness_distortion=robustness, pct_shift=pct_shift)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        dis = self.prepare(load_img(item["dis_im"], ref=False, **self.kwargs))
        ref = self.prepare(load_img(item["ref_im"], ref=True, **self.kwargs))
        return item, dis, ref


def first(batch):
    return batch[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-dat", '--dataset', type=str, default='live', help='datasets to test on: [live],[tid2013],[pipal]')
    parser.add_argument("-root", '--data_root', type=str, default=None, help='folder of the dataset (default: $ZSIQA_DATA/<dataset>, or data/<dataset>)')
    parser.add_argument("-m", '--model', type=str, default='dinov1', help='models to test, see models.py')
    parser.add_argument("-d", '--distance', type=str, default='l2', choices=list(DISTANCES), help='distance measure')
    parser.add_argument("-s", '--saveas', type=str, default='save', help='save results in filename')
    parser.add_argument("-sdir", '--savedir', type=str, default='results', help='save results dir')
    parser.add_argument("-r", '--resizeHW', type=int, default=None, help='most common value is 256')
    parser.add_argument("-rob", '--robustness', type=str, default=None, choices=['tra', 'sca', 'rot'], help='robustness test')
    parser.add_argument("-pct", '--pctPixels', type=int, default=1, help='strength of the robustness distortion')
    parser.add_argument("-bs", '--batch_size', type=int, default=32, help='number of 224x224 windows per batch')
    parser.add_argument("-w", '--workers', type=int, default=4, help='image loading processes')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True

    data = PairDataset(get_dataset(args.dataset, args.data_root), args.resizeHW, args.robustness, args.pctPixels)
    loader = DataLoader(data, batch_size=1, collate_fn=first, num_workers=args.workers, pin_memory=device.type == 'cuda')

    # Reference features are reused; keep them within a quarter of the GPU memory.
    cache_size = torch.cuda.get_device_properties(device).total_memory // 4 if device.type == 'cuda' else 2 ** 30
    metric = ZS_IQA(args.model, device, batch_size=args.batch_size, cache_size=cache_size)

    os.makedirs(args.savedir, exist_ok=True)
    suffix = f"_{args.robustness}-{args.pctPixels}" if args.robustness else ""
    with open(os.path.join(args.savedir, f"{args.dataset}_{args.saveas}{suffix}.csv"), "w") as f:
        f.write("dis,ref,mos,pred\n")
        for item, dis, ref in tqdm(loader):
            d = metric.get_score(ref, dis, distance=args.distance, ref_key=item["ref_im"])
            f.write(f"{os.path.basename(item['dis_im'])},{os.path.basename(item['ref_im'])},{float(item['mos'])},{d}\n")
