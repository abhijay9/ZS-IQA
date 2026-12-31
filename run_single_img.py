import argparse

import torch

from distances import DISTANCES
from utils import PrepareImg, load_img, prepare_image
from zs_iqa import ZS_IQA

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-ref", '--ref_img', type=str, required=True, help='Reference image path')
    parser.add_argument("-dis", '--dis_img', type=str, required=True, help='Distorted image path')
    parser.add_argument("-m", '--model', type=str, default='dinov1', help='Model to use, see models.py')
    parser.add_argument("-d", '--distance', type=str, default='l2', choices=list(DISTANCES), help='Distance measure')
    parser.add_argument("-resizeHW", type=int, default=None, help='Resize height/width')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    metric = ZS_IQA(args.model, device)
    prepare = PrepareImg(args.resizeHW).prepare_image if args.resizeHW else prepare_image

    ref, dis = prepare(load_img(args.ref_img)), prepare(load_img(args.dis_img))
    print(f"Score: {metric.get_score(ref, dis, distance=args.distance)}")
