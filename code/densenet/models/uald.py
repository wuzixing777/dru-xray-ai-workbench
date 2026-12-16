import os
import argparse
import torch
import torch.nn as nn
from torch import Tensor

from models.UALD.networks import get_net
from models.UALD.utils import get_config, update_config

def get_args():
    parser = argparse.ArgumentParser()
    # optional
    parser.add_argument("-C", "--config", default='models/UALD/config.yaml')
    parser.add_argument("-c", "--checkpoint", help='checkpoint path')
    parser.add_argument("-g", "--cuda_devices", default='0')
    parser.add_argument("-m", "--model", type=str, default='gln')
    parser.add_argument("-l", "--localNet", type=str, default='u2net')
    parser.add_argument("-n", "--name_list", nargs='+', type=str)
    parser.add_argument("-u", "--use_background_channel", action='store_true')
    # required
    # parser.add_argument("-r", "--run_name", type=str, required=True)
    # parser.add_argument("-d", "--run_dir", type=str, required=True, default='.runs')
    # parser.add_argument(
    #     "-p", "--phase", choices=['train', 'validate', 'test'], required=True)
    
    parser.add_argument(
        "-p", "--phase", choices=['train', 'validate', 'test'], default='test')
    return parser.parse_args(args=[])

def get_opts(args):
    opts = get_config(args.config)
    update_config(opts, args)
    return opts

def get_model(opts):
    modelname = opts.model
    model_opts = opts[modelname] if modelname in opts else {}
    localNet = model_opts['localNet'] if 'localNet' in model_opts else None
    dataset = opts['dataset']
    channel_params = {'in_channels': [], 'out_channels': []}
    is_2d_flags = []
    img_size_list = []
    for name in dataset['name_list']:
        size = dataset[name]['size']
        is_2d_flags.append(len(size) == 2)
        img_size_list.append(size)
        channel_params['in_channels'].append(1)
        channel_params['out_channels'].append(dataset[name]['num_landmark'])
    if opts.use_background_channel:
        li = channel_params['out_channels']
        for i in range(len(li)):
            li[i] += 1

    globalNet_params = channel_params.copy()
    localNet_params = channel_params.copy()

    if modelname.startswith('gln'):
        globalNet_params_final = model_opts['globalNet_params']
        for k, v in globalNet_params.items():
            globalNet_params_final[k] = v
        model = get_net(modelname)(get_net(localNet), localNet_params, globalNet_params_final)
    else:
        net_params = net_params = opts[modelname] if modelname in opts else dict()
        net_params.update(channel_params)
        model = get_net(modelname)(** net_params)

    ckpt_path = opts.checkpoint
    if not os.path.isabs(ckpt_path) and not os.path.isfile(ckpt_path):
        ckpt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "UALD", ckpt_path)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"UALD checkpoint not found: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(checkpoint['model_state_dict'])

    return model


class UALD(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        args = get_args()
        opts = get_opts(args)
        self.model = get_model(opts)


    def forward(self, x: Tensor) -> Tensor:
        output = self.model(x)  
        return output              # 'output', 'local_output_feature', 'local_middle_feature'