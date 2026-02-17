# Copyright (c) 2025.
#
# Train ControlNet-style EDM model:
#   - Backbone:   EDMPrecond(SongUNet)-style architecture
#   - New model:  ControlEDMPrecond(ControlSongUNet)
#   - Intended use: freeze backbone weights (loaded from pretrained EDM)
#                   and train only the ControlNet branch.

import os
import re
import json
import click
import torch
import dnnlib

from torch_utils import distributed as dist
from training import control_training_loop as training_loop   # You will implement this training loop.

import warnings
warnings.filterwarnings('ignore', 'Grad strides do not match bucket view strides')


#----------------------------------------------------------------------------
# Parse a comma separated list of numbers or ranges and return a list of ints.
# Example: '1,2,5-10' returns [1, 2, 5, 6, 7, 8, 9, 10].

def parse_int_list(s):
    if isinstance(s, list):
        return s
    ranges = []
    range_re = re.compile(r'^(\d+)-(\d+)$')
    for p in s.split(','):
        m = range_re.match(p)
        if m:
            ranges.extend(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            ranges.append(int(p))
    return ranges


class CommaSeparatedList(click.ParamType):
    """Click helper type for parsing comma-separated lists."""
    name = 'list'

    def convert(self, value, param, ctx):
        _ = param, ctx
        if value is None or value.lower() == 'none' or value == '':
            return []
        return value.split(',')


#----------------------------------------------------------------------------

@click.command()

# Main options.
@click.option('--outdir',        help='Where to save the results', metavar='DIR',
              type=str, required=True)
@click.option('--data',          help='Path to the dataset', metavar='ZIP|DIR',
              type=str, required=True)
@click.option('--cond',          help='Train class-conditional model', metavar='BOOL',
              type=bool, default=False, show_default=True)
@click.option('--arch',          help='Network architecture', metavar='ddpmpp|ncsnpp',
              type=click.Choice(['ddpmpp', 'ncsnpp']), default='ddpmpp', show_default=True)
@click.option('--precond',       help='Preconditioning & loss function', metavar='vp|ve|edm',
              type=click.Choice(['vp', 've', 'edm']), default='edm', show_default=True)
@click.option('--pde',     help='PDE name (e.g., darcy, burgers)',
              metavar='STR', type=str, default=None, show_default=True)

# Hyperparameters.
@click.option('--duration',      help='Training duration (in millions of images, Mimg)',
              metavar='MIMG', type=click.FloatRange(min=0, min_open=True),
              default=200, show_default=True)
@click.option('--batch',         help='Total batch size', metavar='INT',
              type=click.IntRange(min=1), default=512, show_default=True)
@click.option('--batch-gpu',     help='Limit batch size per GPU', metavar='INT',
              type=click.IntRange(min=1))
@click.option('--cbase',         help='Base channel multiplier override', metavar='INT',
              type=int)
@click.option('--cres',          help='Channels per resolution override', metavar='LIST',
              type=parse_int_list)
@click.option('--lr',            help='Learning rate (for trainable parameters, i.e., ControlNet branch)',
              metavar='FLOAT', type=click.FloatRange(min=0, min_open=True),
              default=1e-4, show_default=True)
@click.option('--ema',           help='EMA half-life (Mimg)', metavar='MIMG',
              type=click.FloatRange(min=0), default=0.5, show_default=True)
@click.option('--dropout',       help='Dropout probability', metavar='FLOAT',
              type=click.FloatRange(min=0, max=1), default=0.10, show_default=True)
@click.option('--augment',       help='Augment probability', metavar='FLOAT',
              type=click.FloatRange(min=0, max=1), default=0.0, show_default=True)
@click.option('--xflip',         help='Enable dataset x-flips', metavar='BOOL',
              type=bool, default=False, show_default=True)

@click.option('--pde_loss_scaling', help='Scaling factor for PDE loss term',
              metavar='FLOAT', type=click.FloatRange(min=-1, min_open=True),
              default=1e-3, show_default=True)
@click.option('--pde_tick',      help='When to start PDE loss (in kimg)',
              metavar='KIMG', type=click.IntRange(min=0),
              default=0, show_default=True)

# Performance.
@click.option('--fp16',          help='Enable mixed-precision training', metavar='BOOL',
              type=bool, default=False, show_default=True)
@click.option('--ls',            help='Global loss scaling factor', metavar='FLOAT',
              type=click.FloatRange(min=0, min_open=True),
              default=1, show_default=True)
@click.option('--bench',         help='Enable cuDNN benchmarking', metavar='BOOL',
              type=bool, default=True, show_default=True)
@click.option('--cache',         help='Cache dataset in CPU memory', metavar='BOOL',
              type=bool, default=True, show_default=True)
@click.option('--workers',       help='DataLoader worker processes', metavar='INT',
              type=click.IntRange(min=1), default=1, show_default=True)

# I/O.
@click.option('--desc',          help='String to include in result dir name', metavar='STR',
              type=str)
@click.option('--nosubdir',      help='Do not create a subdirectory for results',
              is_flag=True)
@click.option('--tick',          help='How often to print progress (in kimg)', metavar='KIMG',
              type=click.IntRange(min=1), default=50, show_default=True)
@click.option('--snap',          help='How often to save snapshots (in ticks)', metavar='TICKS',
              type=click.IntRange(min=1), default=50, show_default=True)
@click.option('--seed',          help='Random seed  [default: random]', metavar='INT',
              type=int)
@click.option('--resume',        help='Path/URL to pretrained EDM backbone pickle',
              metavar='PKL|URL', type=str)
@click.option('-n', '--dry-run', help='Print training options and exit', is_flag=True)

@click.option('--edm_model',     help='Key for predefined pretrained model path',
              metavar='STR',
              type=click.Choice([
                  'cifar10-uncond', 'cifar10-cond',
                  'darcy', 'burgers', 'helmholtz', 'poisson'
              ]),
              default='darcy', show_default=True)
@click.option('--init_sigma',    help='Initial noise level for one-/few-step sampler',
              metavar='FLOAT', type=click.FloatRange(min=0, min_open=True),
              default=1.5, show_default=True)
def main(**kwargs):
    """Train a ControlNet-EDM model for PDE-type data."""

    opts = dnnlib.EasyDict(kwargs)
    torch.multiprocessing.set_start_method('spawn')
    dist.init()

    # ---------------------------------------------------------------------
    # Preconditioning: for now, this script only supports EDM preconditioning.
    # ---------------------------------------------------------------------
    if opts.precond != 'edm':
        raise click.ClickException(
            'ControlEDMPrecond is currently implemented only for edm preconditioning. '
            'Please use --precond=edm.'
        )

    # ---------------------------------------------------------------------
    # Initialize config dict.
    # ---------------------------------------------------------------------
    c = dnnlib.EasyDict()
    c.dataset_kwargs = dnnlib.EasyDict(
        class_name='training.dataset.ImageFolderDataset',
        path=opts.data,
        use_labels=opts.cond,
        xflip=opts.xflip,
        cache=opts.cache,
    )
    c.data_loader_kwargs = dnnlib.EasyDict(
        pin_memory=True,
        num_workers=opts.workers,
        prefetch_factor=2,
    )

    c.network_kwargs = dnnlib.EasyDict()
    c.optimizer_kwargs = dnnlib.EasyDict(
        class_name='torch.optim.Adam',
        lr=opts.lr,
        betas=[0.9, 0.999],
        eps=1e-8,
    )

    c.init_sigma = opts.init_sigma
    c.use_fp16   = opts.fp16
    c.pde_loss_scaling = opts.pde_loss_scaling
    c.pde_tick         = opts.pde_tick

    # ---------------------------------------------------------------------
    # Validate dataset options.
    # ---------------------------------------------------------------------
    try:
        dataset_obj = dnnlib.util.construct_class_by_name(**c.dataset_kwargs)
        dataset_name = opts.edm_model  # used only for naming runs
        c.dataset_kwargs.resolution = dataset_obj.resolution
        c.dataset_kwargs.max_size   = len(dataset_obj)
        if opts.cond and not dataset_obj.has_labels:
            raise click.ClickException('--cond=True requires labels in dataset.json')
        del dataset_obj  # free memory
    except IOError as err:
        raise click.ClickException(f'--data: {err}')

    # ---------------------------------------------------------------------
    # Network architecture: ControlSongUNet + ControlEDMPrecond.
    # All common backbone and control parameters are defined here.
    # ---------------------------------------------------------------------
    if opts.arch == 'ddpmpp':
        base_kwargs = dict(
            model_type='ControlSongUNet',
            embedding_type='positional',
            encoder_type='standard',
            decoder_type='standard',
            channel_mult_noise=1,
            resample_filter=[1, 1],
            model_channels=128,
            channel_mult=[2, 2, 2],  # this matches your PDE models
        )
    elif opts.arch == 'ncsnpp':
        base_kwargs = dict(
            model_type='ControlSongUNet',
            embedding_type='fourier',
            encoder_type='residual',
            decoder_type='standard',
            channel_mult_noise=2,
            resample_filter=[1, 3, 3, 1],
            model_channels=128,
            channel_mult=[2, 2, 2],
        )
    else:
        raise click.ClickException(
            'ControlSongUNet is currently supported only for arch=ddpmpp or ncsnpp.'
        )

    # Preconditioning wrapper: use ControlEDMPrecond instead of EDMPrecond.
    c.network_kwargs.update(
        class_name='training.networks.ControlEDMPrecond',
        use_fp16=opts.fp16,
        **base_kwargs,
    )

    # Optional overrides for channel configuration.
    if opts.cbase is not None:
        c.network_kwargs.model_channels = opts.cbase
    if opts.cres is not None:
        c.network_kwargs.channel_mult = opts.cres

    # Condition branch: number of condition channels (e.g., a-field or u-field).
    c.network_kwargs.cond_in_channels = 1

    # Augmentation (optional).
    if opts.augment:
        c.augment_kwargs = dnnlib.EasyDict(
            class_name='training.augment.AugmentPipe',
            p=opts.augment,
        )
        c.augment_kwargs.update(
            xflip=1e8, yflip=1, scale=1, rotate_frac=1,
            aniso=1, translate_frac=1,
        )
        c.network_kwargs.augment_dim = 9
    else:
        c.augment_kwargs = None

    # ---------------------------------------------------------------------
    # Training options.
    # ---------------------------------------------------------------------
    c.total_kimg        = max(int(opts.duration * 1000), 1)
    c.ema_halflife_kimg = int(opts.ema * 1000)
    c.batch_size        = opts.batch
    c.batch_gpu         = opts.batch_gpu
    c.loss_scaling      = opts.ls
    c.cudnn_benchmark   = opts.bench
    c.kimg_per_tick     = opts.tick
    c.snapshot_ticks    = opts.snap
    c.pde         = opts.pde

    # Random seed.
    if opts.seed is not None:
        c.seed = opts.seed
    else:
        seed = torch.randint(1 << 31, size=[], device=torch.device('cuda'))
        torch.distributed.broadcast(seed, src=0)
        c.seed = int(seed)

    # ---------------------------------------------------------------------
    # Pretrained backbone / resume pkl.
    # These paths are used to initialize the ControlEDMPrecond backbone.
    # ---------------------------------------------------------------------
    resume_specs = {
        'darcy':          '',
        'burgers':        '',
        'helmholtz':      '',
        'poisson':        '',
        'ns':'',
    }

    # Default: use the edm_model key to pick a resume path as backbone.
    c.resume_pkl = resume_specs.get(opts.edm_model, None)
    # If user explicitly provides --resume, override the default.
    if opts.resume is not None:
        c.resume_pkl = opts.resume

    # ---------------------------------------------------------------------
    # Description string for naming the run directory.
    # ---------------------------------------------------------------------
    cond_str = 'cond' if c.dataset_kwargs.use_labels else 'uncond'
    dtype_str = 'fp16' if c.network_kwargs.use_fp16 else 'fp32'
    desc = (
        f'control-{dataset_name:s}-{cond_str:s}-'
        f'lr{opts.lr}-sigma{opts.init_sigma}-'
        f'gpus{dist.get_world_size():d}-batch{c.batch_size:d}-{dtype_str:s}'
    )
    if opts.desc is not None:
        desc += f'-{opts.desc}'

    # ---------------------------------------------------------------------
    # Pick output directory.
    # ---------------------------------------------------------------------
    if dist.get_rank() != 0:
        c.run_dir = None
    elif opts.nosubdir:
        c.run_dir = opts.outdir
    else:
        prev_run_dirs = []
        if os.path.isdir(opts.outdir):
            prev_run_dirs = [
                x for x in os.listdir(opts.outdir)
                if os.path.isdir(os.path.join(opts.outdir, x))
            ]
        prev_run_ids = [re.match(r'^\d+', x) for x in prev_run_dirs]
        prev_run_ids = [int(x.group()) for x in prev_run_ids if x is not None]
        cur_run_id = max(prev_run_ids, default=-1) + 1
        c.run_dir = os.path.join(opts.outdir, f'{cur_run_id:05d}-{desc}')
        assert not os.path.exists(c.run_dir)

    # ---------------------------------------------------------------------
    # Print options.
    # ---------------------------------------------------------------------
    dist.print0()
    dist.print0('Training options:')
    dist.print0(json.dumps(c, indent=2))
    dist.print0()
    dist.print0(f'Output directory:        {c.run_dir}')
    dist.print0(f'Dataset path:            {c.dataset_kwargs.path}')
    dist.print0(f'Class-conditional:       {c.dataset_kwargs.use_labels}')
    dist.print0(f'Network architecture:    {opts.arch}')
    dist.print0(f'Preconditioning & loss:  {opts.precond} (ControlEDMPrecond)')
    dist.print0(f'Number of GPUs:          {dist.get_world_size()}')
    dist.print0(f'Batch size:              {c.batch_size}')
    dist.print0(f'Mixed-precision:         {c.network_kwargs.use_fp16}')
    dist.print0()

    # Dry run?
    if opts.dry_run:
        dist.print0('Dry run; exiting.')
        return

    # ---------------------------------------------------------------------
    # Create output directory and log file.
    # ---------------------------------------------------------------------
    dist.print0('Creating output directory...')
    if dist.get_rank() == 0:
        os.makedirs(c.run_dir, exist_ok=True)
        with open(os.path.join(c.run_dir, 'training_options.json'), 'wt') as f:
            json.dump(c, f, indent=2)
        dnnlib.util.Logger(
            file_name=os.path.join(c.run_dir, 'log.txt'),
            file_mode='a',
            should_flush=True,
        )

    # ---------------------------------------------------------------------
    # Train.
    # ---------------------------------------------------------------------
    training_loop.training_loop(**c)


#----------------------------------------------------------------------------

if __name__ == "__main__":
    main()

#----------------------------------------------------------------------------
