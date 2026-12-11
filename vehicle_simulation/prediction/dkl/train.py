"""Train DKL from chronologically windowed simulator logs."""

import argparse
from pathlib import Path

from ..paths import default_checkpoint_path


def train_cli(argv=None, *, kind, make_metric=None):
    parser = argparse.ArgumentParser(description=f'Train {kind.upper()} from raw driving logs.')
    parser.add_argument('log_dir', type=Path, help='Directory containing the curve and chicane logs')
    parser.add_argument('output', type=Path, nargs='?', default=default_checkpoint_path(kind))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--validation-logs', type=int, default=20, help='Number of complete logs held out for validation')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--max-epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != '.pt':
        parser.error('The checkpoint path must end in .pt.')
    if args.batch_size < 2 or min(args.validation_logs, args.max_epochs) < 1:
        parser.error('Use at least two examples per batch and positive validation and epoch counts.')

    import torch

    from .checkpoint import save_checkpoint
    from .dataset import load_history_split
    from .training import train_model

    cuda_available = torch.cuda.is_available()
    if args.device == 'cuda' and not cuda_available:
        parser.error('CUDA was requested, but PyTorch cannot access it.')
    device = ('cuda' if cuda_available else 'cpu') if args.device == 'auto' else args.device
    torch.manual_seed(args.seed)

    def report_epoch(epoch, train_loss, valid_loss):
        print(f'Epoch {epoch}/{args.max_epochs} | train_loss={train_loss:.6f} | val_neg_elbo={valid_loss:.6f}',
              flush=True)

    try:
        training, validation = load_history_split(args.log_dir, validation_logs=args.validation_logs, seed=args.seed)
        print(f'Training {kind.upper()} on {device} with {len(training[0])} training and '
              f'{len(validation[0])} validation windows', flush=True)
        metric = make_metric() if make_metric is not None else None
        model, epoch, loss = train_model(training, validation, device=device, epochs=args.max_epochs,
                                         batch_size=args.batch_size, metric=metric, on_epoch=report_epoch)
        checkpoint = save_checkpoint(model, args.output, kind=kind)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{kind.upper()} training: {error}\n')
    print(f'Saved {checkpoint} | best epoch={epoch} | val_neg_elbo={loss:.6f}')


def main(argv=None):
    train_cli(argv, kind='dkl')


if __name__ == '__main__':
    main()
