"""Train the MLP on the shared prediction dataset."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

from ...paths import default_checkpoint_path, default_sample_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, nargs='?', default=default_sample_path(),
                        help='Input .npz with x and y arrays (default: %(default)s)')
    parser.add_argument('output', type=Path, nargs='?', default=default_checkpoint_path('mlp'),
                        help='Output .pt checkpoint (default: %(default)s)')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto',
                        help='Training device (default: CUDA when available)')
    parser.add_argument('--holdout', type=int, default=150, help='Number of validation rows (default: 150)')
    parser.add_argument('--max-epochs', type=int, default=100, help='Maximum training epochs (default: 100)')
    parser.add_argument('--seed', type=int, default=42, help='Training random seed (default: 42)')
    args = parser.parse_args(argv)
    if args.dataset.suffix.lower() != '.npz' or args.output.suffix.lower() != '.pt':
        parser.error('Provide an input .npz dataset and an output .pt checkpoint.')
    if args.holdout < 1 or args.max_epochs < 1:
        parser.error('--holdout and --max-epochs must be positive.')

    import torch

    from ...training_data import read_training_arrays
    from ..checkpoint import save_checkpoint
    from ..training import train_mlp

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA was requested for MLP training, but PyTorch cannot access it.')
    torch.manual_seed(args.seed)

    def report_epoch(epoch, train_loss, valid_loss):
        print(f'Epoch {epoch}/{args.max_epochs} | train_nll={train_loss:.6f} | val_nll={valid_loss:.6f}', flush=True)

    try:
        samples = read_training_arrays(args.dataset)
        print(f'Training MLP on {device} using {args.dataset}', flush=True)
        model, history = train_mlp(samples, holdout=args.holdout, max_epochs=args.max_epochs,
                                   device=device, on_epoch_end=report_epoch)
        checkpoint = save_checkpoint(model, args.output)
    except (BadZipFile, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'MLP training: {error}\n')
    best_epoch, (_, best_loss) = min(enumerate(history, start=1), key=lambda item: item[1][1])
    print(f'Saved {checkpoint} | best epoch={best_epoch} | val_nll={best_loss:.6f}')


if __name__ == '__main__':
    main()
