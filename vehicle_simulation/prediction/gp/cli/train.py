"""Train the independent multitask GP from an extracted dataset."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

from ...paths import default_checkpoint_path, default_sample_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, nargs='?', default=default_sample_path(),
                        help='Input .npz containing x and y arrays (default: %(default)s)')
    parser.add_argument('output', type=Path, nargs='?', default=default_checkpoint_path('gp'),
                        help='Output .pt checkpoint (default: %(default)s)')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto',
                        help='Training device (default: use CUDA when available)')
    parser.add_argument('--holdout', type=int, default=150, help='Number of validation rows (default: 150)')
    parser.add_argument('--max-epochs', type=int, help='Maximum training epochs')
    args = parser.parse_args(argv)
    if args.dataset.suffix.lower() != '.npz' or args.output.suffix.lower() != '.pt':
        parser.error('Provide an input .npz dataset and an output .pt checkpoint.')
    if args.holdout < 1 or (args.max_epochs is not None and args.max_epochs < 1):
        parser.error('--holdout and --max-epochs must be positive.')

    import torch

    from ...training_data import read_training_arrays
    from ..training import GPControllerApproximate

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    try:
        samples = read_training_arrays(args.dataset)
        gp = GPControllerApproximate(samples, enable_GPU=device == 'cuda', holdout=args.holdout)
    except (BadZipFile, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'GP training: {error}\n')

    def report_epoch(epoch, train_loss, valid_loss):
        progress = str(epoch) if args.max_epochs is None else f'{epoch}/{args.max_epochs}'
        print(f'Epoch {progress} | train_loss={train_loss:.6f} | val_loss={valid_loss:.6f}', flush=True)

    print(f'Training GP on {gp.device} with {len(gp.train_x)} training rows and '
          f'{len(gp.test_x)} validation rows…', flush=True)
    history = gp.train(max_epochs=args.max_epochs, on_epoch_end=report_epoch)
    checkpoint = gp.save_model(args.output)
    print(f'Saved {checkpoint} after {len(history)} epoch(s).')


if __name__ == '__main__':
    main()
