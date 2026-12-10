"""Extract and shuffle shared prediction samples from trusted scenario logs."""

import argparse
from pathlib import Path

from vehicle_simulation.prediction.gp.dataset import load_training_rows, save_training_rows
from vehicle_simulation.prediction.paths import default_sample_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log_dir', type=Path, help='Directory containing the curve and chicane log folders')
    parser.add_argument('output', type=Path, nargs='?', default=default_sample_path(),
                        help='Output .npz path (default: %(default)s)')
    parser.add_argument('--seed', type=int, help='Seed for the global shuffle')
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != '.npz':
        parser.error('The output path must end in .npz.')
    try:
        x, y = load_training_rows(args.log_dir, seed=args.seed)
        rows = save_training_rows(args.output, x, y)
    except ValueError as error:
        parser.exit(1, f'GP training data: {error}\n')
    print(f'Saved {rows} GP training rows to {args.output}')


if __name__ == '__main__':
    main()
