"""Train KM-DKL with the reference per-output kernel metric loss."""

from ..dkl.train import train_cli


def main(argv=None):
    from .loss import KernelMetricLoss

    train_cli(argv, kind='kmdkl', make_metric=KernelMetricLoss)


if __name__ == '__main__':
    main()
