"""Default locations used by the GP commands."""

from ..paths import default_checkpoint_path as _default_checkpoint_path
from ..paths import default_sample_path

__all__ = ['default_checkpoint_path', 'default_sample_path']


def default_checkpoint_path():
    return _default_checkpoint_path('gp')
