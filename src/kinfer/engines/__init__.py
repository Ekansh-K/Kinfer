"""NInfer v3 engine interface for Qwen4-35B-A3B on Kaggle dual T4 GPUs."""
from .base import BaseServer, checkout, cuda_driver_options, download_model_bundle, environment
from .ninfer import NinferServer, attach_dflash2_q8_0, build_ninfer


def build_engine(engine, protocol, scratch, output, export=False, patch_file=None, source_revision=None,
                 build_sm75_fork=False, root=None):
    if engine == 'ninfer':
        return build_ninfer(
            protocol, scratch, output, export=export,
            patch_file=patch_file, source_revision=source_revision,
            build_sm75_fork=build_sm75_fork, root=root,
        )
    raise ValueError(f'Unsupported engine: {engine}')


def create_server(engine, binary, bundle, profile, protocol, output):
    if engine == 'ninfer':
        return NinferServer(binary, bundle, profile, protocol, output)
    raise ValueError(f'Unsupported engine: {engine}')


__all__ = [
    'BaseServer', 'NinferServer',
    'attach_dflash2_q8_0', 'build_engine', 'build_ninfer',
    'checkout', 'create_server', 'cuda_driver_options',
    'download_model_bundle', 'environment',
]
