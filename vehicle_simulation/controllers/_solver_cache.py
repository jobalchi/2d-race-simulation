"""Persist compiled acados solvers and check whether they can be reused."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import sys

import casadi as ca

from vehicle_simulation.common.files import atomic_output

from ._acados import build_solver, load_solver


@contextmanager
def _build_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.build.lock').open('ab') as lock:
        if os.name == 'posix':
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _build_metadata(ocp, directory, configuration):
    from acados_template.utils import get_shared_lib_ext, get_shared_lib_prefix, make_object_json_dumpable

    lib_dir = Path(ocp.code_gen_opts.acados_lib_path).resolve()
    prefix, extension = get_shared_lib_prefix(), get_shared_lib_ext()
    libraries = [lib_dir / f'{prefix}{name}{extension}' for name in ('acados', 'hpipm', 'blasfeo')]
    commit_file = lib_dir / 'git_commit_hash'
    try:
        template_version = version('acados-template')
    except PackageNotFoundError:
        template_version = None
    environment = {
        'platform': sys.platform,
        'architecture': platform.machine(),
        'casadi_version': ca.__version__,
        'acados_template_version': template_version,
        'acados_commit': commit_file.read_text().strip() if commit_file.is_file() else None,
        'acados_lib_path': str(lib_dir),
        'native_libraries': {path.name: _file_digest(path) for path in libraries if path.is_file()},
    }
    ocp_data = ocp.to_dict()
    # Every stage supplies its own parameters, so initial parameter values are not part of the build identity.
    formulation = {key: ocp_data[key] for key in ('model', 'dims', 'cost', 'constraints', 'solver_options')}
    formulation_bytes = json.dumps(formulation, sort_keys=True, default=make_object_json_dumpable).encode()
    metadata = dict(schema_version=1, directory=str(directory), environment=environment,
                    configuration=dict(configuration, bounds=ocp_data['constraints']),
                    formulation=sha256(formulation_bytes).hexdigest())
    signature = sha256(json.dumps(metadata, sort_keys=True, default=make_object_json_dumpable).encode()).hexdigest()
    return metadata, signature


def _load_cached_solver(directory, json_file, manifest_file, signature):
    try:
        manifest = json.loads(manifest_file.read_text())
        if not isinstance(manifest, dict) or manifest.get('signature') != signature:
            return None
        generated_json = (directory / manifest['build_json']).resolve()
        library = (directory / manifest['library']).resolve()
        generated_json.relative_to(directory)
        library.relative_to(directory)
        if (_file_digest(json_file) != manifest['ocp_sha256']
                or _file_digest(generated_json) != manifest['ocp_sha256']
                or _file_digest(library) != manifest['library_sha256']):
            return None
        return load_solver(generated_json), generated_json
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def cached_solver(ocp, directory, configuration):
    """Load compatible artifacts or compile a new solver under the supplied directory."""
    from acados_template.utils import make_object_json_dumpable

    directory = Path(directory).expanduser().resolve()
    json_file, manifest_file = directory / 'ocp.json', directory / 'manifest.json'
    metadata, signature = _build_metadata(ocp, directory, configuration)
    with _build_lock(directory):
        cached = _load_cached_solver(directory, json_file, manifest_file, signature)
        if cached is not None:
            print(f'Loaded cached acados solver {ocp.model.name}', flush=True)
            return cached

        print(f'Building acados solver {ocp.model.name} in {directory}', flush=True)
        # Keep each generated library at a unique path while other processes may have it loaded.
        solver = build_solver(ocp, directory / 'builds')
        build_json = Path(ocp.code_gen_opts.json_file).resolve()
        generated_json = build_json.read_bytes()
        library = Path(solver.shared_lib_name).resolve()
        manifest = dict(metadata, signature=signature, build_json=str(build_json.relative_to(directory)),
                        library=str(library.relative_to(directory)),
                        ocp_sha256=sha256(generated_json).hexdigest(), library_sha256=_file_digest(library))
        with atomic_output(json_file) as stream:
            stream.write(generated_json)
        with atomic_output(manifest_file) as stream:
            stream.write(json.dumps(manifest, indent=2, sort_keys=True,
                                    default=make_object_json_dumpable).encode() + b'\n')
        return solver, build_json
