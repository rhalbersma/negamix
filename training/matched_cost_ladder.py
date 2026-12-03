# SPDX-License-Identifier: BSL-1.0
"""Read-only loading of H1 network checkpoints (design 4.1, G-LADDER), from a calibration-controller checkout (#105,
never modified) or from this repository.

Sources (each pinned by SHA-256 in the plan):
* `resume-zip`: a member of a controller resume archive (results/calibration/report/primary/<game>-resume.zip), the
  certified lane's checkpoints; the member's bytes are hashed against the certificate's artifact SHA-256;
* `capacity-pack`: a #104 width-ladder pack (results/nnue-capacity/checkpoints/*.zip, content-addressed, each tensor
  verified by the controller's own reader); the archive file is pinned, and the member is restored with the
  controller's `pack_capacity_checkpoints.restore` in an isolated interpreter;
* `checkpoint`: a checkpoint file of this repository (smoke inputs).

`export` runs `s0_export.py` with the controller's code only (isolated interpreter), as the S0 driver does; `prepare`
adds chart identity with the engine (the driver's `engine_network` refuses on any difference), NumPy and native
parity, and the units check, which are the G-LADDER, G-INF and G-SCORE evidence.
"""

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

import native_provider
import native_s0_driver as driver

ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path):
    with open(path, 'rb') as s:
        return hashlib.file_digest(s, 'sha256').hexdigest()


def materialize(source, controller, scratch):
    """The checkpoint file for `source`, verified; returns (path, provenance)."""
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    kind = source['kind']
    if kind == 'checkpoint':
        path = (ROOT/source['path']).resolve()
        digest = sha256_file(path)
        if digest != source['sha256']:
            raise driver.Refusal(f"{source['path']}: sha256 {digest} differs from the plan")
        return path, dict(kind=kind, path=source['path'], sha256=digest)
    if controller is None:
        raise driver.Refusal(f'{kind} needs a controller checkout')
    archive = Path(controller)/source['archive']
    if not archive.is_file():
        raise driver.Refusal(f"{source['archive']}: not reachable in the controller checkout")
    if kind == 'resume-zip':
        with zipfile.ZipFile(archive) as z:
            data = z.read(source['member'])
        digest = hashlib.sha256(data).hexdigest()
        if digest != source['sha256']:
            raise driver.Refusal(f"{source['member']}: sha256 {digest} differs from the certificate's")
        out = scratch/hashlib.sha256(source['member'].encode()).hexdigest()[:16]/'checkpoint.pt.gz'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        return out, dict(kind=kind, archive=source['archive'], member=source['member'], sha256=digest,
                         archive_sha256=sha256_file(archive))
    if kind == 'capacity-pack':
        digest = sha256_file(archive)
        if digest != source['archive_sha256']:
            raise driver.Refusal(f"{source['archive']}: sha256 {digest} differs from the plan")
        target = scratch/digest[:16]
        code = ('import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); '
                'from pack_capacity_checkpoints import restore; restore(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])')
        subprocess.run([sys.executable, '-I', '-c', code, str(Path(controller)/'training'), str(archive), str(target),
                        source['member']], check=True)
        out = target/source['member']
        if not out.is_file():
            raise driver.Refusal(f"{source['member']}: not in {source['archive']}")
        return out, dict(kind=kind, archive=source['archive'], archive_sha256=digest, member=source['member'])
    raise driver.Refusal(f'unknown checkpoint source {kind}')


def export(controller, checkpoint, out):
    """S0 export with the controller's own code (isolated interpreter); returns the loaded export."""
    subprocess.run([sys.executable, '-I', str(ROOT/'training'/'s0_export.py'), str(Path(controller)/'training'),
                    str(checkpoint), str(out)], check=True)
    with np.load(out, allow_pickle=False) as data:
        return driver.Export({k: data[k] for k in data.files})


def prepare(network_id, seed, source, game, controller, scratch, module):
    """One network for one seed: materialize, export, chart identity, parity, units. Returns the evidence dict and
    writes the export to scratch (the worker builds its native network from it)."""
    path, provenance = materialize(source, controller, scratch)
    out = Path(scratch)/f'{network_id}-{seed}.npz'
    ex = export(controller, path, out)
    meta = json.loads(str(ex['meta']))
    _, model = driver.engine_network(ex, game, module, 'numpy')           # refuses on any chart difference
    parity = driver.parity(model, ex)
    native = driver.cross_parity(driver.NativeIncrementalNNUE(ex), model, ex)
    net = native_provider.from_export(ex, module)
    acc = float(np.abs(net.accumulators().reshape(ex['ref_accumulators'].shape) - ex['ref_accumulators']).max())
    units = max(abs(float(module.exploit(game, ex['test_uniform'])) - float(ex['exploit_uniform'])),
                abs(float(module.exploit(game, ex['test_dirichlet'])) - float(ex['exploit_dirichlet'])))
    return dict(id=network_id, seed=seed, export=str(out), provenance=provenance, meta=meta, chart_identity=True,
                parity=dict(numpy_policy=parity['policy_max_abs'], numpy_value=parity['value_max_abs'],
                            numpy_accumulator=parity['incremental_accumulator_max_abs'],
                            **{f'native_{k}': v for k, v in native.items() if isinstance(v, float)},
                            native_reconstructor_accumulator=acc),
                exploit_units_max_abs=units, parameters=int(net.parameter_bytes//8),
                parameter_bytes=int(net.parameter_bytes))
