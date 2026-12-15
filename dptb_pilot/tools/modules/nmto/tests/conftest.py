from pathlib import Path
import json
import struct
import sys
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'full_codex_plugin/dptb-pilot-full'))
from dptb_pilot.tools.modules.nmto.tests.preview import preview_runtime
_preview = preview_runtime()
sys.path.insert(0, _preview.name)


@pytest.fixture
def kmat(tmp_path):
    def write(version='1.1', name='KMAT', nan=False):
        file = tmp_path / name
        energies = [-3., -1., 1., 3.]
        points = [i / 5 for i in range(5)]
        with file.open('wb') as stream:
            stream.write(('KMATv' + version).encode())
            header = [1, 0, 1, 5, 4, 1, 1, 5]
            if version == '1.1': header.insert(0, 1)
            stream.write(struct.pack('<' + 'i'*len(header), *header))
            stream.write(struct.pack('<3d', 10., 0., 0.))
            stream.write(struct.pack('<4d', *energies))
            stream.write(np.array([[0., 0., k] for k in points], dtype='<f8').tobytes())
            stream.write(np.full(5, .2, dtype='<f8').tobytes())
            for ik, k in enumerate(points):
                h = -2 * np.cos(2*np.pi*k)
                stream.write(struct.pack('<2i', 1, ik+1))
                matrices = [(e-h, 1.) for e in energies]
                if nan: matrices[0] = (np.nan, 1.)
                data = np.array(matrices, dtype='<c16').tobytes()
                if version == '1.1': stream.write(data)
                stream.write(data)
                stream.write(np.array([h, 1.], dtype='<c16').tobytes())
        return file
    return write


@pytest.fixture
def transport(tmp_path):
    source = tmp_path / 'transport'
    (source / 'open').mkdir(parents=True)
    (source / 'adaptive').mkdir()
    (source / 'open/geometry.json').write_text(json.dumps({'area_A2': 10.}))
    records = []
    tau = .5
    s = np.array([[np.sqrt(1-tau), 1j*np.sqrt(tau)], [1j*np.sqrt(tau), np.sqrt(1-tau)]])
    raw = np.empty((2, 4)); raw[:, ::2] = s.real; raw[:, 1::2] = s.imag
    for i, x in enumerate([-.1, .1]):
        key = f'k{i}'
        folder = source / 'adaptive/E_+0.0000_eV' / key
        folder.mkdir(parents=True)
        np.savetxt(folder / 'S.dat', raw, header='complex scattering')
        records.append(dict(key=key, fractional_k=[x,0.], partner_index=1-i, weight=.5, T=tau, counts=[1,1,1,1]))
    (source / 'adaptive/DATASET.json').write_text(json.dumps({'converged':True,'records':records}))
    return source
