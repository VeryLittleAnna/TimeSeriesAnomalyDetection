import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .tep_baseline import SequenceData


ARCHIVE_SHA256 = 'bc434c6cf96444fee3c915d434ac84e2a9c6492be4daebcfa4aed9cdff181f00'
FEATURE_COLUMNS = {
    'Fg': 1, 'Fs': 3, 'Fa': 4, 'Fb': 5, 'Fc': 6, 'Fh': 7, 'Fw': 8,
    'pressure': 9, 'Removed': 10, 'Fpaa': 20, 'Foil': 22, 'S': 11,
    'DO2': 12, 'P': 13, 'V': 14, 'Wt': 15, 'pH': 16, 'T': 17,
    'Q': 18, 'CO2outgas': 19, 'OUR': 24, 'O2': 25, 'CER': 28,
}
FEATURES = tuple(FEATURE_COLUMNS)
FAULT_TYPES = {1: 'substrate', 2: 'base', 3: 'cooling', 4: 'aeration'}
BATCH_FAULTS = {91: 1, 92: 2, 93: 3, 94: 4, 95: 1, 96: 3,
                97: 1, 98: 2, 99: 4, 100: 4}
METADATA = ('batch_id', 'time_h', 'fault_active', 'control_ref', 'pat_ref', 'batch_fault')
MEMBERS = ('Mendeley_data/100_Batches_IndPenSim_V3.csv',
           'Mendeley_data/100_Batches_IndPenSim_Statistics.csv')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_archive(archive, output_dir, extract=False):
    archive, output = Path(archive), Path(output_dir)
    digest = sha256_file(archive)
    if digest != ARCHIVE_SHA256:
        raise ValueError('Goldrick archive SHA-256 differs from the published original')
    output.mkdir(parents=True, exist_ok=True)
    records = []
    with zipfile.ZipFile(archive) as source:
        if not set(MEMBERS) <= set(source.namelist()):
            raise ValueError('Required Goldrick CSV files are missing from the archive')
        if extract:
            for name in MEMBERS:
                destination = output / name
                if destination.exists():
                    raise FileExistsError(f'Extraction destination already exists: {destination}')
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(destination.suffix + '.part')
                with source.open(name) as src, temporary.open('wb') as dst:
                    for block in iter(lambda: src.read(8 * 1024 * 1024), b''):
                        dst.write(block)
                temporary.replace(destination)
        with source.open(MEMBERS[0]) as stream:
            header = next(stream).decode().rstrip('\r\n').split(',')
            if len(header) != 2239 or not header[31].startswith('Fault reference'):
                raise ValueError('Unexpected original Goldrick header')
            for number, line in enumerate(stream, 1):
                if line.count(b',') != 2236:
                    raise ValueError(f'Unexpected CSV width at row {number}')
                fields = line.rstrip(b'\r\n').split(b',', 37)[:37]
                values = [float(value) for value in fields]
                if values[34] != values[35]:
                    raise ValueError(f'Batch identifiers disagree at row {number}')
                records.append([values[35], values[0], values[31], values[32],
                                values[33], values[36],
                                *(values[index] for index in FEATURE_COLUMNS.values())])
        statistics = pd.read_csv(source.open(MEMBERS[1]))
    frame = pd.DataFrame(records, columns=[*METADATA, *FEATURES])
    for column in METADATA:
        if column != 'time_h':
            if not np.equal(frame[column], np.floor(frame[column])).all():
                raise ValueError(f'Noninteger metadata: {column}')
            frame[column] = frame[column].astype(int)
    if len(frame) != 113935 or set(frame.batch_id) != set(range(1, 101)):
        raise ValueError('Unexpected number of Goldrick rows or batches')
    destination = output / 'process_23.csv'
    temporary = output / 'process_23.csv.part'
    frame.to_csv(temporary, index=False)
    GoldrickDataLoader(temporary)
    expected = statistics.set_index('Batch ref')['Fault ref(0-NoFault 1-Fault)']
    actual = frame.groupby('batch_id').batch_fault.first()
    if not actual.equals(expected.astype(int).rename('batch_fault')):
        raise ValueError('Published batch fault labels disagree with process metadata')
    temporary.replace(destination)
    manifest = {
        'dataset_type': 'goldrick', 'source_doi': '10.17632/pdnjz7zz5x.2',
        'archive_sha256': digest, 'process_sha256': sha256_file(destination),
        'features': list(FEATURES), 'rows': len(frame), 'batches': 100,
        'header_repair': 'Original header fields 33:36 form one PAT_ref descriptor',
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return destination


class GoldrickDataLoader:
    def __init__(self, path):
        self.path = Path(path)
        self.frame = pd.read_csv(self.path)
        required = [*METADATA, *FEATURES]
        if not set(required) <= set(self.frame.columns):
            raise ValueError(f'Missing Goldrick columns: {sorted(set(required) - set(self.frame.columns))}')
        values = self.frame[required].to_numpy(dtype=np.float64)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError('Goldrick input must contain finite numeric values')
        for column in ('batch_id', 'fault_active', 'control_ref', 'pat_ref', 'batch_fault'):
            if not np.equal(self.frame[column], np.floor(self.frame[column])).all():
                raise ValueError(f'Noninteger metadata: {column}')
        if not self.frame.batch_id.between(1, 100).all():
            raise ValueError('Batch IDs must be in 1..100')
        if not self.frame.fault_active.isin([0, 1]).all() or not self.frame.batch_fault.isin([0, 1]).all():
            raise ValueError('Fault labels must be binary')
        for batch, group in self.frame.groupby('batch_id', sort=True):
            if not np.allclose(np.diff(group.time_h), .2, rtol=0, atol=1e-8):
                raise ValueError(f'Batch {batch}: expected strictly increasing 12-minute timestamps')
            faulty = int(batch) in BATCH_FAULTS
            if not (group.batch_fault == int(faulty)).all():
                raise ValueError(f'Batch {batch}: inconsistent batch fault flag')
            if not faulty and group.fault_active.any():
                raise ValueError(f'Normal batch {batch} contains positive labels')
            if batch <= 30 or faulty:
                if not ((group.control_ref == 0) & (group.pat_ref == 1)).all():
                    raise ValueError(f'Batch {batch}: expected recipe-driven control')

    def iter_sequences(self, batch_ids):
        for batch in batch_ids:
            if type(batch) is not int:
                raise ValueError('Batch IDs must be integers')
            group = self.frame[self.frame.batch_id == batch]
            if group.empty:
                raise ValueError(f'Missing batch {batch}')
            yield SequenceData(
                X=group[list(FEATURES)].to_numpy(dtype=np.float64),
                y=group.fault_active.to_numpy(dtype=bool),
                sequence_id=f'goldrick_{batch:03d}',
                timestamps=group.time_h.to_numpy(dtype=np.float64),
                metadata={'batch_id': batch, 'fault_type': BATCH_FAULTS.get(batch, 0)},
            )
