"""Fail-closed provenance and split checks for the reliability reruns."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import importlib.metadata
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def split_manifest(data, seed):
    y = data.y.cpu().numpy()
    valid = np.flatnonzero(y >= 0)
    if set(np.unique(y[valid])) != {0, 1}:
        raise ValueError('This protocol requires both binary classes.')
    train, temp = train_test_split(valid, test_size=.30, random_state=seed, stratify=y[valid])
    val, test = train_test_split(temp, test_size=.50, random_state=seed, stratify=y[temp])
    result = {}
    masks = []
    for name, expected in [('train', train), ('val', val), ('test', test)]:
        mask = getattr(data, name + '_mask').cpu().numpy()
        if mask.dtype != np.bool_ or mask.shape != y.shape:
            raise ValueError(f'Invalid {name} mask shape/dtype')
        ids = np.flatnonzero(mask)
        if not np.array_equal(ids, np.sort(expected)):
            raise ValueError(f'Cache split does not match seed {seed}: {name}')
        result[name] = {'count': len(ids), 'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(),
                        'ids_sha256_u64le': hashlib.sha256(ids.astype('<u8').tobytes()).hexdigest(),
                        'class_counts': np.bincount(y[ids].astype(int), minlength=2).tolist()}
        masks.append(mask)
    if np.any((masks[0] & masks[1]) | (masks[0] & masks[2]) | (masks[1] & masks[2])):
        raise ValueError('Overlapping splits')
    return result


def fingerprint(path):
    p = Path(path).resolve()
    s = p.stat()
    return {'path': str(p), 'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns, 'sha256': sha256_file(p)}


def provenance(root, args, data, feature_columns):
    from llm_rationale_gnn.data import is_control_node_feature_column
    if len(feature_columns) != data.x.size(1):
        raise ValueError('Raw feature names do not match cached tensor columns.')
    forbidden=[name for name in feature_columns if is_control_node_feature_column(name)]
    if forbidden:
        raise ValueError(f'Forbidden metadata feature columns: {forbidden}')
    if Path(args.graph_cache).resolve().parent != Path(args.data_dir).resolve():
        raise ValueError('Cache must belong to the requested dataset directory.')
    for start in range(0, data.num_nodes, 1000000):
        if not bool(torch.isfinite(data.x[start:start+1000000]).all()):
            raise ValueError('Nonfinite cached node features.')
    root = Path(root)
    paths = sorted(list((root / 'llm_rationale_gnn').glob('*.py')) + list((root / 'scripts').glob('*.py')))
    paths += [root / 'PROTOCOL.md']
    sources = {str(p.relative_to(root)): sha256_file(p) for p in paths if p.is_file()}
    tree_sha=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()
    cache = fingerprint(args.graph_cache) if args.graph_cache else None
    evidence = {name: fingerprint(getattr(args, name)) for name in ('evidence', 'llm_evidence') if getattr(args, name, None)}
    commit = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return {'schema_version': 1, 'source_hashes': sources, 'source_tree_sha256': tree_sha, 'source_commit': commit.stdout.strip() or None,
            'package_versions': {d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata.get('Name')},
            'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'command': sys.argv, 'pid': os.getpid(),
            'gpu_names': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            'cache': cache, 'evidence_files': evidence, 'splits': split_manifest(data, args.seed),
            'raw_feature_columns': list(feature_columns), 'all_cached_features_finite': True,
            'test_access_policy': 'once_after_validation_checkpoint_selection',
            'preprocessing_scope': 'existing transductive full-graph feature cache; not train-only normalization',
            'evaluation_sampler': 'fixed RNG seed+1000003 restored for every evaluation; training RNG preserved'}


def peak_rss_bytes():
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1024 if sys.platform.startswith('linux') else 1)
    except ImportError:
        return None


def write_json(path, data):
    path = Path(path)
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
