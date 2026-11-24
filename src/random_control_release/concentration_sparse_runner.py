"""Parallel, resumable random-sparse feature extraction for concentration transfer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from rtp_release.poisson_inputs import generate_sensor_poisson_chunk
from rtp_release.seed_library import load_seed_library
from .spifly_associative import SpiFlyAssociativeSNN


def run_random_sparse_archive(task: Mapping[str, Any]) -> tuple[str, int, str, str]:
    """Generate or verify one (training range, repetition) archive in an isolated process."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    source_path = Path(task['source_path'])
    rp_path = Path(task['rp_path'])
    output_path = Path(task['output_path'])
    weight_path = Path(task['weight_path'])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with np.load(source_path, allow_pickle=False) as source:
        rates = np.asarray(source['rates_hz'], dtype=np.float32)
        targets = np.asarray(source['targets'], dtype=np.int64)
        sample_ids = np.asarray(source['sample_ids'], dtype=np.int64)
        split_ids = np.asarray(source['split_ids'], dtype=np.int8)
        source_metadata = json.loads(str(source['metadata_json'].item()))
    with np.load(rp_path, allow_pickle=False) as archive:
        rp_metadata = json.loads(str(archive['metadata_json'].item()))
        if (not np.array_equal(archive['sample_ids'], sample_ids)
                or not np.array_equal(archive['targets'], targets)
                or not np.array_equal(archive['split_ids'], split_ids)):
            raise ValueError(f'Paired sample/split mismatch: {rp_path}')

    with np.load(weight_path, allow_pickle=False) as saved_weights:
        expected_seed = int(task['model_seed'])
        if int(saved_weights['seed']) != expected_seed:
            raise ValueError(f'Random-sparse seed mismatch in {weight_path}')
        weight_digest = hashlib.sha256(np.ascontiguousarray(saved_weights['input_weight']).tobytes()).hexdigest()
        inhibition_digest = hashlib.sha256(np.ascontiguousarray(saved_weights['hidden_inhibition']).tobytes()).hexdigest()

    metadata = dict(task['archive_metadata'])
    metadata.update({
        'source_signature': source_metadata['source_signature'],
        'source_path': str(source_path.resolve()),
        'sample_count': int(sample_ids.size),
        'split_ids_sha256': hashlib.sha256(np.ascontiguousarray(split_ids).tobytes()).hexdigest(),
        'targets_sha256': hashlib.sha256(np.ascontiguousarray(targets).tobytes()).hexdigest(),
        'input_weight_sha256': weight_digest,
        'hidden_inhibition_sha256': inhibition_digest,
    })

    if output_path.exists():
        with np.load(output_path, allow_pickle=False) as saved:
            saved_metadata = json.loads(str(saved['metadata_json'].item()))
            expected_metadata = dict(metadata)
            expected_metadata['poisson_full_raster_sha256'] = saved_metadata.get('poisson_full_raster_sha256')
            if (saved_metadata != expected_metadata
                    or not np.array_equal(saved['sample_ids'], sample_ids)
                    or not np.array_equal(saved['targets'], targets)
                    or not np.array_equal(saved['split_ids'], split_ids)
                    or np.asarray(saved['hidden_counts']).shape != (sample_ids.size, int(task['hidden_width']))):
                raise ValueError(f'Existing random-sparse archive metadata/split mismatch: {output_path}')
            if saved_metadata['poisson_full_raster_sha256'] != rp_metadata.get('poisson_full_raster_sha256'):
                raise ValueError(f'Saved random-sparse archive used different Poisson inputs than RP: {output_path}')
        return str(task['range_id']), int(task['repetition_id']), str(output_path), 'verified'

    model = SpiFlyAssociativeSNN(
        n_inputs=int(task['input_width']), hidden_dim=int(task['hidden_width']),
        n_outputs=int(task['n_classes']),
        input_connection_probability=float(task['input_connection_probability']),
        input_weight_min=float(task['input_weight_min']), input_weight_max=float(task['input_weight_max']),
        decay_neu=float(task['decay_neu']), noise_level=float(task['noise_level']),
        hidden_inhibition_factor=float(task['hidden_inhibition_factor']),
        associative_learning_rate=float(task['associative_learning_rate']),
        associative_weight_decay=float(task['associative_weight_decay']),
        input_amplitude=float(task['input_amplitude']),
        normalize_pre_rate=bool(task['normalize_pre_rate']), seed=int(task['model_seed']),
        input_threshold=float(task['input_threshold']), hidden_threshold=float(task['hidden_threshold']),
        output_threshold=float(task['output_threshold']),
    ).cpu().eval()
    if not np.array_equal(model.input_weight.cpu().numpy(), np.load(weight_path, allow_pickle=False)['input_weight']):
        raise ValueError(f'Weight archive does not match the configured seed/model: {weight_path}')

    seed_library = load_seed_library(task['seed_library_path'])
    feature_counts = np.empty((sample_ids.size, int(task['hidden_width'])), dtype=np.uint16)
    raster_digest = hashlib.sha256()
    batch_size = int(task['batch_size'])
    with torch.inference_mode():
        for start in range(0, sample_ids.size, batch_size):
            stop = min(start + batch_size, sample_ids.size)
            poisson = generate_sensor_poisson_chunk(
                rates[start:stop], targets[start:stop], sample_ids[start:stop], seed_library,
                dataset=str(task['dataset_id']), repetition_id=int(task['repetition_id']),
                n_subnets=int(task['n_subnets']), duration_ms=float(task['duration_ms']),
                dt_ms=float(task['dt_ms']),
            )
            rasters = poisson.rasters
            raster_digest.update(np.ascontiguousarray(rasters).tobytes())
            if (not np.array_equal(poisson.sample_ids, sample_ids[start:stop])
                    or not np.array_equal(poisson.labels, targets[start:stop])):
                raise ValueError('Poisson encoder changed sample order or labels.')
            model_input = rasters.reshape(rasters.shape[0], -1, rasters.shape[-1])
            spikes = torch.as_tensor(model_input, dtype=torch.uint8, device='cpu')
            counts = model.forward_encoded_spikes(spikes, count_window_steps=tuple(task['readout_window_steps'])).cpu().numpy()
            if (not np.isfinite(counts).all() or np.any(counts < 0)
                    or np.any(counts > np.iinfo(np.uint16).max)):
                raise ValueError('Random-sparse hidden counts exceed uint16 archive range.')
            feature_counts[start:stop] = counts.astype(np.uint16)

    metadata['poisson_full_raster_sha256'] = raster_digest.hexdigest()
    if metadata['poisson_full_raster_sha256'] != rp_metadata.get('poisson_full_raster_sha256'):
        raise ValueError(f'Poisson raster hash mismatch against paired RP input: {task["range_id"]}, repeat {task["repetition_id"]}')

    temporary = output_path.with_suffix('.tmp.npz')
    np.savez_compressed(
        temporary, hidden_counts=feature_counts, targets=targets, sample_ids=sample_ids,
        split_ids=split_ids, metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    temporary.replace(output_path)
    return str(task['range_id']), int(task['repetition_id']), str(output_path), 'generated'
