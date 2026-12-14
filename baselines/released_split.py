"""Audit a released FLIP2 CSV and optionally run a small composition baseline."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ALPHABET = 'ARNDCQEGHILKMFPSTWYV'
PARTITIONS = ('train', 'validation', 'test')


def partition_rows(frame):
    """Interpret the validation flag before fitting; reject ambiguous labels."""
    required = {'sequence', 'target', 'set', 'validation'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if frame.empty:
        raise ValueError('CSV must contain at least one row')
    labels = frame['set'].fillna('').astype(str).str.strip().str.lower()
    if not labels.isin(PARTITIONS).all():
        raise ValueError('set must contain train, validation, or test')
    flags = frame['validation'].fillna('').astype(str).str.strip().str.lower()
    if not flags.isin(['true', 'false', '']).all():
        raise ValueError('validation must contain true, false, or an empty value')
    flagged = flags.eq('true')
    if (labels.eq('test') & flagged).any():
        raise ValueError('A test row cannot also have validation=true')
    partitions = labels.copy()
    partitions.loc[flagged] = 'validation'
    sequences = frame['sequence']
    if sequences.isna().any() or sequences.astype(str).str.strip().eq('').any():
        raise ValueError('sequence must be nonempty')
    targets = pd.to_numeric(frame['target'], errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(targets).all():
        raise ValueError('target must be finite and numeric')
    return partitions, targets


def audit(frame, partitions, targets, mutation_column=None):
    """Report exact sequence overlaps; never infer or change split semantics."""
    groups = {p: set(frame.loc[partitions.eq(p), 'sequence']) for p in PARTITIONS}
    result = {
        'rows': len(frame),
        'partition_sizes': {p: int(partitions.eq(p).sum()) for p in PARTITIONS},
        'duplicate_sequence_rows': int(frame['sequence'].duplicated().sum()),
        'cross_partition_unique_sequences': {
            f'{a}:{b}': len(groups[a] & groups[b])
            for a, b in combinations(PARTITIONS, 2)
        },
        'target_ranges': {},
    }
    for p in PARTITIONS:
        values = targets[partitions.eq(p)]
        result['target_ranges'][p] = (
            {'min': float(values.min()), 'max': float(values.max())} if len(values) else None
        )
    if mutation_column is not None:
        if mutation_column not in frame:
            raise ValueError(f'Missing mutation-count column: {mutation_column}')
        counts = pd.to_numeric(frame[mutation_column], errors='coerce').to_numpy(dtype=float)
        if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
            raise ValueError('Mutation counts must be finite nonnegative integers')
        result['mutation_counts'] = {}
        for p in PARTITIONS:
            unique, frequencies = np.unique(counts[partitions.eq(p)], return_counts=True)
            result['mutation_counts'][p] = {str(int(k)): int(v) for k, v in zip(unique, frequencies)}
    return result


def composition(sequences):
    """Fixed 20 amino acid fractions; strict single-sequence input, no learned vocabulary."""
    features = []
    for sequence in sequences:
        if not isinstance(sequence, str) or not sequence or set(sequence) - set(ALPHABET):
            raise ValueError('Composition requires single sequences of the 20 canonical uppercase amino acids')
        features.append([sequence.count(aa) / len(sequence) for aa in ALPHABET])
    return np.asarray(features, dtype=float)


def score(targets, predictions):
    """Use full precision Spearman and the existing ridge NDCG relevance convention."""
    from scipy.stats import spearmanr
    from sklearn.metrics import mean_squared_error, ndcg_score

    result = {'n': len(targets), 'mse_original_target_units': float(mean_squared_error(targets, predictions))}
    if len(targets) < 2:
        result.update(spearman=None, ndcg=None, undefined_reason='fewer than two rows')
        return result
    relevance = targets - targets.min()
    result['ndcg'] = float(ndcg_score(relevance[None, :], predictions[None, :])) if relevance.any() else None
    result['spearman'] = (
        float(spearmanr(targets, predictions).statistic)
        if np.ptp(targets) > 0 and np.ptp(predictions) > 0 else None
    )
    if result['spearman'] is None or result['ndcg'] is None:
        result['undefined_reason'] = 'constant targets or predictions (NDCG requires nonzero shifted relevance)'
    return result


def run_baseline(frame, partitions, targets, alpha):
    """Fit once on effective train only. Alpha is fixed; no test-based selection."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('alpha must be finite and positive')
    train = partitions.eq('train').to_numpy()
    test = partitions.eq('test').to_numpy()
    if train.sum() < 2 or test.sum() < 2:
        raise ValueError('The baseline requires at least two effective train and test rows')
    features = composition(frame['sequence'])
    scaler = StandardScaler().fit(targets[train, None])
    model = Ridge(alpha=alpha, solver='svd').fit(features[train], scaler.transform(targets[train, None]).ravel())
    predictions = scaler.inverse_transform(model.predict(features)[:, None]).ravel()
    metrics = {p: score(targets[partitions.eq(p)], predictions[partitions.eq(p)])
               for p in ('validation', 'test') if partitions.eq(p).any()}
    return {
        'name': 'amino_acid_composition_ridge', 'alpha': alpha, 'solver': 'svd',
        'features': '20 canonical amino acid fractions in ' + ALPHABET,
        'training_target_mean': float(scaler.mean_[0]),
        'training_target_scale': float(scaler.scale_[0]),
        'ndcg_relevance': 'partition targets minus partition minimum; sklearn tie averaging',
        'metrics': metrics,
    }, predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, help='Local released CSV or CSV.gz')
    parser.add_argument('--source', required=True, help='Release URL/version (recorded, not fetched)')
    parser.add_argument('--output', type=Path, required=True, help='JSON report')
    parser.add_argument('--mutation-column', help='Existing nonnegative integer mutation-count column')
    parser.add_argument('--ridge', action='store_true', help='Run the educational composition baseline')
    parser.add_argument('--alpha', type=float, default=10.0)
    parser.add_argument('--predictions', type=Path, help='Optional prediction CSV, requires --ridge')
    args = parser.parse_args(argv)
    try:
        if args.predictions and not args.ridge:
            raise ValueError('--predictions requires --ridge')
        if args.csv.resolve() in [p.resolve() for p in (args.output, args.predictions) if p]:
            raise ValueError('Outputs must not overwrite the input CSV')
        if args.predictions and args.output.resolve() == args.predictions.resolve():
            raise ValueError('Report and predictions need different output paths')
        frame = pd.read_csv(args.csv, dtype={'sequence': str, 'set': str, 'validation': str})
        partitions, targets = partition_rows(frame)
        report = {
            'schema_version': 1, 'python_version': platform.python_version(),
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'input_filename': args.csv.name, 'source': args.source,
            'sha256_file_bytes': hashlib.sha256(args.csv.read_bytes()).hexdigest(),
            'versions': {p: importlib.metadata.version(p) for p in ('numpy', 'pandas')},
            'audit': audit(frame, partitions, targets, args.mutation_column),
        }
        if args.ridge:
            report['baseline'], predictions = run_baseline(frame, partitions, targets, args.alpha)
            report['versions'].update({p: importlib.metadata.version(p) for p in ('scipy', 'scikit-learn')})
            if args.predictions:
                pd.DataFrame({'row_index': np.arange(len(frame)), 'partition': partitions,
                              'target': targets, 'prediction': predictions}).to_csv(args.predictions, index=False)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
