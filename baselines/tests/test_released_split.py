"""Focused checks for released split interpretation and held-out evaluation."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('released_split', Path(__file__).parents[1] / 'released_split.py')
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)


def example():
    return pd.DataFrame({'sequence': ['AA', 'AC', 'CC', 'AD', 'DD', 'CD'],
                         'target': [0., 1., 2., 100., 4., 3.],
                         'set': ['train', 'train', 'train', 'train', 'test', 'test'],
                         'validation': ['false', 'False', '', 'True', 'false', None]})


def test_flag_and_explicit_validation_keep_row_order():
    frame = example()
    frame.loc[2, 'set'] = 'validation'
    partitions, _ = rs.partition_rows(frame)
    assert partitions.tolist() == ['train', 'train', 'validation', 'validation', 'test', 'test']


@pytest.mark.parametrize('column,value,message', [('set', 'typo', 'set must'),
    ('validation', 'maybe', 'validation must'), ('target', np.inf, 'finite'),
    ('target', 'missing', 'finite'), ('sequence', '', 'nonempty')])
def test_malformed_rows_fail(column, value, message):
    frame = example()
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        rs.partition_rows(frame)


def test_missing_schema_and_conflicting_test_flag():
    with pytest.raises(ValueError, match='Missing columns'):
        rs.partition_rows(example().drop(columns='validation'))
    frame = example()
    frame.loc[4, 'validation'] = 'true'
    with pytest.raises(ValueError, match='test row'):
        rs.partition_rows(frame)


def test_audit_reports_overlaps_without_removing_rows():
    frame = example()
    frame.loc[4, 'sequence'] = 'AA'
    frame['n_mut'] = [0, 1, 1, 2, 3, 3]
    original = frame.copy(deep=True)
    partitions, targets = rs.partition_rows(frame)
    report = rs.audit(frame, partitions, targets, 'n_mut')
    assert report['partition_sizes'] == {'train': 3, 'validation': 1, 'test': 2}
    assert report['cross_partition_unique_sequences']['train:test'] == 1
    assert report['duplicate_sequence_rows'] == 1
    assert report['mutation_counts']['train'] == {'0': 1, '1': 2}
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize('value', [-1, 1.5, np.nan])
def test_invalid_mutation_counts(value):
    frame = example()
    frame['n_mut'] = [value, 1, 1, 2, 3, 3]
    partitions, targets = rs.partition_rows(frame)
    with pytest.raises(ValueError, match='Mutation counts'):
        rs.audit(frame, partitions, targets, 'n_mut')


def test_known_metrics_and_degenerate_cases():
    perfect = rs.score(np.array([-2., 0., 3.]), np.array([1., 2., 4.]))
    assert perfect['spearman'] == 1
    assert perfect['ndcg'] == pytest.approx(1)
    reverse = rs.score(np.array([0., 1., 2.]), np.array([2., 1., 0.]))
    assert reverse['spearman'] == -1
    assert reverse['ndcg'] == pytest.approx((1/np.log2(3)+2/np.log2(4))/(2+1/np.log2(3)))
    ties = rs.score(np.array([0., 1., 2.]), np.ones(3))
    assert ties['spearman'] is None
    assert ties['ndcg'] == pytest.approx((1+1/np.log2(3)+1/np.log2(4))/(2+1/np.log2(3)))
    assert rs.score(np.ones(3), np.arange(3.))['ndcg'] is None
    assert rs.score(np.array([1.]), np.array([2.]))['spearman'] is None


def test_heldout_targets_do_not_change_fit_or_predictions():
    frame = example()
    partitions, targets = rs.partition_rows(frame)
    report, predictions = rs.run_baseline(frame, partitions, targets, 10)
    changed = targets.copy()
    changed[partitions.ne('train')] += 10000
    other, other_predictions = rs.run_baseline(frame, partitions, changed, 10)
    np.testing.assert_allclose(predictions, other_predictions, rtol=0, atol=0)
    assert report['training_target_mean'] == other['training_target_mean'] == 1
    assert report['training_target_scale'] == pytest.approx(np.sqrt(2/3))


@pytest.mark.parametrize('sequence', ['AX', 'AA:CC', 'aa', ''])
def test_composition_rejects_unsupported_encoding(sequence):
    with pytest.raises(ValueError, match='canonical'):
        rs.composition([sequence])


def test_cli_gzip_report_and_input_preservation(tmp_path):
    source = tmp_path / 'split.csv.gz'
    example().to_csv(source, index=False, compression='gzip')
    before = source.read_bytes()
    report = tmp_path / 'report.json'
    predictions = tmp_path / 'predictions.csv'
    rs.main([str(source), '--source', 'fixture-v1', '--output', str(report), '--ridge',
             '--predictions', str(predictions)])
    result = json.loads(report.read_text())
    assert result['source'] == 'fixture-v1'
    assert len(result['sha256_file_bytes']) == 64
    assert result['baseline']['metrics']['test']['n'] == 2
    assert pd.read_csv(predictions)['partition'].tolist() == ['train']*3+['validation']+['test']*2
    assert source.read_bytes() == before
    with pytest.raises(SystemExit):
        rs.main([str(source), '--source', 'fixture-v1', '--output', str(source)])
