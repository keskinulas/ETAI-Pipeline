"""Week 9 acceptance checks: cleaning, feature coverage and label-free inference."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from main import load_config
from src.evaluate import fairness_report
from src.model import build_pipeline
from src.predict import predict_new_data
from src.preprocessing import clean_dataset, split_features_target


class AdultTests(unittest.TestCase):
    def test_cleaning_and_feature_roles(self):
        c = load_config('config_adult.yaml')
        raw = pd.read_csv(c['data']['path'])
        clean = clean_dataset(raw, c['diagnostics'])
        self.assertTrue(raw.index.equals(clean.index))
        for column, count in [('workclass', 379), ('occupation', 381), ('native_country', 86)]:
            self.assertEqual(clean[column].isna().sum(), count)
            self.assertFalse(clean[column].eq('?').any())
        self.assertEqual(clean['age'].eq(17).sum(), 74)
        self.assertEqual(clean['capital_gain'].eq(99999).sum(), 29)
        X, y, extras = split_features_target(clean, c['data'], c['preprocessing']['mnar_indicator_sources'])
        expected = set(c['preprocessing']['numeric_features'] + c['preprocessing']['categorical_features'])
        expected.update(f'{name}_was_missing' for name in c['preprocessing']['mnar_indicator_sources'])
        self.assertEqual(set(X.columns), expected)
        self.assertTrue({f'v{i:02}' for i in range(1, 26)} <= expected)
        self.assertNotIn('COMPAS', fairness_report(y, np.zeros(len(y)), extras, 'sex'))

    def test_inference_preserves_repeated_rows_ids_and_fitted_statistics(self):
        c = copy.deepcopy(load_config('config_adult.yaml'))
        raw = pd.read_csv(c['data']['path'])
        clean = clean_dataset(raw, c['diagnostics'])
        X, y, _ = split_features_target(clean, c['data'], c['preprocessing']['mnar_indicator_sources'])
        pipe = build_pipeline(c['preprocessing'], {'type': 'dummy', 'params': {'strategy': 'prior'}})
        pipe.fit(X, y)
        stats = pipe['prep'].named_transformers_['numeric']['impute'].statistics_.copy()
        incoming = pd.read_csv(c['prediction']['path']).iloc[[0, 0, 1]].copy()
        incoming['workclass'] = ['?', 'never_seen', None]
        with TemporaryDirectory() as folder:
            c['prediction']['path'] = str(Path(folder) / 'new.csv')
            c['prediction']['output_path'] = str(Path(folder) / 'predictions.csv')
            incoming.to_csv(c['prediction']['path'], index=False)
            result = predict_new_data(pipe, c)
            self.assertEqual(result['id'].tolist(), incoming['id'].tolist())
            self.assertEqual(len(result), 3)
            self.assertTrue(result['probability'].between(0, 1).all())
            self.assertTrue(result['prediction'].isin([0, 1]).all())
            np.testing.assert_array_equal(stats, pipe['prep'].named_transformers_['numeric']['impute'].statistics_)
