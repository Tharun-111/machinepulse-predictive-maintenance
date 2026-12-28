import unittest
import numpy as np
import pandas as pd

from src.model import DATA, FEATURES, TARGET, EXTRA, engineered, load_data, predict, split_data, train, validate_inputs, data_sha256


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data()
        cls.model, cls.threshold, cls.bounds, cls.info = train()

    def test_source_dimensions_and_imbalance(self):
        self.assertEqual(len(self.df), 10000)
        self.assertEqual(self.df[TARGET].sum(), 339)
        self.assertEqual(data_sha256(DATA), "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e")

    def test_leakage_excluded(self):
        self.assertEqual(set(engineered(self.df).columns), set(FEATURES + EXTRA))
        self.assertFalse(set(["UDI", "Product ID", TARGET, "TWF", "HDF", "PWF", "OSF", "RNF"]) &
                         set(engineered(self.df).columns))

    def test_ordered_partitions(self):
        tr, val, te = split_data(self.df)
        self.assertEqual([len(x) for x, _ in [tr, val, te]], [7000, 1500, 1500])
        self.assertEqual((tr[0].index.max(), val[0].index.min(), te[0].index.min()), (6999, 7000, 8500))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            validate_inputs(self.df.iloc[:1].drop(columns=FEATURES[1]))
        bad = self.df.iloc[:1].copy()
        bad.loc[:, FEATURES[1]] = np.nan
        with self.assertRaises(ValueError):
            validate_inputs(bad)
        bad = self.df.iloc[:1].copy()
        bad.loc[:, FEATURES[0]] = "Unknown"
        with self.assertRaises(ValueError):
            validate_inputs(bad)

    def test_prediction(self):
        rows = self.df.head(10).copy()
        res = predict(self.model, self.threshold, self.bounds, rows)
        self.assertEqual(len(res), 10)
        self.assertTrue(res["Failure score"].between(0, 1).all())
        self.assertNotIn(TARGET, res.columns)
        self.assertEqual((res["Failure score"] >= self.threshold).to_list(),
                         (res["Review"] == "Review recommended").to_list())
        rows.loc[rows.index[0], FEATURES[1]] = 500
        self.assertTrue(predict(self.model, self.threshold, self.bounds, rows)["Outside training range"].iloc[0])

    def test_heldout_reporting(self):
        t = self.info["test"][self.info["selected_model"]]
        base = self.info["test"]["Prior-only baseline"]
        self.assertEqual(t["tn"]+t["fp"]+t["fn"]+t["tp"], 1500)
        self.assertAlmostEqual(base["average_precision"], self.info["splits"]["test"]["failures"]/1500)
        self.assertGreater(t["average_precision"], base["average_precision"])
        self.assertEqual(t["threshold"], self.info["validation"][self.info["selected_model"]]["threshold"])


if __name__ == "__main__":
    unittest.main()
