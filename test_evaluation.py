"""Run the notebook's evaluation cells on synthetic data without reading any CSVs."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import List

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Colab cell IDs let us skip the data-loading cells even if the notebook is reordered.
NOTEBOOK = Path(__file__).with_name("DBSCAN_Final_Code.ipynb")
CELLS = {
    cell["metadata"]["id"]: "".join(cell["source"])
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    if cell["cell_type"] == "code"
}
GROUP = np.array([[0., 0.], [0., 1.], [0., 2.], [1., 0.], [1., 1.], [1., 2.]])
POINTS = np.vstack([GROUP, GROUP + [8., 0.]])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, "all")
        self.ns = {"np": np, "List": List, "DBSCAN": DBSCAN}
        self.run_cells("u2Tsf73sDyls")  # Custom DBScan class

    def run_cells(self, *ids):
        with redirect_stdout(StringIO()):
            for cell_id in ids:
                code = compile(CELLS[cell_id], f"{NOTEBOOK.name}:{cell_id}", "exec")
                exec(code, self.ns)

    def test_shuffle_keeps_pairs_and_original_order(self):
        labels = pd.Series(["left"] * 6 + ["right"] * 6, index=range(100, 112))
        self.ns.update(df_scaled=POINTS.copy(), labels=labels.copy())
        self.run_cells("te0L6aoNFaAD")  # Ten shuffles
        np.testing.assert_allclose(self.ns["nmi_scores"], np.ones(10))
        np.testing.assert_array_equal(self.ns["df_scaled"], POINTS)
        pd.testing.assert_series_equal(self.ns["labels"], labels)

        last_order = self.ns["df_scaled_shuffle"].copy()
        self.assertFalse(np.array_equal(last_order, POINTS))
        self.run_cells("te0L6aoNFaAD")
        np.testing.assert_array_equal(self.ns["df_scaled_shuffle"], last_order)

    def test_subsets_still_match_after_shuffling(self):
        self.ns.update(
            df_scaled=np.tile(POINTS, (10, 1)),
            labels=pd.Series((["left"] * 6 + ["right"] * 6) * 10),
        )
        self.run_cells("te0L6aoNFaAD", "B-vS_P7GMRnL")  # Shuffle, then split
        np.testing.assert_allclose(self.ns["nmi_scores"], np.ones(10))

    def test_comparisons_use_reference_labels(self):
        # Each cluster has three of each label. Self-comparison would score 1.
        frame = pd.DataFrame(POINTS.copy(), columns=["x", "y"])
        frame["Class/Cluster"] = [0, 1] * 6
        self.ns["df"] = frame
        self.run_cells("JVWs-JfoRw6q", "AkYCyc51R4qq")  # Separate the labels
        self.run_cells("_VmTIZQHTMXb", "zkv3iRYpSbiu", "elq0N9XMTjxp")  # sklearn
        self.assertAlmostEqual(self.ns["nmi_score"], 0.0)
        self.run_cells("t3UE2KfTUF-m", "oyX6vYJTUeMb", "T0M1qKVNU02j")  # Custom
        self.assertAlmostEqual(self.ns["nmi_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
