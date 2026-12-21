# DBSCAN clustering and evaluation

[Open the notebook](DBSCAN_Final_Code.ipynb) to explore a Python implementation of DBSCAN, compare it with scikit-learn and see how input order affects clustering. The notebook includes the original tutorial references alongside the code.

## Why shuffle features and labels together?

Normalized mutual information (NMI) compares two ways of grouping the same observations. Cluster numbers can change freely, but each prediction must line up with the reference label for that row.

![Two clusters of six synthetic points. With mismatched labels each cluster has three A and three B labels and NMI is zero. Keeping labels paired gives NMI of one.](docs/label-alignment.png)

In this synthetic example, the two clusters stay fixed. Only the label assignment changes. The left panel uses the original labels after the rows move. The right panel applies the same permutation to both arrays.

## Run the synthetic checks

Use Python 3.12 from the repository root. The first installation needs package access. The tests use a noninteractive plotting backend and require no CSV files or Jupyter server.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install numpy pandas scikit-learn matplotlib
python -m unittest -v test_evaluation
```

[The three tests](test_evaluation.py) run selected notebook cells on synthetic points.

| Check | Expected result |
| --- | --- |
| Shuffle two well-separated groups ten times | NMI stays at 1, both inputs keep their original order, and rerunning reproduces the permutation. |
| Split ten copies of the groups after shuffling | All ten subsets still match their reference labels. |
| Give each cluster an equal mix of both labels | Both implementations score 0. Comparing predictions to themselves would incorrectly give 1. |

## Run the full notebook

The original CSV files are outside this repository. The first section expects `breast-cancer.csv` with an ID, diagnosis, feature columns and a trailing empty column. The comparison section expects `implementation_correctness_dataset.csv` with two numeric features and a `Class/Cluster` column. Both paths are relative to the notebook working directory.

Start with a fresh kernel so the scaled features are in their original order. The shuffle section uses a local generator seeded with 42. Each run draws a new permutation. The next section clusters ten subsets independently. The silhouette coefficient measures separation using the features, while NMI measures agreement with reference labels.

The synthetic checks verify the evaluation code. They provide no evidence of clinical accuracy.
