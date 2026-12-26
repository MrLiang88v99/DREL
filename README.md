# Relation-aware evidential multi-view classification

Shared pairwise features determine the total evidence E. The mean view logits determine the class proportions q. The Dirichlet parameters are alpha = 1 + E × q. Classification uses the expected class probabilities, and cross-view mismatch detection uses u = K / sum(alpha). Larger u indicates less evidence.

## CPU quick start

Use Python 3.10–3.12. The paper runs used Python 3.12, PyTorch 2.5.1+cu124 and NumPy 1.26.4. From the repository root run the following commands.

~~~sh
python -m pip install -r requirements.txt
python -m unittest test_method
python prepare_data.py --demo
python train.py --sets Demo --seeds 301 --output weights
python evaluate.py --data data --weights weights --sets Demo --seeds 301 --output evaluation
~~~

The demo generates synthetic features. Training writes a checkpoint and a loss log for all 40 epochs. Evaluation writes per-sample NPZ files, runs.csv and summary.csv. Use a fresh output directory for each run.

## Paper datasets

Download the five original feature files listed in [datasets.json](datasets.json). Each entry gives the file name, source URL and source hash. Use the terms of each original dataset. To prepare the features, train all five datasets and evaluate all ten seeds on a GPU, run the following commands. Install the PyTorch build that matches your device if using a GPU.

~~~sh
python prepare_data.py --raw path/to/mat_files --out data
python train.py --data data --device cuda:0 --output weights-paper
python evaluate.py --data data --weights weights-paper --device cuda:0 --output evaluation-paper
~~~

Add `--sets HandWritten CUB` or `--seeds 301` to select a subset. Training fits min–max statistics on the training split. Evaluation uses those saved statistics. The test conditions are clean, single-view Gaussian noise, cross-class view replacement and half-feature masking. AUROC treats clean examples as negatives. Accuracy and AUROC are percentages. ECE and AURC are fractions.

## Inference

~~~python
import numpy as np
from relation import Relation

model = Relation("weights-paper/HandWritten/301.pt", device="cpu")
with np.load("data/HandWritten.npz", allow_pickle=False) as features:
    views = [features[f"v{i}"][:8] for i in range(len(model.dims))]
    out = model(views)
print(out["class_id"], out["u"])
~~~

Pass raw feature matrices in training order with the same batch size. The model also returns predictive probabilities p and Dirichlet parameters alpha. The original label values and their ordering are listed in datasets.json.

| File | Purpose |
| --- | --- |
| relation.py | Encoders, pairwise interactions, Dirichlet evidence and inference |
| train.py | Clean evidential loss and paired uncertainty ranking |
| prepare_data.py | Dataset conversion and duplicate removal |
| evaluate.py | Controlled perturbations and prediction export |
| metrics.py | ACC, AUROC, ECE, AURC and accuracy at fixed coverage |
| test_method.py | Evidence identities, ranking gradient boundaries and data split checks |

This repository is prepared for public release. The authors can add their chosen license when publishing it.
