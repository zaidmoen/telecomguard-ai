# TelecomGuard AI | Research notebooks

These notebooks are an interactive companion to the Django ML engine, not a replacement for its Python modules. They use the bundled Telco dataset and the same loader, split, preprocessing and classifier factory as the backend. Stages whose engine modules are still placeholders are explicitly marked as research implementations.

## Local setup (Python 3.11+)

From the repository root:
```bash
python -m pip install -r notebooks/requirements.txt
python -m jupyter lab
```

Open any numbered notebook and run all cells. Every notebook is independently runnable; training-intensive notebooks refit models and may take several minutes. No notebook depends on a previous notebook's saved output.

## Google Colab

In a Colab notebook, run the following in a cell before the numbered notebook cells (replace the checkout branch with main once merged):
```python
!git clone --branch feat/ml-research-notebooks https://github.com/zaidmoen/telecomguard-ai.git
%cd telecomguard-ai
%pip install -r notebooks/requirements.txt
```
For private repositories, use your own authenticated checkout without storing tokens in notebooks. Restart the runtime if dependencies require it, then run the notebook from the cloned repository.

## Sequence

1. Dataset exploration and class imbalance
2. Data preprocessing (fit on training data only)
3. Stratified holdout split
4. Five baseline pipelines
5. Stratified five-fold cross-validation
6. Hyperparameter tuning on training folds
7. Held-out evaluation of baseline models
8. Permutation feature importance for a CV-selected baseline
9. Tuned model comparison and held-out evaluation

All model selection uses training-only cross-validation (F1). Notebook 09 is the final tuned experiment; notebooks 07 and 08 illustrate baseline evaluation only. Do not use any held-out results to adjust search spaces or choose a winner. Treat the fixed test split as a final evaluation set. The notebooks do not write trained models or fabricated outputs to Git.

Open PR #10 (evaluation) was not merged as part of this branch; notebook metrics use sklearn directly until the engine integration is available.
