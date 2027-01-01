# Sentiment analysis with BnSentMix

This study compares word counts and TF-IDF on Bengali and English comments. The main question is how much the result changes when each model gets more tuning options.

## Run the notebook

Open [BnSentMix.ipynb](BnSentMix.ipynb) in Kaggle, attach `dataset.csv` from [BnSentMix](https://huggingface.co/datasets/aplycaebous/BnSentMix) and run all cells. A CPU is enough. Set `quick_run = True` to try 1,200 comments first. Leave it off for the full study.

The notebook compares eight classifiers, tests the original pair and repeats the SVM comparison with a wider range of C. The last cell saves the tables and plot in a ZIP.

## Results

The values below show how much TF-IDF scored above or below word counts in macro F1, averaged across six outer folds.

| Dataset | Model | Four settings | Full original grid | Wider grid |
| --- | --- | ---: | ---: | ---: |
| BnSentMix | Linear SVM | +0.01415 | +0.00660 | -0.00088 |
| BnSentMix | SGD | +0.02453 | +0.00998 | +0.00273 |
| SentNoB | Linear SVM | +0.00596 | -0.00146 | -0.00630 |

[Fold scores](results/family_folds.csv) cover all eight classifiers on BnSentMix. Each row gives one representation on one outer fold. The 24 SVM and SGD scores also appear in the wider grid results in [nested.csv](results/nested.csv).

The selected settings reached a search limit in 36 of 96 cases. The column `range_limits` marks the smallest and largest numeric values tried, including a leaf size of one and unlimited depth. A flag alone does not show that a wider search would improve the score.

Full fine-tuning of BanglishBERT gave 0.7029 macro F1 on validation and 0.7023 on test. The original TF-IDF SVM scored 0.6928 and 0.6878 on the same splits. [Confusion matrices](results/confusion.csv) give the class counts for both runs.

The extra experiments were done after the original model selection. A local rerun matched both SVM training CV means. Validation and test macro F1 differed by less than 0.001. The original test set had been inspected previously.

## Additional experiments

Run these commands from the project folder using Python 3.12. The scripts download [BnSentMix](https://huggingface.co/datasets/aplycaebous/BnSentMix) and [SentNoB](https://huggingface.co/datasets/khondoker/SentNoB), prepare the split, count Mixed errors and repeat the three searches. New files go in `work/`.

```sh
python -m pip install -r requirements.txt
python scripts/download.py bn sent
python scripts/experiments.py prepare mixed nested
python scripts/family_search.py --jobs 3
python scripts/check_rates.py --jobs 2
```

The family search tunes the other six classifiers on the same folds. Logistic regression tries 26 settings and each Naive Bayes model tries 15. Each forest starts with 32 settings and XGBoost starts with 24. The tree models keep the best four settings at 12 trees and the best two at 50. The final comparison and refit use 200 trees. All choices use only the inner folds.

XGBoost chose the highest learning rate in all 12 fits. A separate [check](results/rates.csv) covers the first repeat only. It keeps the selected depth and penalty and compares rates of 0.1, 0.3, 0.5 and 0.8 at 200 trees on the same inner folds. Across these three holdouts the mean outer difference changed from -0.00587 to -0.01150 macro F1 (TF-IDF minus counts).

For [BanglishBERT](https://huggingface.co/csebuetnlp/banglishbert), keep the prepared split and use a separate Python 3.13 environment. The full run trains all layers for two epochs with seed 42. It evaluates the final model once on each split.

```sh
python -m pip install -r scripts/bert.txt
python scripts/download.py model
python scripts/full_bert.py
```

To repeat the earlier validation run, use `python scripts/banglishbert.py`. It trains only the final block and classifier and scored 0.6671 macro F1. The scripts reuse saved work. Start with a fresh `work/` folder when changing the data or settings.

The [MIT license](LICENSE) covers the original code. The datasets, checkpoint and [normalizer](https://github.com/csebuetnlp/normalizer) retain their own terms.
