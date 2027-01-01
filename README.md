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

The [results folder](results/) contains the original scores used in the paper. A local rerun matched both SVM training CV means. Validation and test macro F1 differed by less than 0.001. The original test set had been inspected previously.

## Additional experiments

Run these commands from the project folder using Python 3.12. The scripts download [BnSentMix](https://huggingface.co/datasets/aplycaebous/BnSentMix) and [SentNoB](https://huggingface.co/datasets/khondoker/SentNoB), prepare the split, count Mixed errors and repeat the three searches. New files go in `work/`.

```sh
python -m pip install -r requirements.txt
python scripts/download.py bn sent
python scripts/experiments.py prepare mixed nested
```

For [BanglishBERT](https://huggingface.co/csebuetnlp/banglishbert), keep the prepared split and use a separate Python 3.13 environment. Only the final block and classifier were trained. The model scored 0.6671 macro F1 on validation.

```sh
python -m pip install -r scripts/bert.txt
python scripts/download.py model
python scripts/banglishbert.py
```

The [MIT license](LICENSE) covers the original code. The datasets, checkpoint and [normalizer](https://github.com/csebuetnlp/normalizer) retain their own terms.
