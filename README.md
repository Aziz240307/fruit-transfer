# Mandarin or orange? Transfer learning on real phone photos

CSCI1409 final project, option A. Rustam Azizbek.

**Question.** How much better is a pretrained CNN than a CNN trained from scratch when both are
tested on real photos I took myself?

**Task.** One photo in, one of 6 classes out: mandarin, orange, grapefruit, lemon, kiwi, apple.

## Data

| Split | Source | Used for |
|---|---|---|
| train | Grocery Store Dataset, official train + val lists | updating the weights |
| val | Grocery Store Dataset, official test list (different stores) | choosing the epoch and settings |
| test | my own phone photos from Almaty, `test_set/` | one final evaluation |

- The public dataset has 300 apple photos and only 39 grapefruit photos. I limit every class to
  75 training and 70 validation images (random choice with a fixed seed, see `splits/`).
- The test set has 22-30 photos per class. I took all of them in one shop in Almaty, with different
  light, angles and distances.
  Limitation: one shop, so the result says little about other shops or home kitchens.
- The test set was pushed before training. `train.py` refuses to start if it is not committed.
- `prepare_test.py` copies the originals without metadata, so no GPS position is published.
- `check_leakage.py` searches for near-duplicate images between the splits.

Source: M. Klasson, C. Zhang, H. Kjellström, "A Hierarchical Grocery Store Image Dataset with Visual
and Semantic Labels", WACV 2019. https://github.com/marcusklasson/GroceryStoreDataset (MIT license).

## Labeling rules

1. The label is the main fruit in the foreground: a pile, several fruits or one fruit in my hand.
   Other fruits may be visible in the background, as in a real shop.
2. I labeled each photo by eye when I sorted the photos into class folders.
3. Mandarin includes all small easy-peel citrus (mandarin, clementine, satsuma).
   Grapefruit means red or pink grapefruit. Apple means any variety and color.
   Lemon includes orange-colored lemons, which were sold as lemons.
4. Unclear cases: if two classes are equally important in the photo, or I am not sure which fruit it is,
   I do not use the photo. Dark photos are kept, but almost black ones (average brightness below 15 of
   255) are not used, because nobody can check their label. I set this limit before training.
   Raw `.dng` files are not used either. The full list is in `test_set/excluded.csv`.
5. No faces or personal data in the photo.

| mandarin | orange | grapefruit | lemon | kiwi | apple |
|---|---|---|---|---|---|
| ![](test_set/mandarin/mandarin_001.jpg) | ![](test_set/orange/orange_001.jpg) | ![](test_set/grapefruit/grapefruit_001.jpg) | ![](test_set/lemon/lemon_001.jpg) | ![](test_set/kiwi/kiwi_001.jpg) | ![](test_set/apple/apple_001.jpg) |

## Experiments

| Name | Model | Augmentation | Seeds |
|---|---|---|---|
| `scratch` | small CNN, 4 convolution blocks | basic | 0, 1, 2 |
| `finetune` | ResNet18 pretrained on ImageNet, all layers trained | basic | 0, 1, 2 |
| `frozen` | ResNet18, only the last layer trained | basic | 0 |
| `noaug` | same as `finetune` | none | 0 |
| `strongcolor` | same as `finetune` | basic + strong hue and saturation changes | 0 |

Results: `outputs/results.md`. All runs, including failed ones: `outputs/experiment_log.csv`.
Hardware and versions: `outputs/environment.txt`.

## How to rerun

```
pip install -r requirements.txt
python make_splits.py                        # download the data, build the splits
python check_leakage.py
python train.py --all                        # or one run: python train.py --exp finetune --seed 0
python evaluate.py                           # test predictions, runs only once
python make_report.py                        # tables and figures
python metrics.py outputs/predictions/finetune_seed0.csv   # recompute a reported number, no model needed
python predict.py photo.jpg                  # one new photo
```

`run_all.ipynb` runs the same commands on Google Colab. `demo.ipynb` is the one-cell demo.
Trained weights are in this repository's **Releases**, tag `weights`.
