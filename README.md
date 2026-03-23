# Cat vs Dog Classifier

A convolutional neural network that classifies images of cats and dogs. Built during the 2023 "AI MASTER" International Summer Camp at Northwestern Polytechnical University (NPU).

## Model

The CNN uses three convolutional blocks, each with:
- Conv2d
- ReLU activation
- BatchNorm2d
- MaxPool2d

The final layer is a linear classifier with 2 output classes (cat, dog).

Architecture: 3 -> 64 -> 512 -> 512 channels, followed by flatten and linear(512, 2).

## Dataset

About 12,000 web-scraped images, split across three folders:

```
cat_dog/    # training set (~70%)
cat_dog1/   # test set (~20%)
cat_dog2/   # prediction set (~10%)
```

Naming convention: `0.xxx.jpeg` = cat, `1.xxx.jpeg` = dog.

To recreate the split from a single dataset folder, run `dataset_split.py`.

The dataset folders are not tracked in git (too large). Place your images in the folders above before running.

## Setup

```bash
git clone https://github.com/Hyrsta/cat-dog-classifier.git
cd cat-dog-classifier
pip install -r requirements.txt
```

## How to Run

**Train and evaluate:**

```bash
python train_test_pred.py
```

- If `params.pth` does not exist, training runs for 10 epochs with batch size 100.
- The model with the best test accuracy is saved to `params.pth`.
- After training (or if weights already exist), the script runs prediction on `cat_dog2/`.

**Split dataset (if starting from one folder):**

```bash
python dataset_split.py
```

This moves 20% of images from `cat_dog/` to `cat_dog1/` (test) and 10% to `cat_dog2/` (prediction).

## Results

Trained for 10 epochs with Adam optimizer (lr=1e-3) and CrossEntropyLoss.

Typical performance on the held-out test set: ~85-90% accuracy (varies by run).

## License

MIT License. See [LICENSE](LICENSE).
