# Fashion-MNIST Classifier using Transfer Learning (VGG16)

A PyTorch project that classifies clothing images from the **Fashion-MNIST** dataset using **transfer learning** with a pretrained **VGG16** model.

## What this project does

- Loads the Fashion-MNIST training data (`fashion-mnist_train.csv`)
- Visualizes a few sample images with their labels
- Splits the data into train/test sets
- Converts the 28x28 grayscale images into 3-channel RGB images and resizes/normalizes them to match VGG16's expected input (224x224, ImageNet normalization)
- Loads a **pretrained VGG16** model and freezes its convolutional (feature extraction) layers
- Replaces VGG16's original classifier head with a custom fully-connected head suited for 10 output classes
- Trains only the new classifier head on the Fashion-MNIST data
- Evaluates the model's accuracy on both the training and test sets

## Tech stack

- Python
- PyTorch & Torchvision (VGG16 pretrained model)
- Pandas
- Scikit-learn (train/test split)
- PIL / NumPy (image preprocessing)
- Matplotlib (visualization)
- Google Colab (originally built/run here, with GPU/T4 support)

## Model approach (transfer learning)

Instead of training a CNN from scratch, this notebook reuses VGG16, which was originally trained on ImageNet:

1. The convolutional/feature layers of VGG16 are **frozen** (their weights don't get updated), since they already know how to detect general visual patterns like edges, shapes, and textures.
2. The original classifier (built for 1000 ImageNet classes) is **replaced** with a new one:
   - `Linear(25088 → 1024) → ReLU → Dropout(0.5)`
   - `Linear(1024 → 512) → ReLU → Dropout(0.5)`
   - `Linear(512 → 10)` (final output for the 10 Fashion-MNIST classes)
3. Only this new classifier head is trained, which makes training much faster than training a full CNN from scratch.

## Dataset

This notebook expects the **Fashion-MNIST** CSV dataset (`fashion-mnist_train.csv`), where:
- Column `label` → clothing category (0–9)
- Columns `pixel1` ... `pixel784` → flattened 28x28 grayscale pixel values

You can download it from [Kaggle - Fashion MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) and place it in the same folder as the notebook (or update the file path in the code).

## How to run

1. Clone this repo:
   ```bash
   git clone https://github.com/your-username/your-repo.git
   cd your-repo
   ```

2. Install the required packages:
   ```bash
   pip install pandas scikit-learn torch torchvision matplotlib pillow numpy
   ```

3. Make sure the dataset file `fashion-mnist_train.csv` is available at the path used in the notebook (update it if needed).

4. Open the notebook and run all cells:
   ```bash
   jupyter notebook bulid_CNN.ipynb
   ```

5. The model will train for 25 epochs by default, printing the loss after each epoch, and then print the final accuracy on both test and training data.

## Notes

- Training uses GPU automatically if available (`cuda`), otherwise falls back to CPU. Since VGG16 + 224x224 images is fairly heavy, a GPU is strongly recommended.
- Random seed is fixed (`torch.manual_seed(42)`) for reproducibility.
- Because grayscale 28x28 images are being resized up to 224x224 and stacked into 3 channels just to fit VGG16's expected input, this adds some computational overhead — it's a trade-off for reusing a powerful pretrained model.

## Possible improvements

- Unfreeze and fine-tune some of the later VGG16 layers for potentially better accuracy
- Use a lighter pretrained model (like ResNet18 or MobileNet) for faster training
- Add a validation set separate from the test set
- Save the trained model weights after training
- Add training/loss curve plots

## License

Feel free to use, modify, and share this project.
