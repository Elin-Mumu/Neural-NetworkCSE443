# Chest X-ray Classification: Normal or Pneumonia

This project trains a CNN to look at a child's chest X-ray and say if it is normal or pneumonia.

## Contents
1. [Tools](#tools)
2. [Dataset](#dataset)
3. [Approach](#approach)
4. [Methodology](#methodology)
5. [Findings](#findings)
6. [Limitations](#limitations)
7. [How to run](#how-to-run)
8. [Folder structure](#folder-structure)

## Tools
Python, TensorFlow/Keras, scikit-learn, pandas, NumPy, Matplotlib, Google Colab

## Dataset
- Chest X-ray images of children aged 1 to 5, from one hospital. The task says there are 5,863 images. I counted 5,856 in the files.
- There are two classes, Normal and Pneumonia, and three folders: `train`, `val` and `test`.
- The test folder has 624 images: 234 normal and 390 pneumonia.

## Approach
I trained a small CNN from scratch. There are more pneumonia images than normal images, so accuracy alone does not tell the full
story. If we say "pneumonia" for every test image, we already get 0.625 accuracy. So I also checked recall, precision and ROC-AUC.

## Methodology
**Splitting the data**
- The `val` folder is very small, so I mixed it with `train` and made a new split. About 1/7 of the images went to validation.
- Some patients have more than one X-ray. I kept all images of one patient on the same side, using the patient ID in the file name.
- I used the test folder only at the end.

**Preparing the images**
- Grayscale, 180x180, pixel values from 0 to 1.
- Small rotation, zoom and shift for augmentation. I did not flip the images, because then the heart goes to the wrong side.

**Model**
- 4 conv blocks with 32, 64, 128 and 256 filters. Each block has convolution, batch norm, ReLU and max pooling.
- After that, global average pooling, a dense layer with 64 units, dropout and a sigmoid output.
- About 400k parameters in total.

**Training**
- Adam optimizer with binary cross-entropy loss.
- Class weights, because the classes are not equal in size.
- The learning rate goes down, and training stops early, when the validation loss stops getting better.

## Findings
### Training
![Loss and AUC for each epoch](training_curves.png)

Training stopped after 16 of the 25 epochs. Epoch 10 had the lowest validation loss (0.131), so I used the model from that epoch.
The validation loss jumps a lot in the first epochs. It gets calmer after the learning rate goes down.

### Test results
Results with the normal cutoff of 0.5:

| Metric | Value |
|---|---|
| Accuracy | 0.845 |
| Pneumonia recall | 0.979 |
| Normal recall | 0.620 |
| Pneumonia precision | 0.811 |
| ROC-AUC | 0.943 |

- The model found 382 of the 390 pneumonia cases and missed 8.
- It called 89 of the 234 normal X-rays pneumonia. This is the biggest problem.
- The validation ROC-AUC was 0.991, higher than on test. Maybe the test images are a little different from the training images.

![Confusion matrix and ROC curve on the test set](test_results.png)

### Wrong predictions
![The six most confident mistakes](wrong_predictions.png)

These are the six mistakes where the model was most sure. All six are normal X-rays, and the model gave them 0.99 or more for
pneumonia. So the model is not only making mistakes on close cases. Sometimes it is very sure and still wrong.

### Trying another cutoff
I also picked a cutoff from the validation set. It came out as 0.354.

| Metric | Cutoff 0.5 | Cutoff 0.354 |
|---|---|---|
| Accuracy | 0.845 | 0.821 |
| Pneumonia recall | 0.979 | 0.990 |
| Normal recall | 0.620 | 0.538 |
| Pneumonia precision | 0.811 | 0.781 |
| Pneumonia cases missed | 8 | 4 |
| False alarms | 89 | 108 |

It found 4 more pneumonia cases but gave 19 more false alarms. I would keep 0.5 here. If missing a sick child is much worse than
a false alarm, then the lower cutoff makes sense.

Next I would try a pretrained model to bring the false alarms down.

## Limitations
- All images are from small children at one hospital. It may not work for adults or other hospitals.
- I did not check which part of the X-ray the model looks at.
- This is only an experiment. It should not be used to diagnose real patients.

## How to run
1. Open `pneumonia_cnn.ipynb` in Google Colab.
2. Choose a GPU runtime and click Run all. The notebook downloads the dataset itself.

To run it on your own computer, first do `pip install -r requirements.txt`.

## Folder structure
    problem-1-chest-xray/
      pneumonia_cnn.ipynb   code and outputs
      requirements.txt      Python packages
      *.png                 graphs from the notebook
      README.md             this file
