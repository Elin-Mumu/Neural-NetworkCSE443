# Pneumonia Detection from Chest X-rays

The task is to look at a child's chest X-ray and say if it is **normal** or **pneumonia**. I trained two models and tested both on
the same 624 images.

| | Small CNN | DenseNet121 |
|---|---|---|
| Accuracy | 0.845 | **0.859** |
| ROC-AUC | 0.943 | **0.968** |
| Pneumonia cases missed (of 390) | 8 | **2** |
| Normal X-rays called pneumonia (of 234) | 89 | **86** |

Both models are good at finding pneumonia. Both also call too many healthy children sick.

**Tools:** Python, TensorFlow/Keras, scikit-learn, pandas, Matplotlib, Google Colab (T4 GPU)

## Dataset

| Folder | Normal | Pneumonia |
|---|---|---|
| train | 1341 | 3875 |
| val | 8 | 8 |
| test | 234 | 390 |

The images are from children aged 1 to 5. The task says 5,863 images, but I counted 5,856.

Two things here changed how I worked:

- **There is much more pneumonia than normal.** A model that always says "pneumonia" already gets 62.5% on the test set. So I also
  looked at recall and ROC-AUC, not only accuracy.
- **The val folder has only 16 images.** That is too few to choose a model.

## Approach

I started with a small CNN from scratch to see how far a simple model can go. It gave many false alarms, so then I tried
DenseNet121, which already learned from ImageNet.

## Methodology

**Data split.** I joined train and val and split them again: 4468 images for training and 764 for validation. Some children have
more than one X-ray, so I kept all images of one child on the same side. The test folder was used only at the end.

**Augmentation.** Small rotation, zoom and shift. No flipping, because then the heart goes to the wrong side.

**Models**

| | Small CNN | DenseNet121 |
|---|---|---|
| Notebook | `pneumonia_cnn.ipynb` | `densenet_transfer.ipynb` |
| Input | 180x180, grayscale | 224x224, 3 channels |
| Network | 4 conv blocks (32, 64, 128, 256), dense 64 | DenseNet121 with a new output layer |
| Starting weights | random | ImageNet |
| Learning rate | 0.001 | 0.00002 |

Both use Adam, binary cross-entropy, dropout, class weights and early stopping on the validation loss.

*Note on DenseNet:* the notebook has a Step 1 that trains only the output layer. In my last run the model was built again after that
step, so the final model comes from Step 2 only. The first 3 epochs in that graph are from the earlier step.

## Findings

### Small CNN

![Training curves of the small CNN](training_curves.png)

The validation loss jumps a lot at first and gets calmer when the learning rate goes down. Epoch 10 was the best, so I used that one.

![Test results of the small CNN](test_results.png)

It found 382 of the 390 pneumonia cases, but called 89 of the 234 normal X-rays pneumonia.

These are the mistakes it was most sure about:

![Most confident mistakes of the small CNN](wrong_predictions.png)

All six are normal X-rays, and the model was at least 99% sure they were pneumonia.

### DenseNet121

![Test results of DenseNet121](densenet_test_results.png)

It missed only 2 pneumonia cases. I hoped it would also fix the false alarms, but they only went from 89 to 86.

### Changing the cutoff

Normally the model says "pneumonia" above 0.5. I also took a cutoff from the validation set to see if it helps.

| Model | Cutoff | Accuracy | Missed | False alarms |
|---|---|---|---|---|
| Small CNN | 0.5 | 0.845 | 8 | 89 |
| Small CNN | 0.354 | 0.821 | 4 | 108 |
| DenseNet121 | 0.5 | 0.859 | 2 | 86 |
| DenseNet121 | 0.437 | 0.846 | 2 | 94 |

It did not help much, so I kept 0.5.

### Why so many false alarms?

Both models did better on validation than on test. The ROC-AUC went from 0.991 to 0.943 for the small CNN, and from 0.998 to 0.968
for DenseNet121. My guess is that the normal images in the test folder are a bit different from the ones in the training folder. I
did not check this, and it is the first thing I would look at next.

## Limitations

- All images are from one hospital and from small children. The models may not work for other patients.
- I trained each model once. Another run can give slightly different numbers.
- I did not check which part of the X-ray the models look at.
- This is a study project, not a tool for real diagnosis.

## How to run

Open one of the notebooks in Google Colab, choose a GPU runtime and click **Run all**. The dataset downloads by itself.

On your own computer, first run `pip install -r requirements.txt`.
