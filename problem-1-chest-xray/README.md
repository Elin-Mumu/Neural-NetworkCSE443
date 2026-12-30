# Pneumonia Detection from Chest X-rays

The task is to look at a child's chest X-ray and say if it is **normal** or **pneumonia**. I trained two models and tested both on
the same 624 images.

| | Small CNN | DenseNet121 |
|---|---|---|
| Accuracy | 0.845 | **0.859** |
| ROC-AUC | 0.943 | **0.968** |
| Pneumonia cases missed (of 390) | 8 | **2** |
| Normal X-rays called pneumonia (of 234) | 89 | **86** |

**My final model is DenseNet121.** It was better than the small CNN on both the validation set and the test set.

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

I worked in two steps.

First I made a small CNN from scratch. I wanted to see how much a simple model can learn from only these X-rays. It found almost all
the pneumonia cases, but it also called many healthy children sick.

So for the second step I used transfer learning. DenseNet121 has already learned edges, shapes and textures from ImageNet, so it does
not start from zero. I chose DenseNet because it is often used for chest X-rays. I kept the same data split and the same test images,
so the comparison is fair.

## Methodology

**Data split.** I joined train and val and split them again: 4468 images for training and 764 for validation. Some children have
more than one X-ray, so I kept all images of one child on the same side. The test folder was used only at the end.

**Augmentation.** Small rotation, zoom and shift. No flipping, because then the heart goes to the wrong side.

**Class weights.** There are almost 3 times more pneumonia images than normal ones in training. Without weights the model can get a
low loss by ignoring the normal class. I gave a normal image a weight of 1.93 and a pneumonia image 0.67.

**Models**

| | Small CNN | DenseNet121 |
|---|---|---|
| Notebook | `pneumonia_cnn.ipynb` | `densenet_transfer.ipynb` |
| Input | 180x180, grayscale | 224x224, grayscale copied to 3 channels |
| Network | 4 conv blocks (32, 64, 128, 256), dense 64 | DenseNet121 with a new output layer |
| Parameters | about 0.4 million | about 7 million |
| Starting weights | random | ImageNet |
| Dropout | 0.4 | 0.4 |
| Starting learning rate | 0.001 | 0.00002 |
| Max epochs | 25 | 12 |
| Stopped after | 16 | 9 |
| Best epoch | 10 | 5 |

Both use Adam and binary cross-entropy. If the validation loss does not improve, the learning rate goes down, and later the training
stops. The weights from the best epoch are used for the test.

For DenseNet I used a very small learning rate, because a big one can destroy what it already learned.

*Note on DenseNet:* the notebook has a Step 1 that trains only the output layer. In my last run the model was built again after that
step, so the final model comes from Step 2 only. The graph below shows only Step 2. In the notebook graph, the first 3 epochs are from
the earlier step.

## Findings

### Small CNN

![Training curves of the small CNN](training_curves.png)

The training loss goes down smoothly from 0.35 to about 0.11. The validation loss does not. It is 0.15 at epoch 4, jumps to 0.81 at
epoch 5, and is back to 0.16 at epoch 6. After the learning rate goes down, the jumps get smaller.

At first this looked like a problem with the model. But the validation AUC never went below 0.96 in that time. So I think the model
could still separate the two classes, and only its probabilities were moving up and down. (The x axis in this graph starts from 0, so
epoch 1 is at 0.)

![Test results of the small CNN](test_results.png)

It found 382 of the 390 pneumonia cases, which is 98%. But it called 89 of the 234 normal X-rays pneumonia. That is more than one in
three healthy children.

These are the mistakes it was most sure about:

![Most confident mistakes of the small CNN](wrong_predictions.png)

All six are normal X-rays, and the model was about 99% sure or more that they were pneumonia. So these are not close cases where the model was
in doubt.

### DenseNet121

![Training curves of DenseNet121](densenet_curves.png)

This training is much calmer. The validation loss goes from 0.14 to 0.06 at epoch 5. After that the training loss keeps going down,
but the validation loss does not get better. This is a small sign of overfitting, and training stopped after epoch 9.

![Test results of DenseNet121](densenet_test_results.png)

It missed only 2 pneumonia cases, and the ROC-AUC went from 0.943 to 0.968. I hoped it would also fix the false alarms, but they only
went from 89 to 86.

### Changing the cutoff

Normally the model says "pneumonia" above 0.5. I also took a cutoff from the validation set to see if it helps.

| Model | Cutoff | Accuracy | Missed | False alarms |
|---|---|---|---|---|
| Small CNN | 0.5 | 0.845 | 8 | 89 |
| Small CNN | 0.354 | 0.821 | 4 | 108 |
| DenseNet121 | 0.5 | 0.859 | 2 | 86 |
| DenseNet121 | 0.437 | 0.846 | 2 | 94 |

A lower cutoff makes the model say "pneumonia" more often. For the small CNN this saved 4 more cases but gave 19 more false alarms.
For DenseNet it only added 8 false alarms and saved nobody. So I kept 0.5 for both.

### Why so many false alarms?

Both models did better on validation than on test. The ROC-AUC went from 0.991 to 0.943 for the small CNN, and from 0.998 to 0.968
for DenseNet121. My guess is that the normal images in the test folder are a bit different from the ones in the training folder. I
did not check this, and it is the first thing I would look at next.

## What I learned

- **A GPU matters a lot.** At first Colab gave me no GPU, and one epoch of the small CNN took about 11 minutes. On the T4 GPU it took
  about 13 seconds.
- **Accuracy can be confusing.** After the first epoch of the small CNN, validation accuracy was only 0.56 but ROC-AUC was already
  0.97. The model could separate the two classes, but 0.5 was not a good cutoff yet.
- **A bigger model does not fix everything.** DenseNet121 missed fewer pneumonia cases, but the false alarms stayed almost the same.

## Limitations

- All images are from one hospital and from small children. The models may not work for other patients.
- I trained each model once. Another run can give slightly different numbers.
- I did not check which part of the X-ray the models look at.
- This is a study project, not a tool for real diagnosis.

## How to run

Open one of the notebooks in Google Colab, choose a GPU runtime and click **Run all**. The dataset downloads by itself.

On your own computer, first run `pip install -r requirements.txt`.
