# 🧠 Brain Tumor Detection and Localization from MRI

## 📌 Project Overview

This project is a two-stage deep learning pipeline for brain MRI. A ResNet-50 classifier flags slices that contain a tumor, and a ResUNet segmentation model outlines the tumor, pixel by pixel, on the flagged slices. The data are 3,929 MRI slices with manual tumor masks from 110 patients with lower-grade glioma in The Cancer Genome Atlas (TCGA).

A slice classifier like this one usually reports about 98% accuracy and stops there. I wanted to know what that number actually measures, so the second half of the project tests it: a screening threshold, Dice and IoU by tumor size, a patient-level view, a controlled leakage audit, and two tests of what the classifier looks at. **On the test set the pipeline reached an AUC of 0.998 and a mean Dice of 0.901, but every test patient also appeared in training. With the model held fixed, splitting by patient lowered AUC from 0.962 to 0.922, and the classifier still called about half of tumor slices "tumor" after the tumor was erased.**

## 📂 Repository Files

| File | Description |
|------|-------------|
| `Brain_Tumor_MRI_Detection.ipynb` | Notebook with data loading, the classifier and segmenter, the two-stage pipeline, and the extended evaluation |
| `utilities.py` | Custom data generator for the segmenter, the focal Tversky loss, and the two-stage `prediction()` function |
| `data_mask.csv` | One row per slice: image path, mask path, and whether the slice contains tumor (3,929 rows) |
| `data.csv` | Patient-level table that comes with the dataset (not used in this analysis) |
| `dataset_README.md` | Description of the original dataset |
| `resnet-50-MRI.json` | Architecture of the pretrained tumor classifier |
| `ResUNet-MRI.json` | Architecture of the pretrained segmentation model |
| `classifier-resnet-model.json`, `ResUNet-model.json` | Architectures saved from the notebook |
| `figures/` | The 9 figures shown below |
| `.gitignore` | Keeps the image folders and the large weight files out of the repository |

## 🧹 Data Preparation

- Used the Kaggle LGG segmentation dataset: **110 patients, 3,929 slices, each with a manual tumor mask**. Each slice is 256 x 256 pixels with three MRI sequences stored as color channels: pre-contrast, FLAIR, and post-contrast.
- **1,373 slices (34.9%) contain tumor.**
- The `patient_id` column in the CSV does not match the image folder in **3,894 of 3,929 rows**, so the folder name was used as the real patient ID.
- The classifier data were split at random by slice (15% held out for testing, fixed random seed): 2,839 training, 500 validation, and **590 test slices (224 with tumor, 366 without)**.
- The classifier scales each image to 0 to 1. The segmenter standardizes each image and was trained on tumor slices only.
- Both models use pretrained weights loaded from file instead of being retrained here, since one classifier epoch would take over an hour on a laptop CPU. There is no record of which slices those weights were trained on, so the test scores are treated with caution, and the leakage audit trains a separate classifier from scratch.
- Fixed four problems in the starting code before evaluating:
  - The layer-freezing loop never froze the ResNet base. After the fix, 2,163,714 parameters train instead of 23.5 million.
  - The prediction step dropped the last 14 test slices. All 590 are now scored.
  - Images were converted from BGR to RGB when they were already RGB, which swapped the colors in the figures.
  - The classification report compared text labels to number labels.
- To rerun the notebook, download the dataset from Kaggle and place the 110 `TCGA_...` patient folders next to the notebook. The weight files (`weights.hdf5`, `weights_seg.hdf5`) are not included because they exceed GitHub's file size limit. The notebook ran on Python 3.11 with TensorFlow 2.15.

![MRI slices with the true tumor mask and the AI predicted mask](figures/prediction_grid.png)

## 🛠️ Skills & Tools Applied

- **Language and Environment:** Python, Visual Studio Code, Jupyter Notebook, conda (Python 3.11)
- **Libraries:** TensorFlow and Keras 2.15, NumPy, pandas, scikit-learn, scikit-image, OpenCV, Matplotlib, Seaborn, Plotly
- **Deep Learning:** transfer learning with ResNet-50, ResUNet segmentation, focal Tversky loss, two-stage detection and segmentation, feature extraction
- **Model Evaluation:** ROC and AUC, threshold analysis, sensitivity and specificity, Dice, IoU, patient-level metrics, grouped cross-validation
- **Explainability:** Grad-CAM, occlusion testing with inpainting, a control experiment
- **Debugging and Reproducibility:** fixing silent bugs in starting code, fixed random seeds, a full Restart and Run All
- **Clinical Knowledge:** FLAIR abnormality in lower-grade glioma, mass effect, the cost of a missed tumor versus a false alarm, safe wording for a non-diagnostic tool

## 📈 Business Questions Answered

This project provides insights into:

- How often does the classifier miss a tumor slice, and what threshold suits screening?
- How accurately does the segmenter outline tumors, and does tumor size matter?
- What do the missed tumors and false alarms look like?
- Does the pipeline find tumor in every patient who has one?
- How much does splitting by slice instead of by patient inflate the scores?
- Does the classifier actually look at the tumor?

## 💡 Key Insights

### Detection and Screening Threshold

- On all 590 test slices the classifier reached an **AUC of 0.998**. At the default threshold of 0.5 it missed 9 of 224 tumor slices and raised 3 false alarms.
- Lowering the threshold to **0.1 removed 4 of the 9 misses at no cost**. At 0.01 only 3 tumor slices were missed, at the cost of 12 more false alarms.
- These thresholds were compared on the test set itself, so the choice would need to be confirmed on new data.

| Threshold | Missed tumors | False alarms | Sensitivity | Specificity |
|---:|---:|---:|---:|---:|
| 0.5 | 9 | 3 | 0.960 | 0.992 |
| 0.1 | 5 | 3 | 0.978 | 0.992 |
| **0.01** | **3** | **15** | **0.987** | **0.959** |
| 0.001 | 1 | 35 | 0.996 | 0.904 |

![ROC curve for the tumor classifier on the full test set](figures/roc_curve.png)

### Segmentation and Tumor Size

- Across the 224 tumor slices, the segmenter scored a **mean Dice of 0.901 (median 0.930)** and a mean IoU of 0.831. Only 3 slices scored below 0.5.
- **Small tumors are the weak spot.** The smallest quarter of tumors averaged a Dice of 0.814, against 0.951 for the largest quarter, and 6 of the 9 missed tumors fell in that smallest group.
- Most missed tumors would still have been outlined well by the segmenter. In the two-stage pipeline the classifier, not the segmenter, limits what reaches the reader.

| Tumor size (pixels) | Slices | Mean Dice | Missed at 0.5 | Missed at 0.01 |
|---|---:|---:|---:|---:|
| 42 to 675 (smallest 25%) | 56 | 0.814 | 6 | 2 |
| 698 to 1,468 | 56 | 0.906 | 1 | 1 |
| 1,470 to 2,609 | 56 | 0.932 | 0 | 0 |
| 2,630 to 7,524 (largest 25%) | 56 | 0.951 | 2 | 0 |

![Dice score versus tumor size, with missed tumors in red](figures/dice_vs_tumor_size.png)

### Error Analysis

- Most missed tumors are small, but two are large lesions that the classifier scored 0.235 and 0.363.
- The false alarms at the 0.01 threshold are mostly slices near the skull base, the eye sockets, and the top of the head, where normal anatomy is bright and complex. The highest false-alarm score was 0.537.

![Tumors missed at the 0.5 threshold](figures/missed_tumors.png)

![False alarms at the 0.01 threshold](figures/false_alarms.png)

### Patient Level and Leakage Audit

- **92 of the 93 test patients with tumor** had at least one slice flagged.
- **All 109 patients in the test set also had slices in the training set**, because the data were split by slice rather than by patient.
- To measure the effect, a fresh ImageNet ResNet-50 extracted features from every slice, and the same classifier head was trained with 5-fold cross-validation two ways. Only the split changed.
- **Splitting by patient lowered AUC from 0.962 to 0.922**, and every patient-split fold scored below the weakest random-split fold. Sensitivity at 0.5 dropped from 0.830 to 0.765, and specificity from 0.942 to 0.882.
- Slices from the same patient look alike, so a random split lets a model recognize patients it has already seen. The headline scores likely overstate performance on new patients.

| Measure (mean of 5 folds) | Random slice split | Patient split |
|---|---:|---:|
| Patients shared between training and test | 110 | 0 |
| AUC | 0.962 | 0.922 |
| Sensitivity at 0.5 | 0.830 | 0.765 |
| Specificity at 0.5 | 0.942 | 0.882 |

![Random slice split versus patient split with the same model and training](figures/leakage_audit.png)

### Explainability: Does the Classifier Look at the Tumor?

- **Grad-CAM placed most of the classifier's attention outside the tumor**, on the skull edge, scalp, image borders, and eye sockets. The heat peak landed on or near the tumor in only 12.5% of tumor slices, and the median share of heat inside the tumor was 0.
- Grad-CAM on this network is coarse (an 8 by 8 grid), so an occlusion test checked the same question without it. The tumor was erased from each detected slice and filled in from the surrounding tissue.
- Erasing the tumor lowered the median tumor probability from 1.0 to 0.482, but **49.8% of the 215 detected slices were still called tumor**.
- A control placed the same kind of patch on tumor-free slices. Their tumor rate rose only from 0.8% to 5.7%, so the patch alone rarely explains the result.
- The classifier does use the tumor, but in about half of slices it reaches the same answer from the rest of the image. Some of that evidence is real, such as compressed or shifted ventricles (mass effect). Some may come from cues such as the skull edge or overall scan appearance.

![Grad-CAM on detected tumors, with the true tumor outlined in white](figures/gradcam_detected.png)

![Grad-CAM on the highest-scoring tumor-free slices](figures/gradcam_false_alarms.png)

![Occlusion test: original slices and the same slices with the tumor erased](figures/occlusion_test.png)

## 🚀 Learning Outcomes

Building this project strengthened my skills in:

📌 Loading and running pretrained Keras models from saved architectures and weights<br>
📌 Finding and fixing silent bugs that change results without raising an error<br>
📌 Choosing a decision threshold around the cost of a missed tumor<br>
📌 Measuring segmentation quality with Dice and IoU, broken down by tumor size<br>
📌 Designing a controlled experiment to measure data leakage<br>
📌 Testing a model's explanation with Grad-CAM, occlusion, and a control

## 🔮 Next Steps

- Fine-tune the full classifier and retrain the segmenter on a patient-level split, and report those scores as the main result.
- Choose the screening threshold on a separate validation set instead of the test set.
- Test on scans from other hospitals and on high-grade gliomas.
- Give the classifier neighboring slices as extra input so it can use whole-scan context.
- Compare Grad-CAM with other explanation methods to see whether the off-tumor attention holds up.

## 🙌 Acknowledgment

This project taught me that a 98% accuracy figure says little until you know which patients produced it and what the model looked at. Checking by patient, by tumor size, and with the tumor erased turned one number into a clear picture of what the pipeline does well and where it cannot yet be trusted.

Dataset: [Brain MRI segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) on Kaggle. Images come from [The Cancer Imaging Archive (TCGA-LGG)](https://www.cancerimagingarchive.net/collection/tcga-lgg/). Buda, M., Saha, A., and Mazurowski, M. A., "Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm," *Computers in Biology and Medicine* 109 (2019). Methods: He, K., et al., ["Deep Residual Learning for Image Recognition"](https://arxiv.org/abs/1512.03385), CVPR 2016; Abraham, N., and Khan, N. M., ["A Novel Focal Tversky Loss Function with Improved Attention U-Net for Lesion Segmentation"](https://arxiv.org/abs/1810.07842), ISBI 2019; Selvaraju, R. R., et al., ["Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"](https://arxiv.org/abs/1610.02391), ICCV 2017.

This is a research and learning project, not a clinical tool.

## 👨‍💻 Author

**Omar Shazley**: Data Analyst | Python, Excel, SQL, and healthcare data analytics

💼 [LinkedIn](https://www.linkedin.com/in/omar-shazley-914a16b1/)<br>
💻 [GitHub Portfolio](https://github.com/Bromar95)<br>
📧 Email: [omarshazley@gmail.com](mailto:omarshazley@gmail.com)

✨ If you like this project, don't forget to ⭐ star the repo!
