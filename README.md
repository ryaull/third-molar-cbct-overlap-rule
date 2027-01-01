# AI versus a simple overlap rule for avoiding CBCT before wisdom tooth surgery

Before a lower wisdom tooth is removed, a surgeon wants to know whether its root touches the canal that carries
the jaw nerve. A panoramic X-ray only suggests the answer, so many patients also get a 3D scan (CBCT).
AI models are often proposed as a way to skip some of those scans. This repository asks how many scans an AI can
skip when it must still catch nearly every real contact, and whether it beats a one-line rule:
**scan only if the tooth and canal outlines overlap on the X-ray.**

**Short answer: at high sensitivity, the AI showed no advantage over the rule.**

| Method | Real contacts caught | Scans avoided | Cleared teeth that did have contact |
|---|---|---|---|
| Overlap rule | 98.7% | 7.7% (6.4 to 9.1) | 12.3% |
| AI, 95% target | 94.8% | 14.5% (12.7 to 16.5) | 26.5% |
| AI, 98% target | 98.2% | 8.5% (7.1 to 10.1) | 16.1% |
| AI, 99% target | 99.0% | 6.0% (4.9 to 7.3) | 12.3% |

Both methods use outlines drawn automatically. With both set to catch 98.7% of contacts, the AI avoided 0.7 points
fewer scans than the rule (95% interval: 2.4 fewer to 1.0 more). The AI did about as well as the two radiologists
in the original study.

![Why overlap on an X-ray does not always mean contact](figures/fig1_schematic.png)

![Scans avoided and ROC curves](figures/fig2_scans_avoided.png)

## Check the numbers in a minute

`results/predictions.csv` holds the held-out prediction for every tooth, so no training or images are needed:

```
pip install -r requirements.txt
python 4_tables.py
python 5_figures.py
```

## Run everything from the start

1. Download the [CONTACT dataset](https://www.kaggle.com/datasets/tugcetoprak92/contact-dataset) and unzip it into a folder
   called `contact_data`, so that `contact_data/trainImageFeatures.xlsx` exists.
2. Run the steps in order:

```
python 1_prepare.py    # decode the masks, mirror the teeth          (under 1 minute)
python 2_outline.py    # train the outline networks, five folds      (about 40 minutes on 2 CPU cores, uses a GPU if present)
python 3_evaluate.py   # train and test the contact models           (about 15 minutes on 2 CPU cores)
python 4_tables.py
python 5_figures.py
```

ImageNet weights are downloaded by `timm`. Results can differ slightly with other hardware or library versions.

## How it was tested

- 1,478 teeth, 1,100 of them with contact on CBCT.
- Five-fold cross-validation, repeated three times. Cut-offs were set on training teeth only.
- The dataset has no patient IDs, so blocks of ten file numbers were kept together as a stand-in.
- 95% intervals come from 1,000 resamples of those blocks.

## Limits

One hospital, no external test set, and only patients who already had a CBCT, so savings elsewhere will differ.
Contact on CBCT is not the same as nerve injury. No dentist or radiologist has reviewed the automatic outlines.
This is research code and is not for clinical use.

## Data, credit and licence

The X-rays are not included here. They belong to the authors of the dataset (CC BY-NC 4.0):

> Ulusoy AC, Toprak T, Selver MA, Güneri P, İlhan B. Panoramic radiographic features for machine learning based detection
> of mandibular third molar root and inferior alveolar canal contact. Sci Rep. 2025;15:4178.
> https://doi.org/10.1038/s41598-024-82915-5

`results/predictions.csv` contains the contact labels and overlap flags from that dataset, so the same licence covers it.
The code is under the MIT licence.

An AI assistant (Claude, Anthropic) wrote and ran the code under the direction of Rahul Neupane.

Data-quality work on the same dataset is a separate project: [WisdomTooth-project](https://github.com/ryaull/WisdomTooth-project).
