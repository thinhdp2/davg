# DA-VG

G4 combines MedGemma and SKELEX for question-conditioned grounding. It aligns the specialist 14 × 14 feature grid to the MedGemma 32 × 32 native grid by area overlap. The grounding head predicts a spatial distribution. The model pools regional evidence from MedGemma and integrates four F2 tokens with the original image and question tokens.

Training starts from pinned pretrained encoders. The shared foundation learns DirectF2 and the A1 contextual adapter on train and validation. A method-specific grounding head and the final F2 projection and contextual adapter are then trained. G1 uses only MedGemma grounding features. G5 replaces SKELEX with ImageNet MAE. The source package retains the same feature transforms and regional pooling across the three arms.

Automatic prediction takes public QA inputs. Supervision uses gold boxes and answers. Evidence intervention will use a separate diagnostic evaluation path. See [experimental protocol](EXPERIMENTS.md).
