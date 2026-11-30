# Exercise 3: Regularisation and Generalisation Design Note

## 1. Three Experimental Setups and Controlled Comparison
In Exercise 3, we compare the same baseline CNN across three separate configurations:
- **Unchanged baseline:** Standard training and evaluation pipeline with no added dropout layer and no data augmentation.
- **Dropout only:** The baseline CNN with a dropout layer (`p = 0.5`) placed after `Flatten` `(N, 1024)` and before the final `Linear (1024 -> 10)` classifier, with data augmentation off.
- **Augmentation only:** The unchanged baseline CNN trained with `RandomAffine` applied only to training images before tensor conversion and normalisation, with no added dropout.

Testing each technique independently against the unchanged baseline keeps the comparison fair because we only change one thing at a time. If we changed the architecture and data augmentation together, we could not tell which choice caused any difference in behaviour.

## 2. Dropout (`p = 0.5`)
- **Placement and evaluation behaviour:** Dropout with `p = 0.5` is placed after `Flatten` `(N, 1024)` and before the final `Linear (1024 -> 10)` classifier. During training, activations are randomly zeroed with probability `0.5` (and remaining outputs scaled by `1 / (1 - p)`). During evaluation, dropout is turned off so it passes features through without masking.
- **Plausible benefit:** Randomly zeroing features during training may help prevent co-adaptation of features across the flattened representation and final classifier.
- **Limitation:** Masking too many useful features with `p = 0.5` could remove informative signal during training and make learning harder, especially when training on limited compute or smaller capacity.

## 3. Data Augmentation (`RandomAffine`)
- **Settings and pipeline position:** The CNN architecture stays unchanged. Augmentation is applied only to training images prior to tensor conversion and normalisation, using rotations from `-10` to `+10` degrees, translations up to `10%` of image width and height, nearest-neighbour interpolation, black fill (`0`), and no scaling or shear. Validation and evaluation views stay unaugmented so evaluation remains clean.
- **Plausible benefit:** Rotations (`-10` to `+10` degrees) and translations (up to `10%` of width and height) may help the model recognise objects when their position or orientation shifts slightly in the image.
- **Limitation:** Black fill (`0`) can create artificial borders or edges around shifted/rotated regions, which might look like extra boundaries in the image.

## 4. Scope, No Result Claims, and Assistance Note
No scores or outcomes are predicted or claimed here before training and evaluation results are measured. This draft was prepared with AI assistance and reviewed against the agreed Exercise 3 settings and baseline notes.

## References
- Baseline CNN architecture notes: https://github.com/Dew3120/pusl3123-cifar10-neural-network-experiments/blob/main/docs/exercise2-architecture.md
- PyTorch `torch.nn.Dropout` reference: https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout
- Torchvision `RandomAffine` reference: https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.RandomAffine.html
