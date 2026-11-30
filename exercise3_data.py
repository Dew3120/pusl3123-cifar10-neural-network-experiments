from torch.utils.data import Subset


def build_e3_views(
    dataset_factory, train_indices, val_indices, configuration,
    clean_transform, augmented_transform,
):
    if configuration not in ("baseline", "dropout", "augmentation"):
        raise ValueError(f"Unknown Exercise 3 configuration: {configuration}")

    train_transform = (
        augmented_transform if configuration == "augmentation" else clean_transform
    )

    train_data = dataset_factory(train_transform)
    validation_data = dataset_factory(clean_transform)
    clean_train_data = dataset_factory(clean_transform)

    if len({id(train_data), id(validation_data), id(clean_train_data)}) != 3:
        raise ValueError("The factory must create a separate dataset for each view.")

    train_indices = list(train_indices)
    return {
        "train": Subset(train_data, train_indices),
        "validation": Subset(validation_data, list(val_indices)),
        "clean_train": Subset(clean_train_data, train_indices),
    }