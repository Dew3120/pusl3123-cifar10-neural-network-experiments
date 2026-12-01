import unittest

from exercise3_data import build_e3_views


class DummyDataset:
    def __init__(self, transform):
        self.images = [10, 20, 30, 40, 50, 60]
        self.labels = [0, 1, 2, 3, 4, 5]
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        label = self.labels[index]

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def dataset_factory(transform):
    return DummyDataset(transform)


def clean_transform(image):
    return image + 1


def augmented_transform(image):
    return image + 100

class TestE3DataIsolation(unittest.TestCase):

    def check_configuration(self, configuration, expected_train):
        train_indices = [0, 2, 4]
        val_indices = [1, 3, 5]

        views = build_e3_views(
            dataset_factory,
            train_indices,
            val_indices,
            configuration,
            clean_transform,
            augmented_transform
        )

        # Check the returned view names
        self.assertEqual(
            set(views.keys()),
            {"train", "validation", "clean_train"}
        )

        # Check dataset indices
        self.assertEqual(views["train"].indices, train_indices)
        self.assertEqual(views["validation"].indices, val_indices)
        self.assertEqual(views["clean_train"].indices, train_indices)

        # Check image-label pairs
        expected_validation = [(21, 1), (41, 3), (61, 5)]
        expected_clean_train = [(11, 0), (31, 2), (51, 4)]

        self.assertEqual(list(views["train"]), expected_train)
        self.assertEqual(
            list(views["validation"]), expected_validation
        )
        self.assertEqual(
            list(views["clean_train"]), expected_clean_train
        )

        # Check that all datasets are separate objects
        self.assertEqual(
            len({id(view.dataset) for view in views.values()}),
            3
        )

        # Change only the training dataset's transform
        views["train"].dataset.transform = lambda image: image + 1000

        self.assertEqual(
            list(views["train"]),
            [(1010, 0), (1030, 2), (1050, 4)]
        )

        # Confirm evaluation datasets remain unchanged
        self.assertEqual(
            list(views["validation"]), expected_validation
        )
        self.assertEqual(
            list(views["clean_train"]), expected_clean_train
        )

    def test_baseline(self):
        self.check_configuration(
            "baseline",
            [(11, 0), (31, 2), (51, 4)]
        )

    def test_dropout(self):
        self.check_configuration(
            "dropout",
            [(11, 0), (31, 2), (51, 4)]
        )

    def test_augmentation(self):
        self.check_configuration(
            "augmentation",
            [(110, 0), (130, 2), (150, 4)]
        )


if __name__ == "__main__":
    unittest.main()
