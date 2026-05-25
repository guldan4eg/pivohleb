import albumentations as A
from albumentations.pytorch import ToTensorV2
import config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transform(img_size=config.IMG_SIZE):

    return A.Compose([
        A.RandomResizedCrop(
            size=(img_size, img_size),
            scale=(0.7, 1.0)
        ),

        A.HorizontalFlip(p=0.5),

        A.Rotate(limit=20, p=0.5),

        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.4,
                contrast_limit=0.4
            ),
            A.RandomBrightnessContrast(p=1.0)
        ], p=0.6),

        A.CoarseDropout(
            num_holes_range=(1, 8),
            hole_height_range=(16, 32),
            hole_width_range=(16, 32),
            p=0.3
        ),

        A.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),

        ToTensorV2()
    ])


def get_val_transform(img_size=config.IMG_SIZE):

    return A.Compose([
        A.Resize(
            height=img_size,
            width=img_size
        ),

        A.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),

        ToTensorV2()
    ])