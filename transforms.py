import albumentations as A
from albumentations.pytorch import ToTensorV2
import config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transform(img_size=config.IMG_SIZE):

    return A.Compose([
        A.RandomResizedCrop(
            size=(img_size, img_size),
            scale=(0.6, 1.0)
        ),

        A.HorizontalFlip(p=0.5),

        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.15,
            rotate_limit=30,
            p=0.5
        ),

        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.3,
                contrast_limit=0.3
            ),
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
        ], p=0.6),

        A.OneOf([
            A.GaussNoise(std_range=(5.0, 25.0), p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.3),

        A.RandomGamma(gamma_limit=(80, 120), p=0.3),

        A.CoarseDropout(
            num_holes_range=(1, 8),
            hole_height_range=(16, 48),
            hole_width_range=(16, 48),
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


def get_tta_transforms(img_size=config.IMG_SIZE):

    base = A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

    hflip = A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.HorizontalFlip(p=1.0),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

    crop_center = A.Compose([
        A.CenterCrop(height=int(img_size * 0.9), width=int(img_size * 0.9)),
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

    crop_hflip = A.Compose([
        A.CenterCrop(height=int(img_size * 0.9), width=int(img_size * 0.9)),
        A.Resize(height=img_size, width=img_size),
        A.HorizontalFlip(p=1.0),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

    slight_rotate = A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Rotate(limit=(5, 5), p=1.0),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

    return [base, hflip, crop_center, crop_hflip, slight_rotate]