# ImageNet statistics -- the CNN backbone is pretrained on ImageNet, so its
# input normalisation has to match. They are plain constants on purpose: the
# server imports them for its numpy preprocessing, so this module has to be
# importable without torchvision installed. torchvision is imported inside the
# two transform builders below, which only training and evaluation call.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(img_size=224, augment=None):
    """Training augmentation.

    Microscopy fields have no canonical orientation, so flips and full rotation
    are label-preserving here in a way they would not be for natural images.
    Colour jitter is kept mild: for Gram-stained DiBaS images, hue *is* part of
    the signal, and shifting it far enough turns a Gram-positive into something
    that looks Gram-negative. That ceiling is a domain constraint, not a tuning
    choice -- when more regularisation is needed, take it from the geometric
    augmentations below rather than by widening colour.
    """
    from torchvision import transforms

    augment = augment or {}

    # Random-resized cropping is the strongest regulariser available here. A
    # field of view is arbitrary -- the same sample photographed a little closer
    # is the same class -- so scale jitter is label-preserving, and it stops the
    # model memorising whole-image layout. `min_scale` of 1.0 restores the plain
    # resize, which is what the first 50-epoch run trained under.
    min_scale = augment.get('min_scale', 1.0)
    if min_scale < 1.0:
        geometry = transforms.RandomResizedCrop(
            (img_size, img_size), scale=(min_scale, 1.0),
            # Cells are not stretched in reality; keep aspect close to square so
            # a rod does not become a coccus.
            ratio=(0.9, 1.111),
        )
    else:
        geometry = transforms.Resize((img_size, img_size))

    pipeline = [
        geometry,
        transforms.RandomHorizontalFlip(p=augment.get('hflip', 0.5)),
        transforms.RandomVerticalFlip(p=augment.get('vflip', 0.5)),
        transforms.RandomRotation(degrees=augment.get('rotation', 30)),
        transforms.ColorJitter(
            brightness=augment.get('color_jitter', 0.2),
            contrast=augment.get('color_jitter', 0.2),
            saturation=augment.get('color_jitter', 0.2),
            hue=augment.get('color_jitter', 0.2) / 4,
        ),
        transforms.RandomAffine(
            degrees=0,
            translate=(augment.get('translate', 0.1),) * 2,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]

    # Erasing runs on the normalised tensor, so the cut-out region is filled
    # with the dataset mean rather than black. Occluding part of the field
    # forces the classifier to use more than one cell to decide.
    erasing_p = augment.get('random_erasing', 0.0)
    if erasing_p > 0:
        pipeline.append(transforms.RandomErasing(p=erasing_p, scale=(0.02, 0.15)))

    return transforms.Compose(pipeline)


def get_val_transforms(img_size=224):
    """Validation/test/inference transform.

    Also used for quantization calibration and by the server, so that what the
    model sees at deployment is exactly what it saw at evaluation.
    """
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
