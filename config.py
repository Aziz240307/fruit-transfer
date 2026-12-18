"""All settings in one place."""

CLASSES = ["mandarin", "orange", "grapefruit", "lemon", "kiwi", "apple"]

# Folder names of our classes inside the public Grocery Store Dataset
DATASET_FOLDER = {
    "mandarin": "Satsumas", "orange": "Orange", "grapefruit": "Red-Grapefruit",
    "lemon": "Lemon", "kiwi": "Kiwi", "apple": "Apple",
}
DATASET_URL = "https://github.com/marcusklasson/GroceryStoreDataset.git"
DATASET_COMMIT = "fc80ba90f803d79d0383df52c5a4ac5de99ff6fc"

IMG_SIZE = 224
BATCH_SIZE = 32
MAX_TRAIN_PER_CLASS = 75   # apple has 300 images, the other classes 39-75
MAX_VAL_PER_CLASS = 70

# Mean and std of ImageNet: ResNet18 was pretrained with this normalization
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# One entry per experiment: model, augmentation, learning rate, epochs
EXPERIMENTS = {
    "scratch":     dict(model="small_cnn", augment="basic", lr=1e-3, epochs=40),
    "finetune":    dict(model="resnet18",  augment="basic", lr=1e-4, epochs=15),
    "frozen":      dict(model="resnet18_frozen", augment="basic", lr=1e-3, epochs=15),
    "noaug":       dict(model="resnet18",  augment="none",  lr=1e-4, epochs=15),
    "strongcolor": dict(model="resnet18",  augment="strong_color", lr=1e-4, epochs=15),
}

# The main comparison uses 3 seeds, the other experiments use one
RUNS = [("scratch", 0), ("scratch", 1), ("scratch", 2),
        ("finetune", 0), ("finetune", 1), ("finetune", 2),
        ("frozen", 0), ("noaug", 0), ("strongcolor", 0)]
