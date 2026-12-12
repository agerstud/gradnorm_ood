import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets.folder import IMG_EXTENSIONS


def pil_loader(path):
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')


class RecursiveImageDataset(Dataset):
    """Loads every image under root at any depth.

    Labels are the relative parent folder, e.g. 'a/abbey' for SUN397.
    Works for flat and nested layouts.
    """

    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform

        samples = []
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if fn.lower().endswith(IMG_EXTENSIONS):
                    samples.append(os.path.join(dirpath, fn))
        if not samples:
            raise RuntimeError(f"No images found under {root}")
        samples.sort()

        rel_dirs = [os.path.relpath(os.path.dirname(p), root) for p in samples]
        self.classes = sorted(set(rel_dirs))
        class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.samples = samples
        self.targets = [class_to_idx[d] for d in rel_dirs]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img = pil_loader(self.samples[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]
