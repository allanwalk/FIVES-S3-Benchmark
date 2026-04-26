from torch.utils.data import Dataset
import numpy as np
import torch
from PIL import Image
import cv2
from utils import weak_aug, no_aug

def loadTxt(filename):
    f = open(filename)
    context = list()
    for line in f:
        context.append(line.replace("\n", ""))
    return context

def default_loader(path):
    return Image.open(path).convert('RGB')

def check_image_shape_3channel(img, size):
    """
    Process image to 3-channel RGB format.
    - Grayscale (h, w) -> repeat to (h, w, 3)
    - RGB (h, w, 3) -> keep as is
    - RGBA (h, w, 4) -> convert to (h, w, 3)
    """
    h, w = size
    if not isinstance(img, np.ndarray):
        img = np.array(img)

    if len(img.shape) == 2:
        # Grayscale (h, w) -> (h, w, 3)
        import warnings
        warnings.warn(f"Grayscale image detected in 3-channel pipeline! Shape: {img.shape}. Duplicating to 3 channels.")
        img = np.stack([img, img, img], axis=-1)
    elif len(img.shape) == 3:
        if img.shape[2] == 1:
            # Single channel (h, w, 1) -> (h, w, 3)
            img = np.repeat(img, 3, axis=-1)
        elif img.shape[2] == 4:
            # RGBA -> RGB
            img = img[:, :, :3]
        # RGB (h, w, 3) stays as is

    # Resize if needed
    if img.shape[:2] != (h, w):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)

    assert img.shape == (h, w, 3), f"Expected shape ({h}, {w}, 3), got {img.shape}"
    return img.astype(np.float32)


def check_label_shape(img, size):
    """
    Process label to 1-channel binary mask format.
    - Any input -> convert to grayscale -> (h, w, 1)
    """
    h, w = size
    if not isinstance(img, np.ndarray):
        img = np.array(img)

    if len(img.shape) == 3:
        if img.shape[2] == 3 or img.shape[2] == 4:
            # RGB/RGBA -> grayscale
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        elif img.shape[2] == 1:
            img = img[:, :, 0]

    # Now img is 2D (h, w)
    if len(img.shape) == 2:
        img = np.expand_dims(img, axis=-1)

    # Resize if needed
    if img.shape[:2] != (h, w):
        img = cv2.resize(img[:, :, 0], (w, h), interpolation=cv2.INTER_NEAREST)
        img = np.expand_dims(img, axis=-1)

    assert img.shape == (h, w, 1), f"Expected shape ({h}, {w}, 1), got {img.shape}"
    return img.astype(np.float32)


# Keep old function for backward compatibility
def check_data_shape(img, size):
    """Deprecated: Use check_image_shape_3channel or check_label_shape instead."""
    return check_image_shape_3channel(img, size)

class ImageDataSet_Train(Dataset):
    def __init__(self,
                 txt_path,
                 img_dir,
                 label_dir,
                 size,
                 transform,
                 loader=default_loader,
                 sort=False):
        fileNames = [name for name in loadTxt(str(txt_path))]
        if sort:
            fileNames.sort()
        self.fileNames = fileNames
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.size = size
        self.loader = loader
        self.transform = transform

    def preprocess(self, img, size, label=None, DA=False):
        img = img.resize(size, Image.BICUBIC)
        label = label.resize(size, Image.BICUBIC)
        img = np.array(img)
        label = np.array(label)
        if self.transform and DA:
                sample = self.transform(image=img, mask=label)
                img, label = sample['image'], sample['mask']
        # Image: 3 channels, Label: 1 channel
        img = check_image_shape_3channel(img, size)
        label = check_label_shape(label, size)
        # normalize
        if img.max() > 1.0:
            img = img / 255.0
        if label.max() > 1.0:
            label = label / 255.0
        # Binarize label
        label = (label > 0.5).astype(np.float32)
        # (h, w, c) -> (c, h, w)
        img, label = img.transpose((2, 0, 1)), label.transpose((2, 0, 1))
        return img, label

    def __getitem__(self, idx):
        fileName = self.fileNames[idx]
        img = self.loader(str(self.img_dir / fileName))
        label = self.loader(str(self.label_dir / fileName))
        img, label = self.preprocess(img, self.size, label=label, DA=True)
        return torch.from_numpy(img).float(), torch.from_numpy(label).float()

    def __len__(self):
        return len(self.fileNames)

class ImageDataSet_Valid(Dataset):
    def __init__(self,
                 txt_path,
                 img_dir,
                 label_dir,
                 size,
                 loader=default_loader,
                 sort=False):
        fileNames = [name for name in loadTxt(str(txt_path))]
        if sort:
            fileNames.sort()
        self.fileNames = fileNames
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.size = size
        self.loader = loader

    def preprocess_image(self, img, size):
        img = img.resize(size, Image.BICUBIC)
        img = np.array(img)
        img = check_image_shape_3channel(img, size)
        # normalize
        if img.max() > 1.0:
            img = img / 255.0
        # (h, w, 3) -> (3, h, w)
        img = img.transpose((2, 0, 1))
        return img

    def preprocess_label(self, label, size):
        label = label.resize(size, Image.BICUBIC)
        label = np.array(label)
        label = check_label_shape(label, size)
        # normalize
        if label.max() > 1.0:
            label = label / 255.0
        # Binarize
        label = (label > 0.5).astype(np.float32)
        # (h, w, 1) -> (1, h, w)
        label = label.transpose((2, 0, 1))
        return label

    def __getitem__(self, idx):
        fileName = self.fileNames[idx]
        img = self.loader(str(self.img_dir / fileName))
        label = self.loader(str(self.label_dir / fileName))
        img = self.preprocess_image(img, self.size)
        label = self.preprocess_label(label, self.size)
        return torch.from_numpy(img).float(), torch.from_numpy(label).float()

    def __len__(self):
        return len(self.fileNames)

class ImageDataSet_Semi1(Dataset):
    def __init__(self,
                 un_txtPath,
                 img_dir,
                 size,
                 transform,
                 labeled_texPath=None,
                 transform_weak=no_aug,
                 loader=default_loader,
                 sort=False):
        if labeled_texPath is not None:
            fileNames = [name for name in loadTxt(str(un_txtPath))] + [name for name in loadTxt(str(labeled_texPath))]
        else:
            fileNames = [name for name in loadTxt(str(un_txtPath))]
        if sort:
            fileNames.sort()
        self.fileNames = fileNames
        self.img_dir = img_dir
        self.size = size
        self.loader = loader
        self.transform = transform
        self.transform_weak = transform_weak

    def preprocess(self, img, size, DA_s=False):
        img = img.resize(size, Image.BICUBIC)
        if DA_s:  # RandAugment
            img = self.transform(img)
        img = np.array(img)
        img = check_image_shape_3channel(img, size)
        # normalize
        if img.max() > 1.0:
            img = img / 255.0
        # (h, w, 3) -> (3, h, w)
        img = img.transpose((2, 0, 1))
        return img

    def __getitem__(self, idx):
        fileName = self.fileNames[idx]
        img = self.loader(str(self.img_dir / fileName))
        img = self.preprocess(img, self.size)
        img = torch.from_numpy(img).float()
        img = self.transform_weak(img)
        return img

    def __len__(self):
        return len(self.fileNames)

"""
S3 Semi-supervised dataset (3-channel)
"""

class ImageDataSet_Semi2(Dataset):
    def __init__(self,
                 un_txtPath,
                 img_dir,
                 size,
                 transform,
                 labeled_texPath=None,
                 transform_weak=no_aug,
                 loader=default_loader,
                 sort=False):
        if labeled_texPath is not None:
            fileNames = [name for name in loadTxt(str(un_txtPath))] + [name for name in loadTxt(str(labeled_texPath))]
        else:
            fileNames = [name for name in loadTxt(str(un_txtPath))]
        if sort:
            fileNames.sort()
        self.fileNames = fileNames
        self.img_dir = img_dir
        self.size = size
        self.loader = loader
        self.transform = transform
        self.transform_weak = transform_weak

    def preprocess(self, img, size, DA_s=False):
        img = img.resize(size, Image.BICUBIC)
        if DA_s:  # RandAugment
            img = self.transform(img)
        img = np.array(img)
        img = check_image_shape_3channel(img, size)
        # normalize
        if img.max() > 1.0:
            img = img / 255.0
        # (h, w, 3) -> (3, h, w)
        img = img.transpose((2, 0, 1))
        return img

    def __getitem__(self, idx):
        fileName = self.fileNames[idx]
        img = self.loader(str(self.img_dir / fileName))
        img1 = self.preprocess(img, self.size)
        img2 = self.preprocess(img, self.size, DA_s=True)
        img1, img2 = torch.from_numpy(img1).float(), torch.from_numpy(img2).float()
        img1, img2 = self.transform_weak(torch.cat((img1, img2))).chunk(2)
        return img1, img2

    def __len__(self):
        return len(self.fileNames)

"""
UniMatch (3-channel)
"""

class ImageDataSet_Semi3(Dataset):
    def __init__(self,
                 un_txtPath,
                 img_dir,
                 size,
                 transform,
                 transform_weak=no_aug,
                 loader=default_loader,
                 sort=False):
        fileNames = [name for name in loadTxt(str(un_txtPath))]
        if sort:
            fileNames.sort()
        self.fileNames = fileNames
        self.img_dir = img_dir
        self.size = size
        self.loader = loader
        self.transform = transform
        self.transform_weak = transform_weak

    def preprocess(self, img, size, DA_s=False):
        img = img.resize(size, Image.BICUBIC)
        if DA_s:  # RandAugment
            img = self.transform(img)
        img = np.array(img)
        img = check_image_shape_3channel(img, size)
        # normalize
        if img.max() > 1.0:
            img = img / 255.0
        # (h, w, 3) -> (3, h, w)
        img = img.transpose((2, 0, 1))
        return img

    def __getitem__(self, idx):
        fileName = self.fileNames[idx]
        img = self.loader(str(self.img_dir / fileName))
        img1 = self.preprocess(img, self.size)
        img2 = self.preprocess(img, self.size, DA_s=True)
        img3 = self.preprocess(img, self.size, DA_s=True)
        img1 = torch.from_numpy(img1).float()
        img2, img3 = torch.from_numpy(img2).float(), torch.from_numpy(img3).float()
        img1, img2, img3 = self.transform_weak(torch.cat((img1, img2, img3))).chunk(3)
        return img1, img2, img3

    def __len__(self):
        return len(self.fileNames)

"""
ST & ST++ (3-channel)
"""

class ImageDataSet1(Dataset):
    def __init__(self,
                 txt_path,
                 img_dir,
                 size,
                 loader=default_loader,
                 transform=False,
                 sort=False):
        fileNames = [name for name in loadTxt(str(txt_path))]
        if sort:
            fileNames.sort()
        self.fileNames = fileNames
        self.img_dir = img_dir
        self.size = size
        self.loader = loader
        self.transform = transform

    def preprocess(self, img, size):
        img = img.resize(size, Image.BICUBIC)
        img = np.array(img)
        img = check_image_shape_3channel(img, size)
        # normalize
        if img.max() > 1.0:
            img = img / 255.0
        # (h, w, 3) -> (3, h, w)
        img = img.transpose((2, 0, 1))
        return img

    def __getitem__(self, idx):
        fileName = self.fileNames[idx]
        img = self.loader(str(self.img_dir / fileName))
        img = self.preprocess(img, self.size)
        return torch.from_numpy(img).float()

    def __len__(self):
        return len(self.fileNames)


class ImageDataSet4(Dataset):
    def __init__(self,
                 txt_path,
                 un_txt_path,
                 img_dir,
                 label_dir,
                 pseudo_dir,
                 size,
                 transform,
                 transform_weak,
                 loader=default_loader,
                 sort=False):

        self.fileNames_l = [name for name in loadTxt(str(txt_path))]
        self.fileNames_u = [name for name in loadTxt(str(un_txt_path))]
        fileNames = self.fileNames_l + self.fileNames_u
        if sort:
            fileNames.sort()
        self.fileNames = fileNames
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.pseudo_dir = pseudo_dir
        self.size = size
        self.loader = loader
        self.transform = transform
        self.transform_weak = transform_weak

    def preprocess(self, img, size, label=None, DA=False):
        img = img.resize(size, Image.BICUBIC)
        label = label.resize(size, Image.BICUBIC)
        img = np.array(img)
        label = np.array(label)
        if self.transform and DA:
                sample = self.transform(image=img, mask=label)
                img, label = sample['image'], sample['mask']
        # Image: 3 channels, Label: 1 channel
        img = check_image_shape_3channel(img, size)
        label = check_label_shape(label, size)
        # normalize
        if img.max() > 1.0:
            img = img / 255.0
        if label.max() > 1.0:
            label = label / 255.0
        # Binarize label
        label = (label > 0.5).astype(np.float32)
        # (h, w, c) -> (c, h, w)
        img, label = img.transpose((2, 0, 1)), label.transpose((2, 0, 1))
        return img, label

    def __getitem__(self, idx):
        fileName = self.fileNames[idx]
        img = self.loader(str(self.img_dir / fileName))
        if fileName in self.fileNames_l:
            label = self.loader(str(self.label_dir / fileName))
        else:
            label = self.loader(str(self.pseudo_dir / fileName))
        img, label = self.preprocess(img, self.size, label=label, DA=True)
        return torch.from_numpy(img).float(), torch.from_numpy(label).float()

    def __len__(self):
        return len(self.fileNames)


class ImageDataSet_multi(Dataset):
    def __init__(self, txt_path, img_dir, label_dir, loader=default_loader, transform=False, sort=False, seed=42):
        fileNames = [name for name in loadTxt(str(txt_path))]
        self.sort = sort
        if sort:
            fileNames.sort()
        self.fileNames = fileNames
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.loader = loader
        self.seed = seed
        self.transform = transform

    def preprocess_label(self, label, size):
        label = label.resize(size, Image.BILINEAR)
        label = np.array(label)
        # 在這裡處理標籤
        label_class1 = np.zeros((512, 512))
        label_class2 = np.zeros((512, 512))

        label_class1[label == 1] = 0
        label_class2[label == 2] = 1

        return label_class2[np.newaxis, :, :]

    def preprocess(self, img, size, label=False):
        img = img.resize(size, Image.BILINEAR)
        img = np.array(img)

        if len(img.shape) == 2:
            img = np.expand_dims(img, axis=2)

        elif len(img.shape) == 3:
            img = img[:, :, 0][:, :, np.newaxis]

        assert img.shape == (512, 512, 1)

        if label:
            img_trans = img.transpose((2, 0, 1))
            return img_trans
        else:
            img = img / 255.0
            return img.transpose((2, 0, 1))

    def __getitem__(self, idx):
        fileName = self.fileNames[idx]

        img = self.loader(str(self.img_dir / fileName))
        label = self.loader(str(self.label_dir / fileName))

        img = self.preprocess(img, (512, 512))
        label = self.preprocess_label(label, (512, 512))

        img = torch.from_numpy(img)
        label = torch.from_numpy(label)

        return img, label

    def __len__(self):
        return len(self.fileNames)