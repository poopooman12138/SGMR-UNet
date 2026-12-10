import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class CervicalDataset(Dataset):
    def __init__(self, image_path, label_path, training=True):
        """
        image_npy_path: image_train.npy 或 image_test.npy
        label_npy_path: label_train.npy 或 label_test.npy

        数据格式应该是：
        image: [N, 1, D, H, W]
        label: [N, 1, D, H, W]
        """
        self.images = np.load(image_path, mmap_mode='r')
        self.labels = np.load(label_path, mmap_mode='r')
        self.training = training

        assert len(self.images) == len(self.labels), 'image 和 label 数量不一致'
        assert self.images.shape == self.labels.shape, f"image 和 label shape 不一致: {self.images.shape}, {self.labels.shape}"

        print("加载数据完成")
        print("images shape:", self.images.shape)
        print("labels shape:", self.labels.shape)
        print("images dtype:", self.images.dtype)
        print("labels dtype:", self.labels.dtype)

    def __len__(self):
        return len(self.images)

    def random_flip(self, image, label):
        """
        image: [1, D, H, W]
        label: [1, D, H, W]
        对 H/W 方向做随机翻转。
        """
        # H 方向翻转
        if np.random.rand() < 0.5:
            image = np.flip(image, axis=2)
            label = np.flip(label, axis=2)

        # W 方向翻转
        if np.random.rand() < 0.5:
            image = np.flip(image, axis=3)
            label = np.flip(label, axis=3)

        return image, label

    def random_intensity(self, image):
        """
        简单强度增强，只对 image 做。
        image 已经是 [0, 1]。
        """

        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.9, 1.1)
            shift = np.random.uniform(-0.05, 0.05)

            image = image * scale + shift
            image = np.clip(image, 0.0, 1.0)

        return image

    def __getitem__(self, index):
        image = self.images[index].astype(np.float32)  # [1, D, H, W]
        label = self.labels[index].astype(np.float32)  # [1, D, H, W]

        # label 保证是 0/1
        label = (label > 0).astype(np.float32)

        if self.training:
            image, label = self.random_flip(image, label)
            image = self.random_intensity(image)

        # np.flip 后可能出现负 stride，必须 copy
        image = image.copy()
        label = label.copy()

        image = torch.from_numpy(image).float()
        label = torch.from_numpy(label).float()

        return {
            "image": image,
            "label": label
        }

def get_dataloader(image_path,
                   label_path,
                   batch_size=1,
                   shuffle=True,
                   training=True,
                   num_workers=0):
    dataset = CervicalDataset(image_path=image_path,
                              label_path=label_path,
                              training=training)
    loader = DataLoader(dataset,
                        batch_size=batch_size,
                        shuffle=shuffle,
                        num_workers=num_workers,
                        pin_memory=True)
    return loader

if __name__ == '__main__':
    base_dir = r'D:\pythoncase\cervical_PTV'

    train_image_path = os.path.join(base_dir, 'npy', '128', 'train', 'image_train.npy')
    train_label_path = os.path.join(base_dir, 'npy', '128', 'train', 'label_train.npy')

    test_image_path = os.path.join(base_dir, 'npy', '128', 'test', 'image_test.npy')
    test_label_path = os.path.join(base_dir, 'npy', '128', 'test', 'label_test.npy')

    train_loader = get_dataloader(image_path=train_image_path,
                                  label_path=train_label_path,
                                  batch_size=2,
                                  shuffle=True,
                                  training=True,
                                  num_workers=0)

    test_loader = get_dataloader(image_path=test_image_path,
                                  label_path=test_label_path,
                                  batch_size=2,
                                  shuffle=True,
                                  training=True,
                                  num_workers=0)

    # 测试读取一个 batch
    batch = next(iter(train_loader))

    image = batch["image"]
    label = batch["label"]

    print("一个 batch 的 shape：")
    print("image:", image.shape)
    print("label:", label.shape)

    print("image min/max:", image.min().item(), image.max().item())
    print("label unique:", torch.unique(label))