from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import torch


class MyDataset(Dataset):

    def __init__(self, main_dir, is_train):
        self.dataset = []
        data_filename = "cat_dog" if is_train == 0 else "cat_dog1" if is_train == 1 else "cat_dog2"
        for img_data in os.listdir(os.path.join(main_dir, data_filename)):
            img_path = os.path.join(main_dir, data_filename, img_data)
            label = img_data.split(".")[0]
            self.dataset.append([img_path, label, img_data])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        data = self.dataset[index]
        image_data = self.image_preprocess(Image.open(data[0]))
        label_data = torch.tensor(int(data[1]))
        image_name = data[2]
        return image_data, label_data, image_name

    @staticmethod
    def image_preprocess(x):
        return transforms.Compose([
           transforms.ToTensor(),
           transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])(x)


if __name__ == '__main__':
    data_path = r"."
    dataset_train = MyDataset(data_path, 0)
    dataset_test = MyDataset(data_path, 1)
    dataset_pred = MyDataset(data_path, 2)
    train_loader = DataLoader(dataset_train, 128, shuffle=True, num_workers=0, drop_last=True)
    test_loader = DataLoader(dataset_test, 128, shuffle=True, num_workers=0, drop_last=True)
    pred_loader = DataLoader(dataset_pred, shuffle=True, num_workers=0, drop_last=True)
    for i in range(2):
        print(next(iter(train_loader))[i])
        print(next(iter(train_loader))[i].shape)
        print(next(iter(test_loader))[i].shape)
        print(next(iter(pred_loader))[i].shape)
        print(next(iter(train_loader))[i].dtype)
        print(next(iter(test_loader))[i].dtype)
        print(next(iter(pred_loader))[i].dtype)
        # print(test_loader[1].shape)
        # print(test_loader[0].dtype)
        # print(test_loader[1].dtype)
