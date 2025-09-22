import os
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class CustomDataset(Dataset):
    def __init__(self, dataset_name, transform=None):
        if os.path.exists("/kaggle/input"):
            self.data_dir = "/kaggle/input/" + dataset_name
        else:
            self.data_dir = "./data/" + dataset_name

        self.transform = transform
        self.images = os.listdir(self.data_dir)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_path = os.path.join(self.data_dir, self.images[idx])
        image = Image.open(image_path)
        if self.transform:
            image = self.transform(image)
        return image

