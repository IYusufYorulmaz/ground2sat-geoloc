from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
def make_tf(h, w):
    return transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    
class CVUSADataset(Dataset):
    def __init__(self, df, root, sat_col, grd_tf, sat_tf):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.sat_col = sat_col
        self.grd_tf = grd_tf
        self.sat_tf = sat_tf
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        grd = Image.open(f"{self.root}/{row.ground_path}").convert("RGB")
        sat = Image.open(f"{self.root}/{row[self.sat_col]}").convert("RGB")
        return self.grd_tf(grd), self.sat_tf(sat)
