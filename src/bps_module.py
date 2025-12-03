import os
import boto3
import pandas as pd
import torch
from botocore import UNSIGNED
from botocore.config import Config
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pytorch_lightning as pl


def get_file_from_s3(s3_client: boto3.client, bucket_name: str, s3_file_path: str, local_file_path: str) -> str:
    """
    Downloads a single file from S3 to a local path.
    """
    os.makedirs(local_file_path, exist_ok=True)
    file_name = os.path.basename(s3_file_path)
    download_path = os.path.join(local_file_path, file_name)
    s3_client.download_file(bucket_name, s3_file_path, download_path)
    return download_path


def save_tiffs_local_from_s3(s3_client: boto3.client, bucket_name: str, s3_path: str, local_fnames_meta_path: str, save_file_path: str) -> None:
    """
    Reads a local CSV for filenames and downloads corresponding TIFFs from S3.
    """
    df = pd.read_csv(local_fnames_meta_path)
    filenames = df.iloc[:, 0].tolist()

    for fname in filenames:
        s3_file_path = os.path.join(s3_path, fname).replace(os.sep, '/')
        get_file_from_s3(s3_client, bucket_name, s3_file_path, save_file_path)


def filter_metadata(df: pd.DataFrame, dose_Gy_specifier: str, hr_post_exposure_val: int) -> pd.DataFrame:
    """
    Filters the metadata DataFrame based on dose and exposure time.
    """
    if dose_Gy_specifier not in ['hi', 'med', 'low']:
        raise ValueError("dose_Gy_specifier must be one of ['hi', 'med', 'low']")
    if hr_post_exposure_val not in [4, 24, 48]:
        raise ValueError("hr_post_exposure_val must be one of [4, 24, 48]")

    fe_dose_map = {'hi': 0.82, 'med': 0.3, 'low': 0.0}
    xray_dose_map = {'hi': 1.0, 'med': 0.1, 'low': 0.0}

    fe_mask = (df['particle_type'] == 'Fe') & \
              (df['dose_Gy'] == fe_dose_map[dose_Gy_specifier]) & \
              (df['hr_post_exposure'] == hr_post_exposure_val)

    xray_mask = (df['particle_type'] == 'X-ray') & \
                (df['dose_Gy'] == xray_dose_map[dose_Gy_specifier]) & \
                (df['hr_post_exposure'] == hr_post_exposure_val)

    subset_df = pd.concat([df[fe_mask], df[xray_mask]]).sort_values('filename').reset_index(drop=True)
    return subset_df


class BPSMouseDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None, target_label='particle_type'):
        self.annotations = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.target_label = target_label
        self.labels = self.annotations[self.target_label].astype('category').cat.codes.values

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.annotations.iloc[idx, 0])
        try:
            image = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            print(f"Warning: File not found {img_path}. Skipping.")
            return None, None
        
        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)

        if self.transform:
            image = self.transform(image)

        return image, label


class BPSDataModule(pl.LightningDataModule):
    def __init__(self,
                 local_data_dir: str,
                 bucket_name: str,
                 s3_path: str,
                 dose_Gy_specifier: str,
                 hr_post_exposure_val: int,
                 batch_size: int = 8,
                 num_workers: int = 4,
                 random_state: int = 42):
        super().__init__()
        self.local_data_dir = local_data_dir
        self.bucket_name = bucket_name
        self.s3_path = s3_path
        self.dose_Gy = dose_Gy_specifier
        self.hr_post_exposure = hr_post_exposure_val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.random_state = random_state
        self.s3_client = boto3.client('s3', config=Config(signature_version=UNSIGNED))

        self.train_dir = os.path.join(self.local_data_dir, 'train')
        self.val_dir = os.path.join(self.local_data_dir, 'validate')
        self.test_dir = os.path.join(self.local_data_dir, 'test')
        self.train_csv_path = os.path.join(self.train_dir, 'train.csv')
        self.val_csv_path = os.path.join(self.val_dir, 'val.csv')
        self.test_csv_path = os.path.join(self.test_dir, 'test.csv')

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def prepare_data(self) -> None:
        s3_meta_csv_path = f'{self.s3_path}/meta.csv'
        local_meta_csv_path = os.path.join(self.local_data_dir, 'meta.csv')

        os.makedirs(self.train_dir, exist_ok=True)
        os.makedirs(self.val_dir, exist_ok=True)
        os.makedirs(self.test_dir, exist_ok=True)

        if not os.path.exists(local_meta_csv_path):
            print("Downloading metadata from S3...")
            get_file_from_s3(self.s3_client, self.bucket_name, s3_meta_csv_path, self.local_data_dir)

        print("Filtering metadata...")
        df = pd.read_csv(local_meta_csv_path)
        filtered_df = filter_metadata(df, self.dose_Gy, self.hr_post_exposure)

        print("Splitting data into 70% train, 15% validation, 15% test...")
        train_df, temp_df = train_test_split(
            filtered_df, test_size=0.30, random_state=self.random_state, stratify=filtered_df['particle_type']
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, random_state=self.random_state, stratify=temp_df['particle_type']
        )

        train_df.to_csv(self.train_csv_path, index=False)
        val_df.to_csv(self.val_csv_path, index=False)
        test_df.to_csv(self.test_csv_path, index=False)
        print(f"Split complete. Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)} samples.")

        print("Downloading training images...")
        save_tiffs_local_from_s3(self.s3_client, self.bucket_name, self.s3_path, self.train_csv_path, self.train_dir)
        print("Downloading validation images...")
        save_tiffs_local_from_s3(self.s3_client, self.bucket_name, self.s3_path, self.val_csv_path, self.val_dir)
        print("Downloading test images...")
        save_tiffs_local_from_s3(self.s3_client, self.bucket_name, self.s3_path, self.test_csv_path, self.test_dir)
        print("Data preparation complete.")

    def setup(self, stage: str = None):
        self.train_dataset = BPSMouseDataset(self.train_csv_path, self.train_dir, transform=self.transform)
        self.val_dataset = BPSMouseDataset(self.val_csv_path, self.val_dir, transform=self.transform)
        self.test_dataset = BPSMouseDataset(self.test_csv_path, self.test_dir, transform=self.transform)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False)


def main():
    BUCKET_NAME = "nasa-bps-training-data"
    S3_PATH = "Microscopy/train"
    LOCAL_DATA_DIR = "./data"
    DOSE = 'hi'
    HOUR = 4

    print("Initializing BPSDataModule...")
    bps_datamodule = BPSDataModule(
        local_data_dir=LOCAL_DATA_DIR,
        bucket_name=BUCKET_NAME,
        s3_path=S3_PATH,
        dose_Gy_specifier=DOSE,
        hr_post_exposure_val=HOUR
    )

    bps_datamodule.prepare_data()
    bps_datamodule.setup()


    print("\nTesting the training dataloader...")
    train_loader = bps_datamodule.train_dataloader()
    for i, (images, labels) in enumerate(train_loader):
        if images is None: continue 
        print(f"Batch {i+1}: Image batch shape: {images.shape}, Label batch shape: {labels.shape}")
        if i == 2:
            break


if __name__ == "__main__":
    main()