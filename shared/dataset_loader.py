"""
IU-CXR PyTorch Dataset Loader
Loads paired (image, text, labels) for multimodal training.
"""

import os
import ast
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoTokenizer

# Target disease labels we care about
LABELS = ["cardiomegaly", "consolidation", "infiltration",
          "pneumonia", "effusion", "pneumothorax", "edema"]

class IUCXRDataset(Dataset):
    """
    PyTorch Dataset for the Indiana University Chest X-Ray collection.
    Loads the frontal X-ray image + the clinical text findings for each patient.
    """

    def __init__(self, csv_path, images_dir, tokenizer_name="emilyalsentzer/Bio_ClinicalBERT",
                 image_size=224, max_text_len=256, split="train", split_ratio=0.8):
        """
        Args:
            csv_path:       Path to the preprocessed_reports.csv
            images_dir:     Path to the folder with all the PNG images
            tokenizer_name: Hugging Face tokenizer for the text encoder
            image_size:     Resize all images to this size (224x224 standard)
            max_text_len:   Maximum number of text tokens
            split:          "train" or "val"
            split_ratio:    Fraction of data used for training
        """
        super().__init__()
        self.images_dir = images_dir
        self.max_text_len = max_text_len

        # Load and filter the CSV
        df = pd.read_csv(csv_path)
        df = df[df["findings"].notna() & (df["findings"].str.len() > 10)].reset_index(drop=True)

        # Parse image_ids (stored as string representation of a list)
        df["image_ids"] = df["image_ids"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else []
        )

        # Keep only rows that have at least one image that exists on disk
        def find_valid_image(image_ids):
            for img_id in image_ids:
                # IU-CXR images are stored flat directly inside images_dir
                candidate = os.path.join(images_dir, img_id + ".png")
                if os.path.isfile(candidate):
                    return candidate
            return None

        df["image_path"] = df["image_ids"].apply(find_valid_image)
        df = df[df["image_path"].notna()].reset_index(drop=True)

        # Train/Val split
        split_idx = int(len(df) * split_ratio)
        if split == "train":
            self.df = df.iloc[:split_idx].reset_index(drop=True)
        else:
            self.df = df.iloc[split_idx:].reset_index(drop=True)

        print(f"[Dataset] {split.upper()} split: {len(self.df)} samples loaded.")

        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=3),  # CXRs are grayscale; convert to RGB
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # Text tokenizer
        print(f"[Dataset] Loading tokenizer: {tokenizer_name} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # --- Load Image ---
        image = Image.open(row["image_path"]).convert("RGB")
        image = self.transform(image)

        # --- Tokenize Text ---
        findings = row["findings"] if isinstance(row["findings"], str) else ""
        encoding = self.tokenizer(
            findings,
            padding="max_length",
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt"
        )
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        # --- Labels ---
        labels = torch.tensor(
            [float(row.get(lbl, 0)) for lbl in LABELS],
            dtype=torch.float32
        )

        return {
            "image": image,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "report_id": row["xml_file"]
        }


if __name__ == "__main__":
    # === UNIT TEST: Run this script to verify the dataset loads correctly ===
    CSV_PATH = "data/iu-cxr/preprocessed_reports.csv"
    IMAGES_DIR = "data/iu-cxr/images"

    print("Initializing training dataset...")
    train_dataset = IUCXRDataset(
        csv_path=CSV_PATH,
        images_dir=IMAGES_DIR,
        split="train"
    )

    print("Initializing validation dataset...")
    val_dataset = IUCXRDataset(
        csv_path=CSV_PATH,
        images_dir=IMAGES_DIR,
        split="val"
    )

    # Create a DataLoader (batch of 4)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

    print("\nFetching one sample batch...")
    batch = next(iter(train_loader))

    print(f"  Image batch shape:    {batch['image'].shape}")
    print(f"  Input IDs shape:      {batch['input_ids'].shape}")
    print(f"  Attention mask shape: {batch['attention_mask'].shape}")
    print(f"  Labels shape:         {batch['labels'].shape}")
    print(f"  First labels:         {batch['labels'][0]}")
    print(f"  Report IDs:           {batch['report_id']}")
    print("\n[SUCCESS] Dataset loader is working correctly!")
