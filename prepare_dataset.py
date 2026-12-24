import os
import glob
import pyarrow.parquet as pq
from PIL import Image
from io import BytesIO

SOURCE = "data/raw"
DESTINATION = "data/processed"

LABELS = {
    21: "early_blight",
    22: "late_blight",
    23: "healthy"
}

SPLITS = {
    "train": "train-*.parquet",
    "validation": "validation-*.parquet",
    "test": "test-*.parquet"
}

for split, pattern in SPLITS.items():
    files = glob.glob(os.path.join(SOURCE, pattern))

    for file in files:
        parquet = pq.ParquetFile(file)
        count = 0

        for batch in parquet.iter_batches(
            batch_size=128,
            columns=["image", "label"]
        ):
            for row in batch.to_pylist():
                label = row["label"]

                if label not in LABELS:
                    continue

                category = LABELS[label]
                folder = os.path.join(DESTINATION, split, category)
                os.makedirs(folder, exist_ok=True)

                image_bytes = row["image"]["bytes"]

                if not image_bytes:
                    continue

                image = Image.open(BytesIO(image_bytes)).convert("RGB")

                filename = f"{os.path.basename(file)}_{count}.jpg"
                image.save(os.path.join(folder, filename), quality=95)

                count += 1

        print(f"Processed {file}: {count} images")

print("\nDataset extraction completed!")