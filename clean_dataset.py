from PIL import Image
import os

folders = [
    "data/train/Cat",
    "data/train/Dog",
    "data/test/Cat",
    "data/test/Dog"
]

for folder in folders:

    print(f"\nChecking {folder}")

    for file in os.listdir(folder):

        path = os.path.join(folder, file)

        try:

            img = Image.open(path)

            img = img.convert("RGB")

            img.save(path)

        except Exception:

            print("Removing:", path)

            os.remove(path)

print("\nDataset cleaned successfully.")