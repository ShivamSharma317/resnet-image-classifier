"""Test Kaggle API authentication and download."""

from kaggle.api.kaggle_api_extended import KaggleApi
import os

print("Testing Kaggle API...")

# Authenticate
api = KaggleApi()
api.authenticate()
print("[OK] Authentication successful!")

# Test listing datasets
try:
    datasets = api.dataset_list(search='fruits')
    print(f"\n[OK] Found {len(datasets)} datasets matching 'fruits'")
    for ds in datasets[:3]:
        print(f"  - {ds.ref}")
except Exception as e:
    print(f"[ERROR] Error listing datasets: {e}")

# Try downloading with detailed error handling
print("\nAttempting to download fruits-360/fruits-360...")
try:
    api.dataset_download_files('fruits-360/fruits-360', path='data/', unzip=True)
    print("[OK] Download successful!")
except Exception as e:
    print(f"[ERROR] Download failed: {e}")
    print(f"\nError type: {type(e).__name__}")
    print("\nPossible solutions:")
    print("1. Accept dataset terms on Kaggle website:")
    print("   https://www.kaggle.com/datasets/fruits-360/fruits-360")
    print("2. Regenerate API token in Kaggle settings")
    print("3. Check if you have dataset download permissions")

