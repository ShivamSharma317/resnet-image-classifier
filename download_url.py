"""Download datasets from direct URLs."""

import os
import zipfile
import shutil
from pathlib import Path
import urllib.request
from tqdm import tqdm

def download_url(url, output_path):
    """Download file from URL with progress bar."""
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    class ProgressBar(urllib.request.urlopen):
        def read(self, blocksize=1024*1024):
            try:
                self.total_size = int(self.headers['Content-Length'])
            except (KeyError, AttributeError):
                self.total_size = None

            if not hasattr(self, 'progress_bar'):
                self.progress_bar = tqdm(total=self.total_size, unit='B', unit_scale=True)

            chunk = super().read(blocksize)
            self.progress_bar.update(len(chunk))
            return chunk

    print(f"Downloading {url}...")
    urllib.request.urlretrieve(url, output_path)
    print(f"Downloaded to {output_path}")

# Public datasets with direct download links
DATASETS = {
    'pets': 'https://www.microsoft.com/en-us/download/confirmation.aspx?id=54746',
    'flower17': 'http://www.robots.ox.ac.uk/~vgg/data/flowers/17/17flowers.tgz',
    'caltech101': 'http://www.vision.caltech.edu/Image_Datasets/Caltech101/101_ObjectCategories.tar.gz',
}

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Download datasets')
    parser.add_argument('dataset', choices=list(DATASETS.keys()), help='Dataset to download')
    parser.add_argument('--output', '-o', default='data/', help='Output directory')

    args = parser.parse_args()

    url = DATASETS[args.dataset]
    output_file = os.path.join(args.output, f'{args.dataset}.zip')

    download_url(url, output_file)
    print("Download complete!")
