"""
Command-line tool for downloading and organizing datasets.

Usage:
    python download_dataset.py kaggle fruits-360/fruits-360
    python download_dataset.py huggingface cifar10
    python download_dataset.py organize ./raw_data --train 0.7 --val 0.15
"""

import argparse
import sys
from dataset_loader import (
    download_kaggle_dataset,
    download_huggingface_dataset,
    organize_dataset
)

def main():
    parser = argparse.ArgumentParser(
        description='Download and organize datasets for image classification',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download from Kaggle
  python download_dataset.py kaggle fruits-360/fruits-360

  # Download from HuggingFace
  python download_dataset.py huggingface cifar10

  # Organize dataset
  python download_dataset.py organize ./raw_data --train 0.7 --val 0.15
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Kaggle subcommand
    kaggle_parser = subparsers.add_parser('kaggle', help='Download from Kaggle')
    kaggle_parser.add_argument('dataset', help='Kaggle dataset name (e.g., username/dataset-name)')
    kaggle_parser.add_argument('--output', '-o', default='data/', help='Output directory')

    # HuggingFace subcommand
    hf_parser = subparsers.add_parser('huggingface', help='Download from HuggingFace')
    hf_parser.add_argument('dataset', help='HuggingFace dataset ID (e.g., cifar10, food101)')
    hf_parser.add_argument('--split', '-s', default='train', help='Dataset split (train, validation, test)')
    hf_parser.add_argument('--output', '-o', default='data/', help='Output directory')

    # Organize subcommand
    org_parser = subparsers.add_parser('organize', help='Organize dataset into train/val/test')
    org_parser.add_argument('source', help='Source directory with class subfolders')
    org_parser.add_argument('--output', '-o', default='data/', help='Output directory')
    org_parser.add_argument('--train', type=float, default=0.8, help='Training split ratio (default: 0.8)')
    org_parser.add_argument('--val', type=float, default=0.1, help='Validation split ratio (default: 0.1)')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    try:
        if args.command == 'kaggle':
            success = download_kaggle_dataset(args.dataset, args.output)
            sys.exit(0 if success else 1)

        elif args.command == 'huggingface':
            success = download_huggingface_dataset(
                args.dataset,
                split=args.split,
                extract_dir=args.output
            )
            sys.exit(0 if success else 1)

        elif args.command == 'organize':
            organize_dataset(
                args.source,
                target_dir=args.output,
                train_ratio=args.train,
                val_ratio=args.val
            )
            sys.exit(0)

    except Exception as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()
