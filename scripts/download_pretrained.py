#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""预训练权重下载脚本

下载 YOLOv12 backbone 预训练权重 (从官方 GitHub release)

用法:
    python scripts/download_pretrained.py --model n
    python scripts/download_pretrained.py --model s --output ./pretrained

支持模型: n, s, m, l, x
"""

import os
import sys
import argparse
import urllib.request
import hashlib


PRETRAINED_URLS = {
    'n': 'https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolov12n.pt',
    's': 'https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolov12s.pt',
    'm': 'https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolov12m.pt',
    'l': 'https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolov12l.pt',
    'x': 'https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolov12x.pt',
}


def download_file(url, target_path):
    """下载文件并显示进度"""
    print(f"Downloading {url}...")

    def report(block_num, block_size, total_size):
        downloaded = block_num * block_size / 1e6
        total = total_size / 1e6 if total_size > 0 else 0
        if total > 0:
            pct = min(downloaded / total * 100, 100)
            sys.stdout.write(f"\r  {downloaded:.1f}/{total:.1f} MB ({pct:.0f}%)")
            sys.stdout.flush()
        else:
            sys.stdout.write(f"\r  {downloaded:.1f} MB")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, target_path, reporthook=report)
    print()
    print(f"  Saved to: {target_path}")
    return target_path


def verify_checksum(filepath, expected_hash=None):
    """验证文件完整性 (SHA256)"""
    if expected_hash is None:
        return True
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha256.update(chunk)
    return sha256.hexdigest() == expected_hash


def main():
    parser = argparse.ArgumentParser(description='下载预训练权重')
    parser.add_argument('--model', type=str, default='n',
                        choices=['n', 's', 'm', 'l', 'x'],
                        help='模型大小')
    parser.add_argument('--output', type=str, default='./pretrained',
                        help='权重保存目录')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    target = os.path.join(args.output, f'yolov12{args.model}.pt')

    if os.path.exists(target):
        print(f"Already exists: {target}")
        print(f"  Size: {os.path.getsize(target) / 1e6:.1f} MB")
        return

    url = PRETRAINED_URLS[args.model]
    try:
        download_file(url, target)
    except Exception as e:
        print(f"Download failed: {e}")
        print("Please download manually from:")
        print(f"  {url}")
        print(f"  and save to: {target}")
        sys.exit(1)


if __name__ == '__main__':
    main()
