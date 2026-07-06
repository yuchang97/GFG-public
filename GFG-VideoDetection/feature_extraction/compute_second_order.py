"""Step 1b: convert first-order deltas to second-order deltas.

Given first-order deltas d1 (from extract_first_order.py), computes
    d2[i] = (d1[i+1] - d1[i]) / h^2
recursively, mirroring the input directory tree. Run it once for delta_pred and once
for delta_obs to obtain delta2_pred / delta2_obs, the inputs to
compute_kinetic_feature.py.
"""

import argparse
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm

def process_recursive(
    src_root: Path, 
    dst_root: Path, 
    h: float = 1.0
):
    """
    递归扫描 src_root 下所有 .npy 文件，计算二阶导，
    并保持相同的目录结构保存到 dst_root。
    """
    if not src_root.exists():
        print(f"⚠️ Source root not found: {src_root}")
        return

    # 1. 使用 rglob 递归查找所有 .npy 文件 (核心修改)
    print(f"🔍 Scanning {src_root} recursively...")
    all_files = list(src_root.rglob("*.npy"))
    
    print(f"🚀 Found {len(all_files)} files. Starting conversion...")

    scale = h * h
    
    for src_path in tqdm(all_files, desc="Converting"):
        # 2. 计算相对路径，以保持目录结构
        # 例如: 
        # src_path = .../delta_pred/fake/Crafter/vid.npy
        # src_root = .../delta_pred
        # rel_path = fake/Crafter/vid.npy
        rel_path = src_path.relative_to(src_root)
        
        # 拼接目标路径
        dst_path = dst_root / rel_path
        
        # 3. 确保目标父目录存在 (例如创建 .../delta2_pred/fake/Crafter/)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 如果目标文件已存在，可选跳过 (根据需求开启下面这行)
        # if dst_path.exists(): continue

        try:
            # 4. 加载一阶导数据
            d1_data = np.load(src_path)
            
            # 检查帧数 (至少需要2帧一阶导才能算出1帧二阶导)
            if d1_data.shape[0] < 2:
                continue
                
            # 5. 计算二阶导 (向量化减法)
            # d2[i] = d1[i+1] - d1[i]
            d2_data = (d1_data[1:] - d1_data[:-1]) / scale
            
            # 6. 保存
            np.save(dst_path, d2_data.astype(np.float16))
            
        except Exception as e:
            print(f"❌ Error processing {src_path.name}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Recursively convert 1st order deltas to 2nd order.")
    parser.add_argument("--src-root", type=Path, required=True, help="first-order root (e.g. ./data/delta_pred)")
    parser.add_argument("--dst-root", type=Path, required=True, help="second-order output root (e.g. ./data/delta2_pred)")
    parser.add_argument("--h", type=float, default=1.0, help="Time step h (result divided by h^2)")
    
    args = parser.parse_args()

    # 直接对根目录进行递归处理，不再需要手动指定 real/fake
    # 脚本会自动保留 real/MSR-VTT 或 fake/Crafter 这样的结构
    process_recursive(args.src_root, args.dst_root, args.h)

    print(f"\n✅ All Done! Output saved to {args.dst_root}")

if __name__ == "__main__":
    main()


# python feature_extraction/compute_second_order.py --src-root ./data/delta_pred --dst-root ./data/delta2_pred
# python feature_extraction/compute_second_order.py --src-root ./data/delta_obs  --dst-root ./data/delta2_obs

