"""Step 1a: export first-order deltas with the SD v1.5 tangent projection (JVP).

For each frame, the latent score direction is mapped back to pixel space through the
Jacobian-Vector Product of the VAE decoder (Neural Tangent Projection). Multi-GPU.

Input : extracted frame folders  <data_root>/<label>/<gen>/<mode>/<video>/*.jpg
Output: one npy per video, mirroring the tree:
  <output_root>/delta_pred/<label>/<gen>/<mode>/<video>.npy   tangent-projected motion (T-1,3,224,224)
  <output_root>/delta_obs /<label>/<gen>/<mode>/<video>.npy   observed inter-frame difference (T-1,3,224,224)

Run (from the repo root GFG-VideoDetection/):
  nohup python feature_extraction/extract_first_order.py \
    ./data/video_frames ./data \
    --model ./checkpoint/stable-diffusion-v1-5 \
    --gpus 0,1,2,3 \
    --loader-batch-size 8 \
    --gpu-batch-size 4 \
    --num-workers 8 \
    --frames 8 > extract_first_order.log 2>&1 &
"""
import argparse
import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as T
import re

# GFG SD-v1.5 tangent-projection detector (same directory)
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from sd_detector import SDDetector

# -----------------------------------------------------------------------------
# 1. 全局目录扫描器 (替代原来的 split 读取)
# -----------------------------------------------------------------------------
def scan_frame_folders(data_root: Path, path_filter: str = None) -> list:
    """
    遍历 data_root，找到所有包含图片的最底层文件夹作为独立的视频样本。
    返回 list dict: [{"frame_dir": Path, "stem": str, "target_sub": str}, ...]
    """
    if not data_root.exists():
        print(f"❌ Data root not found: {data_root}")
        return []

    print(f"📂 Scanning '{data_root}' for frame folders...")
    frame_dirs = set()
    
    # 扫描常见的图片格式，找到它们所在的父目录
    valid_extensions = ['*.jpg', '*.jpeg', '*.png']
    for ext in valid_extensions:
        for img_path in data_root.rglob(ext):
            frame_dirs.add(img_path.parent)

    video_list = []
    for fdir in sorted(list(frame_dirs)):
        # fdir 例如: ./Data/GenVideo/video_frames/fake/Crafter/test/Crafter_5
        stem = fdir.name  # "Crafter_5"
        
        # 相对于 data_root 的父级目录，即 target_sub 
        # 例如 fdir.parent 是 ./Data/GenVideo/video_frames/fake/Crafter/test
        # 相对路径就是 fake/Crafter/test
        target_sub = str(fdir.parent.relative_to(data_root))

        # 路径过滤（如只跑 'MSR-VTT' 或 'fake'）
        if path_filter and (path_filter.lower() not in target_sub.lower()):
            continue

        video_list.append({
            "frame_dir": fdir,
            "stem": stem,
            "target_sub": target_sub
        })

    print(f"✅ Found {len(video_list)} valid video frame folders.")
    return video_list

# -----------------------------------------------------------------------------
# 2. Dataset 定义 (直接读取图片帧)
# -----------------------------------------------------------------------------
class FrameFolderDataset(Dataset):
    def __init__(self, subset_list, max_frames=10):
        self.max_frames = max_frames
        self.samples = subset_list 
        
        # 严格遵守你原代码的归一化要求：转换到 [-1, 1]
        self.transform = T.Compose([
            T.Resize((224, 224)), # 注意：原代码是 (576, 1024)，如果需要请改这里
            T.ToTensor(), 
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) 
        ])

    def __len__(self): 
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        frame_dir = item['frame_dir']
        stem = item['stem']
        
        if not frame_dir.exists():
            return None

        # 查找图片文件
        valid_extensions = ('.jpg', '.jpeg', '.png')
        frame_files = [f for f in frame_dir.iterdir() if f.is_file() and f.suffix.lower() in valid_extensions]
        
        if not frame_files:
            return None
            
        # 必须按数字提取排序，保证时序正确 (frame1.jpg, frame2.jpg ...)
        def get_frame_num(p):
            m = re.search(r'\d+', p.name)
            return int(m.group()) if m else 0
            
        frame_files.sort(key=get_frame_num)
        
        # 截取最大帧数
        frame_files = frame_files[:self.max_frames]
        
        frames_tensor = []
        try:
            for f in frame_files:
                img = Image.open(f).convert('RGB')
                img_t = self.transform(img)
                frames_tensor.append(img_t)
            
            video_tensor = torch.stack(frames_tensor)
            
            if video_tensor.shape[0] < 2: 
                return None
                
            return {"video_data": video_tensor, "stem": stem, "target_sub": item['target_sub']}
        except Exception as e:
            return None

def collate_fn_skip_none(batch):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0: return None
    return batch

# -----------------------------------------------------------------------------
# 3. 核心处理逻辑 
# -----------------------------------------------------------------------------
def process_and_save_batch(detector, batch_items, output_root, t_ratio, args):
    if not batch_items: return []
    all_frames_input = [] 
    video_meta = []
    current_idx = 0
    
    for item in batch_items:
        video = item['video_data']
        frames_curr = video[:-1]
        count = len(frames_curr)
        if count < 1: continue
        all_frames_input.append(frames_curr)
        video_meta.append({"stem": item['stem'], "target_sub": item['target_sub'], "start_idx": current_idx, "count": count, "raw_video_ref": video})
        current_idx += count

    if not all_frames_input: return []
    full_input = torch.cat(all_frames_input, dim=0)
    total_frames = full_input.shape[0]
    gpu_bs = args.gpu_batch_size
    all_preds = []

    with torch.no_grad():
        for i in range(0, total_frames, gpu_bs):
            batch_slice = full_input[i:min(i + gpu_bs, total_frames)].to(detector.device)
            pred_slice = detector.run_detection(batch_slice, t_ratio=t_ratio)
            all_preds.append(pred_slice.detach().cpu())

    if not all_preds: return []
    full_preds_tensor = torch.cat(all_preds, dim=0)
    results = []
    
    for meta in video_meta:
        stem = meta['stem']
        target_sub = meta['target_sub']
        start = meta['start_idx']
        count = meta['count']
        raw_video = meta['raw_video_ref']

        dir_pred = output_root / "delta_pred" / target_sub
        dir_obs  = output_root / "delta_obs" / target_sub
        
        dir_pred.mkdir(parents=True, exist_ok=True)
        dir_obs.mkdir(parents=True, exist_ok=True)

        delta_pred = full_preds_tensor[start : start+count].numpy().astype(np.float16)
        raw_np = raw_video.numpy()
        delta_obs = (raw_np[1:] - raw_np[:-1]).astype(np.float16)

        np.save(dir_pred / f"{stem}.npy", delta_pred)
        np.save(dir_obs / f"{stem}.npy", delta_obs)
        results.append({"video": stem, "status": "ok", "frames": count, "folder": target_sub})
        
    return results

# -----------------------------------------------------------------------------
# 4. Worker 进程 (GPU 核心工作区)
# -----------------------------------------------------------------------------
def worker_process(rank, gpu_id, subset_list, args):
    device_str = f"cuda:{gpu_id}"
    print(f"🎮 [Rank {rank}] Launching on {device_str} with {len(subset_list)} videos...")

    try:
        detector = SDDetector(model_id=args.model, device=device_str)
    except TypeError:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        detector = SDDetector(model_id=args.model, device="cuda")

    dataset = FrameFolderDataset(subset_list=subset_list, max_frames=args.frames)
    
    if len(dataset) == 0:
        print(f"⚠️ [Rank {rank}] No videos found in this shard.")
        return

    loader = DataLoader(
        dataset,
        batch_size=args.loader_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn_skip_none,
        pin_memory=True
    )

    results = []
    for batch in tqdm(loader, desc=f"GPU {gpu_id}", position=rank):
        if batch is None: continue
        try:
            res = process_and_save_batch(detector, batch, args.output_root, args.t_ratio, args)
            results.extend(res)
        except Exception as e:
            print(f"⚠️ [Rank {rank}] Error: {e}")

    df = pd.DataFrame(results)
    log_name = f"export_log_rank{rank}.csv"
    df.to_csv(args.output_root / log_name, index=False)
    print(f"✅ [Rank {rank}] Done. Saved to {log_name}")


# -----------------------------------------------------------------------------
# 5. Main (主控)
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path, help="视频帧的根目录")
    parser.add_argument("output_root", type=Path, help="特征导出的输出目录")
    parser.add_argument("--subset-filter", type=str, default=None, help="只处理路径包含该词的样本")
    parser.add_argument("--loader-batch-size", type=int, default=8)
    parser.add_argument("--gpu-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--model", type=str, default="./checkpoint/stable-diffusion-v1-5")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--t-ratio", type=float, default=0.005)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="仅处理前N个用于调试")
    parser.add_argument("--gpus", type=str, default=None, help="如 '0,1,2,3'")
    parser.add_argument("--skip-existing-dir", type=Path, default=None)

    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    total_gpus = torch.cuda.device_count()
    if args.gpus:
        gpu_ids = [int(x.strip()) for x in args.gpus.split(',')]
        gpu_ids = [g for g in gpu_ids if g < total_gpus]
    else:
        gpu_ids = list(range(total_gpus))
    
    num_gpus = len(gpu_ids)
    print(f"🚀 Found {total_gpus} GPUs, using {num_gpus}: {gpu_ids}")
    
    if num_gpus == 0:
        print("❌ No GPUs available!")
        return

    # 1. 扫描获得所有需要处理的帧文件夹
    full_list = scan_frame_folders(args.data_root, args.subset_filter)
    
    if args.limit:
        full_list = full_list[:args.limit]
        print(f"✂️ Limiting to first {args.limit} folders.")

    # 2. 过滤已存在的文件
    if not args.overwrite:
        print("Checking existing files to skip...")
        new_list = []
        skipped = 0
        skipped_in_extra = 0
        
        for item in full_list:
            stem = item['stem']
            sub = item['target_sub']
            should_skip = False
            
            if (args.output_root / "delta_pred" / sub / f"{stem}.npy").exists():
                should_skip = True
                skipped += 1
            elif args.skip_existing_dir:
                possible_paths = [
                    args.skip_existing_dir / sub / f"{stem}.npy",
                    args.skip_existing_dir / f"{stem}.npy",
                ]
                for p in possible_paths:
                    if p.exists():
                        should_skip = True
                        skipped_in_extra += 1
                        break
            
            if not should_skip:
                new_list.append(item)
        
        print(f"⏭️ Skipped {skipped} files (in output_root/delta_pred/).")
        if args.skip_existing_dir:
            print(f"⏭️ Skipped {skipped_in_extra} files (in {args.skip_existing_dir}).")
        full_list = new_list

    total_videos = len(full_list)
    if total_videos == 0:
        print("🎉 All videos processed.")
        return

    # 3. 切分任务 (Data Sharding)
    chunk_size = int(np.ceil(total_videos / num_gpus))
    processes = []
    
    mp.set_start_method('spawn', force=True)

    for rank, gpu_id in enumerate(gpu_ids):
        start = rank * chunk_size
        end = min((rank + 1) * chunk_size, total_videos)
        
        subset_list = full_list[start:end]
        if not subset_list: continue
            
        p = mp.Process(target=worker_process, args=(rank, gpu_id, subset_list, args))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    print("🎉 All GPU workers finished.")

if __name__ == "__main__":
    main()