# Example RGB-D MIM pretraining on MiniImageNet (e.g. 3x A100).
# Edit the placeholders below before running:
#   1. /path/to/your/virtual_env/bin/activate
#   2. /path/to/your/output/dir
#   3. /path/to/your/data/dir          (RGB dataset root)
#   4. /path/to/your/depth_npy         (folder of depth .npy maps)
#   5. path to train_selfsup_pretrain.py (this folder, or a copy under $TMPDIR)

source /path/to/your/virtual_env/bin/activate

export MASTER_ADDR=127.0.0.1
export MASTER_PORT=12345
export WORLD_SIZE=3

REPO="$(cd "$(dirname "$0")" && pwd)"

echo "Start training..."
torchrun --nproc_per_node 3 "$REPO/train_selfsup_pretrain.py" \
    --output_dir /path/to/your/output/dir \
    --use_fp16 True \
    --arch vit_small \
    --epochs 1600 \
    --batch_size_per_gpu 128 \
    --teacher_temp 0.07 \
    --warmup_teacher_temp_epochs 30 \
    --norm_last_layer false \
    --dataset miniimagenet \
    --image_size 224 \
    --data_path /path/to/your/data/dir \
    --depth_npy_path /path/to/your/depth_npy \
    --saveckp_freq 50 \
    --shared_head true \
    --out_dim 8192 \
    --local_crops_number 10 \
    --global_crops_scale 0.25 1 \
    --local_crops_scale 0.05 0.25 \
    --pred_ratio 0 0.3 \
    --pred_ratio_var 0 0.2

echo "Finished training!"
