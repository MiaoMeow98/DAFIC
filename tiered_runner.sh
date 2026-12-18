REPO_SRC="$(cd "$(dirname "$0")" && pwd)"

# ==========================  Copy+Unzip TieredImageNet RGB & Depth to $TMPDIR  ========================================
cp -r "$REPO_SRC" "$TMPDIR/DAFIC" &
cp ../tieredImageNet.tar.gz "$TMPDIR" &
cp ../TieredImageNet_depth_meta_train.tar.gz "$TMPDIR" &
cp ../TieredImageNet_depth_meta_val.tar.gz "$TMPDIR" &
cp ../TieredImageNet_depth_meta_test.tar.gz "$TMPDIR" &
wait
cd "$TMPDIR"

tar -xf tieredImageNet.tar.gz -C . &
tar -xf TieredImageNet_depth_meta_train.tar.gz -C . &
tar -xf TieredImageNet_depth_meta_val.tar.gz -C . &
tar -xf TieredImageNet_depth_meta_test.tar.gz -C . &
wait

mv tiered_imagenet tieredImageNet

mkdir -p depth_npy
mv depth_npy_train depth_npy/
mv depth_npy_val depth_npy/
mv depth_npy_test depth_npy/

echo "$TMPDIR"
# ===========================================================================================================================

source /path/to/your_virtual_env/bin/activate

python3 "$TMPDIR/DAFIC/run_trainer.py" \
    --model_yaml tiered_DAFIC_1shot.yaml \
    --data_root "$TMPDIR/tieredImageNet" \
    --depth_npy_path "$TMPDIR/depth_npy"
