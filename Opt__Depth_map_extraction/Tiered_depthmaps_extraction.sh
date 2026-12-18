# mkdir -p $TMPDIR/depth_npy
cp ../tieredImageNet.tar.gz $TMPDIR
cp -r ../Depth-Anything-V2 $TMPDIR
cd $TMPDIR

tar -xvf tieredImageNet.tar.gz -C .
echo $TMPDIR

source /path/to/your_virtual_env/bin/activate

python3 $TMPDIR/Depth-Anything-V2/Tiered_depthed_images_tonpy.py --save_path ../TieredImageNet_depth/depth_npy_train --setname train
# python3 $TMPDIR/Depth-Anything-V2/Tiered_depthed_images_tonpy.py --save_path ../TieredImageNet_depth/depth_npy_val --setname val
# python3 $TMPDIR/Depth-Anything-V2/Tiered_depthed_images_tonpy.py --save_path ../TieredImageNet_depth/depth_npy_test --setname test