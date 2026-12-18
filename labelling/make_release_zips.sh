#!/bin/bash
# builds the zip files that are attached to the GitHub Release data-v1 (run once; nothing is changed in the source folders)
set -e
ML=/home/asharma/Desktop/ml_models; O=$ML/gmn-sky-mask-release-files; U=$ML/u_net/1764_images
cd $U && zip -r -q -1 $O/training_set_1764.zip final_dataset -x '*/.made_by_export' && echo "training done"
cd $ML && zip -r -q -1 $O/test_sets.zip test_sets/pilot_heldout test_sets/pilot_heldout2 test_sets/recent_144_reviewed test_sets/big4_nov3 test_sets/new_cameras_dec17 && echo "test sets done"
cd $ML && zip -q -1 $O/weights_pytorch.zip u_net/1764_images/ml_unet_1764/results_pretrained_s0/unet_1764_pretrained_s0.pt u_net/1764_images/ml_unet_1764/results_plain24_distill_2X_s1/unet_1764_plain24_distill_2X_s1.pt && echo "weights done"
cd $O && sha256sum *.zip > SHA256SUMS.txt && ls -l --block-size=M *.zip && cat SHA256SUMS.txt && echo "ALL DONE"
