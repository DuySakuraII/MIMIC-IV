#!/bin/bash

cd /media/data3/users/nhumt/MIMIC-IV/EHR-Attention-Fusion

eval "$(conda shell.bash hook)"
conda activate nhumt

for nb in "$@"; do
    dirname=$(dirname "$nb")
    
    nohup papermill "$nb" "$nb" --cwd "$dirname" --log-output > "${dirname}/run.log" 2>&1 &
    echo "Bắt đầu chạy file: $nb, kiểm tra log tại ${dirname}/run.log"
done