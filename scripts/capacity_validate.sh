#!/bin/bash
# Each bracket endpoint uses the same trace within a single GPU allocation.
set -eu
mkdir -p results/capacity
for seed in 81 82 83; do
    if ((seed % 2)); then
        low=f8g,pg
        high=f8g,cg,pg
        reverse_low=pg,f8g
        reverse_high=pg,cg,f8g
    else
        low=pg,f8g
        high=pg,cg,f8g
        reverse_low=f8g,pg
        reverse_high=f8g,cg,pg
    fi
    sbatch -w gpu-8-vm -t 35 scripts/capacity.sbatch final "$seed:0.3:$low" "$seed:0.3333333333333333:$reverse_low"
    sbatch -w gpu-8-vm -t 40 scripts/capacity.sbatch final "$seed:1.8:$high"
    sbatch -w gpu-8-vm -t 40 scripts/capacity.sbatch final "$seed:2.2666666666666666:$reverse_high"
done
for spec in 81:2.466666666666667:f8g,cg,pg 82:2.466666666666667:pg,cg,f8g 83:2.466666666666667:f8g,cg,pg; do
    sbatch -w gpu-8-vm -t 40 scripts/capacity.sbatch final "$spec"
done
