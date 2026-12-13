#!/bin/bash
set -eu
specs=()
for size in $(seq 384 64 1024); do
    if ((size % 128)); then
        specs+=("71:1.8:pg_$size,cg_$size")
    else
        specs+=("71:1.8:cg_$size,pg_$size")
    fi
done
sbatch -w gpu-8-vm -t 35 scripts/capacity.sbatch pressure "${specs[@]}"
