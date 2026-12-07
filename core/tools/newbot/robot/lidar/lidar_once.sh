#!/bin/bash
# lidar_once.sh N OUT: run the lidar dump dataflow for N scans into OUT (read-only sensor)
export PATH=/home/HwHiAiUser/.conda/envs/gosim/bin:$PATH; cd ~/dora-loop/lidar
sed -e "s/N: '30'/N: '$1'/" -e "s#OUT: .*#OUT: $2#" scan_dump.yml > scan_tmp.yml
timeout 60 dora run scan_tmp.yml --stop-after 12s > run_tmp.log 2>&1; wc -l < $2
