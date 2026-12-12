#!/bin/bash
# 사용: bash run_fm.sh <모델...> [장수]   예) bash run_fm.sh sam2l medsam2 medsam
cd /path/to/fetreg/src/fm
C=/path/to/fetreg/cache
export HF_HOME=$C/hf TORCH_HOME=$C/torch
N=""; MODELS=()
for a in "$@"; do if [[ $a =~ ^[0-9]+$ ]]; then N=$a; else MODELS+=($a); fi; done
for m in "${MODELS[@]}"; do
  case $m in
    sam2l)   P=$C/sam2_src/sam2:$C/sam2_site:$C/reg_site:$C/fm_site ;;
    medsam2) P=$C/fm_src/MedSAM2:$C/sam2_site:$C/reg_site:$C/fm_site ;;
    medsam)  P=$C/fm_site:$C/reg_site ;;
  esac
  PYTHONPATH=$P ../../.venv/bin/python run.py $m $N 2>&1 | tee ../../fm_out/run_${m}${N:+_smoke}.log
done
