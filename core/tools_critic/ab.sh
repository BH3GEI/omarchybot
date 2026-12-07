#!/bin/bash
# tools_critic/ab.sh <slot>   end-to-end A/B of the critic switch on the suite (valve_turn, held-out seeds 1000-1019),
# one episode at a time per slot; run the three slots side by side on ONE host (launch: tools_critic/bg.sh ab_<slot> 'bash tools_critic/ab.sh <slot>')
#   base_wm     wm path, switch off (physics imagination ranks every screened variant, widened set if all fail)
#   base_retry  retry path, switch off (screen order)
#   crit        DORA_WM_CRITIC=valve_logreg_fast: K=0 on wm and retry (critic only), then K=2 on wm (critic, imagine top 2)
cd "$(dirname "$0")/.."
run(){ $PY suite.py run --tasks valve_turn --n 20 --jobs 1 "$@"; }
M=tools_critic/models/valve_logreg_fast.json
case $1 in
  base_wm)    run --paths wm    --out evalsuite/out/critic_base_wm ;;
  base_retry) run --paths retry --out evalsuite/out/critic_base_retry ;;
  crit)       DORA_WM_CRITIC=$M DORA_WM_CRITIC_K=0 run --paths wm,retry --out evalsuite/out/critic_k0
              DORA_WM_CRITIC=$M DORA_WM_CRITIC_K=2 run --paths wm --out evalsuite/out/critic_k2 ;;
  *) echo "unknown slot $1"; exit 2 ;;
esac
