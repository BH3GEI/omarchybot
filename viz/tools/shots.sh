#!/bin/bash
# screenshots of the viewer with headless Chrome (on a mini):  viz/tools/shots.sh BASE_URL OUTDIR
u=$1;o=$2;mkdir -p $o;C="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";P=$PWD/viz/out/chrome-prof
shot(){ "$C" --headless=new --disable-gpu --hide-scrollbars --mute-audio --no-first-run --user-data-dir=$P --force-device-scale-factor=$4 \
  --window-size=$2 --virtual-time-budget=20000 --screenshot=$o/$1.png "$u/$3" >/dev/null 2>&1; ls -la $o/$1.png; }
shot replay-desktop 1440,1300 '#replay/retry-1001@96' 1
shot replay-mobile 390,2600 '#replay/retry-1014@150' 2
shot board-desktop 1440,1500 '#board' 1
shot board-mobile 390,2400 '#board' 2
shot replay-wm-desktop 1440,1300 '#replay/wm-1004@25' 1
