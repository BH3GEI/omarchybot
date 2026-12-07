#!/bin/bash
until [ -f evalsuite/out/conf.done ]; do sleep 60; done
diag/conf_wm.sh
