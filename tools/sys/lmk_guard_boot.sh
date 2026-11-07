#!/system/bin/sh
# KernelSU service.d: keep Termux out of lmkd's kill range (owner request 2026-10-31). Source: Tensor_G6_runtime/tools/sys/lmk_guard.c
while [ "$(getprop sys.boot_completed)" != "1" ]; do sleep 5; done
pidof lmk_guard >/dev/null && exit 0
setsid /data/adb/lmk_guard -i 1000 -a -800 com.termux > /data/adb/lmk_guard.log 2>&1 < /dev/null &
