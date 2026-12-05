# therm_g4.sh: G4 thermal sampler (every 5 s until therm.stop exists): epoch BIG MID LITTLE TPU skin(mC) big-core-kHz
O=/data/local/tmp/lfm/therm.txt; rm -f $O /data/local/tmp/lfm/therm.stop
while [ ! -f /data/local/tmp/lfm/therm.stop ]; do
  echo "$(date +%s) $(cat /sys/class/thermal/thermal_zone0/temp) $(cat /sys/class/thermal/thermal_zone1/temp) $(cat /sys/class/thermal/thermal_zone2/temp) $(cat /sys/class/thermal/thermal_zone5/temp) $(cat /sys/class/thermal/thermal_zone8/temp) $(cat /sys/devices/system/cpu/cpufreq/policy7/scaling_cur_freq)" >> $O
  sleep 5
done
rm -f /data/local/tmp/lfm/therm.stop
