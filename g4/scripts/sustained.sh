#!/data/data/com.termux/files/usr/bin/bash
# sustained.sh <tag> [n_tokens=2000] : one long streamed generation against the G4 server (127.0.0.1:18100 via adb forward),
# tok/s per 100-token window + G4 thermals (BIG/MID/LITTLE/TPU/skin, big-core freq) every 5 s.
# Output: sus_<tag>.txt (summary) + sus_<tag>.json (token timestamps + thermal samples, for plotting).
TAG=${1:?tag}; N=${2:-2000}; G4=${G4:?set G4 to the adb serial of the Pixel 9}; OUT=sus_$TAG.txt
adb -s $G4 forward tcp:18100 tcp:8100 >/dev/null
adb -s $G4 push therm_g4.sh /data/local/tmp/therm_g4.sh >/dev/null 2>&1
# detached sampler: setsid + no inherited stdio, or adb shell waits for it (that hung the first runs)
timeout 15 adb -s $G4 shell "setsid sh /data/local/tmp/therm_g4.sh < /dev/null > /dev/null 2>&1 &" || { echo "sampler start failed"; exit 1; }
python3 - "$N" "$TAG" > $OUT <<'PY'
import sys, json, time, urllib.request
N = int(sys.argv[1]); tag = sys.argv[2]
body = {"messages": [{"role": "user", "content": "Write a long, detailed history of the printing press, chapter by chapter."}],
        "max_tokens": N, "stream": True, "ignore_eos": True}
req = urllib.request.Request("http://127.0.0.1:18100/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
t0 = time.time(); stamps = []; text = []
with urllib.request.urlopen(req, timeout=3600) as r:
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]": continue
        d = json.loads(line[5:]); ch = (d.get("choices") or [{}])[0].get("delta", {})
        piece = (ch.get("content") or "") + (ch.get("reasoning_content") or "")
        if piece: stamps.append(time.time()); text.append(piece)
print(f"tokens(chunks) {len(stamps)}  first-token {stamps[0]-t0:.2f} s  total {stamps[-1]-t0:.1f} s")
W = 100
for i in range(0, len(stamps) - W, W):
    print(f"  tok {i:5d}-{i+W:5d}: {W/(stamps[i+W]-stamps[i]):6.2f} tok/s  (t={stamps[i]-t0:6.1f} s)")
n = len(stamps); print(f"overall decode {(n-1)/(stamps[-1]-stamps[0]):.2f} tok/s")
print("tail:", "".join(text)[-300:].replace("\n", " "))
json.dump({"tag": tag, "t0": t0, "stamps": stamps}, open(f"sus_{tag}.json", "w"))
PY
adb -s $G4 shell 'touch /data/local/tmp/lfm/therm.stop'; sleep 6
echo "== thermals (s, BIG, MID, LITTLE, TPU, skin(quiet_therm) °C, big-core MHz)" >> $OUT
adb -s $G4 shell 'cat /data/local/tmp/lfm/therm.txt' > sus_${TAG}_therm.txt
awk 'NR==1{t0=$1} {printf "  %4d s  BIG %.1f  MID %.1f  LITTLE %.1f  TPU %.1f  skin %.1f  %4d MHz\n", $1-t0, $2/1000, $3/1000, $4/1000, $5/1000, $6/1000, $7/1000}' sus_${TAG}_therm.txt >> $OUT
cat $OUT
