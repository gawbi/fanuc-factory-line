#!/usr/bin/env bash
# assets/sfx/ 의 원본 효과음을 영상에 넣을 크기와 길이로 다듬어 assets/audio/ 에 쓴다. 원본을 바꿨을 때만 다시 돌린다.
#   긴 소리는 음량(LUFS)을, 3초 안 되는 소리는 최댓값을 맞춘다(짧은 소리는 LUFS 측정이 부정확하다).
#   긴 소리의 순간 최댓값은 -9 dB에서 누른다. 불 튀는 소리 같은 뾰족한 최댓값이 남아 있으면 전체 음량을 올릴 수 없다.
set -e
cd "$(dirname "$0")"
mkdir -p assets/audio
calc() { awk "BEGIN { printf \"%.3f\", $1 }"; }
long() {  # 이름 시작(s) 길이(s) 목표LUFS
  ffmpeg -v error -y -ss "$2" -t "$3" -i assets/sfx/"$1".mp3 -af "loudnorm=I=$4:TP=-1.5:LRA=11,alimiter=limit=0.35:level=false,afade=t=in:d=0.05,afade=t=out:st=$(calc "$3 - 0.15"):d=0.15" -ar 48000 -ac 2 assets/audio/"$1".wav
}
short() {  # 이름 길이(s) 목표 최댓값(dB)
  peak=$(ffmpeg -hide_banner -t "$2" -i assets/sfx/"$1".mp3 -af volumedetect -f null - 2>&1 | awk '/max_volume/ {print $5}')
  ffmpeg -v error -y -t "$2" -i assets/sfx/"$1".mp3 -af "volume=$(calc "$3 - ($peak)")dB,afade=t=out:st=$(calc "$2 - 0.08"):d=0.08" -ar 48000 -ac 2 assets/audio/"$1".wav
}
long ambience 20 98 -32
long drone 30 18 -27
long servo 0 11 -24
long weld 0 11 -20
long mill 2 8 -23
long conveyor 0 8 -28
long fire 2 18 -22
long extinguisher 0 8 -20
long alarm 0 15 -26
long steps 0 5.5 -22
long motor 0 5 -24
long riser 4.5 5.5 -20
short door 3.6 -8
short clank 1.6 -9
short switch 0.5 -8
short impact-bass-1 2.1 -7
short whoosh-cinematic 3.0 -10
for f in assets/audio/*.wav; do echo "$(basename $f) $(ffprobe -v error -show_entries format=duration -of csv=p=0 $f)s $(ffmpeg -hide_banner -i $f -af volumedetect -f null - 2>&1 | awk '/mean_volume/ {m=$5} /max_volume/ {print "mean", m, "max", $5}')"; done
