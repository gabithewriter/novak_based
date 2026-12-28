#!/bin/sh
# figuras -> trilha -> video final
set -e
mkdir -p build
[ -f build/sculpt ] || gcc -O3 -march=native -ffast-math -fopenmp sculpt.c -o build/sculpt -lm
[ -f build/skull.npy ] || python3 sprites.py
[ -f build/trilha.wav ] || python3 audio.py
python3 edit.py seg 0 450 build/a.mp4 & P=$!
python3 edit.py seg 450 900 build/b.mp4; wait $P
printf "file a.mp4\nfile b.mp4\n" > build/l.txt
ffmpeg -v error -y -f concat -i build/l.txt -i build/trilha.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -movflags +faststart yamnaya_rascunho.mp4
