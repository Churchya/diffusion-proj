#!/bin/sh
# Exact ROIs from already validated pre-encode RGB frame dumps (x,y measured from top left).
# Usage: sh extract.sh DIRECTORY_WITH_CLIP_SUBDIRS ; no model weights or GT used for generation.
set -eu
base=$1
cd "$(dirname "$0")"
extract() {
    video=$1
    frame=$2
    window=$3
    for panel in input upstream internal coherent gt; do
        ffmpeg -nostdin -v error -y -i "$base/M_00$video/f$frame-$panel.png" \
            -vf "crop=$window" -frames:v 1 -pix_fmt rgb24 -threads 1 "$video-$panel.png"
    done
}
extract 43 60 400:400:220:0
extract 58 40 320:320:95:375
extract 76 40 368:368:28:268
