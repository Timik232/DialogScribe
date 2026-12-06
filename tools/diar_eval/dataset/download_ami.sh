#!/bin/bash
# Download AMI Mix-Headset + individual Headset-0..3 channels for the requested meetings.
# Direct egress, no proxy. 4 parallel transfers, resume-capable (.part -> final).
set -u
cd "${DIAR_EVAL_ROOT:-$(dirname "$0")/..}"
mkdir -p ami raw/ami
B=https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus
: > raw/ami/ami_urls.txt
for M in ES2002a ES2004a IS1000a TS3003a; do
  for f in Mix-Headset Headset-0 Headset-1 Headset-2 Headset-3; do
    echo "$B/$M/audio/$M.$f.wav raw/ami/$M.$f.wav" >> raw/ami/ami_urls.txt
  done
done
dl() {
  url=$1; out=$2
  for attempt in 1 2 3; do
    if env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy \
         curl -sS --retry 2 -C - -o "$out.part" "$url"; then
      mv "$out.part" "$out"; echo "DONE $out $(stat -c %s "$out")"; return 0
    fi
    echo "RETRY($attempt) $out"; sleep 3
  done
  echo "FAIL $out"; return 1
}
export -f dl
xargs -P 4 -L 1 bash -c 'dl "$0" "$1"' < raw/ami/ami_urls.txt
echo ALL_AMI_FINISHED
ls -la raw/ami/*.wav | awk '{print $5, $9}'
