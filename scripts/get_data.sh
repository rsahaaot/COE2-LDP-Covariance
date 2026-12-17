#!/usr/bin/env bash
# Downloads the four public UCI datasets and verifies their checksums.
set -euo pipefail
cd "$(dirname "$0")/../data"
mkdir -p raw downloads
cd downloads
[ -f adult.zip ]   || curl -L -o adult.zip   https://archive.ics.uci.edu/static/public/2/adult.zip
[ -f power.zip ]   || curl -L -o power.zip   "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
[ -f covtype.zip ] || curl -L -o covtype.zip https://archive.ics.uci.edu/static/public/31/covertype.zip
[ -f miniboone.zip ] || curl -L -o miniboone.zip "https://archive.ics.uci.edu/static/public/199/miniboone+particle+identification.zip"
cd ../raw
unzip -o -q ../downloads/adult.zip adult.data adult.test
unzip -o -q ../downloads/power.zip household_power_consumption.txt
unzip -o -q ../downloads/covtype.zip covtype.data.gz
unzip -o -q ../downloads/miniboone.zip MiniBooNE_PID.txt
sha256sum -c ../SHA256SUMS
