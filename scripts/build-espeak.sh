#!/usr/bin/env bash
# Build espeak-ng (GPL-3.0) as static libraries for the host and Android arm64,
# plus a French-only data folder. Output in .models/espeak/ (gitignored):
#   <target>/libespeak-ng.a, <target>/libucd.a, espeak-ng-data/
# catsy-espeak's build.rs links from there (or from $CATSY_ESPEAK_DIR).
set -euo pipefail
cd "$(dirname "$0")/.."
V=1.52.0
SRC=.models/espeak-src
OUT=.models/espeak
mkdir -p $SRC $OUT
if [ ! -d $SRC/espeak-ng-$V ]; then
  curl -sSfL -o $SRC/espeak-ng-$V.tar.gz https://github.com/espeak-ng/espeak-ng/archive/refs/tags/$V.tar.gz
  tar xzf $SRC/espeak-ng-$V.tar.gz -C $SRC
fi
OPTS=(-DUSE_MBROLA=OFF -DUSE_LIBSONIC=OFF -DUSE_LIBPCAUDIO=OFF -DUSE_ASYNC=OFF -DUSE_KLATT=OFF
      -DUSE_SPEECHPLAYER=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON)
copy() { mkdir -p $OUT/$2; cp $1/src/libespeak-ng/libespeak-ng.a $1/src/ucd-tools/libucd.a $OUT/$2/; }

# host: also compiles the phoneme data and dictionaries
cmake -S $SRC/espeak-ng-$V -B $SRC/build-host "${OPTS[@]}" >/dev/null
cmake --build $SRC/build-host -j"$(nproc)" >/dev/null
copy $SRC/build-host "$(rustc -vV | sed -n 's/^host: //p')"

# Android arm64
NDK=${ANDROID_NDK_HOME:-$(ls -d $HOME/Android/Sdk/ndk/* | sort -V | tail -1)}
cmake -S $SRC/espeak-ng-$V -B $SRC/build-android "${OPTS[@]}" -DCOMPILE_INTONATIONS=OFF \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=28 >/dev/null
cmake --build $SRC/build-android -j"$(nproc)" --target espeak-ng >/dev/null
copy $SRC/build-android aarch64-linux-android

# French data only (~750 KB): phoneme tables, intonation, fr dictionary, language files
D=$OUT/espeak-ng-data
rm -rf $D && mkdir -p $D
cp $SRC/build-host/espeak-ng-data/{phondata,phonindex,phontab,intonations,fr_dict} $D/
cp -r $SRC/build-host/espeak-ng-data/lang $D/
echo "espeak-ng $V -> $OUT"; ls $OUT
