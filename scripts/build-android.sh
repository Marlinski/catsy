#!/usr/bin/env bash
# Build libcatsy_ffi.so for Android and generate the Kotlin bindings into the app.
set -euo pipefail
cd "$(dirname "$0")/.."
NDK=${ANDROID_NDK_HOME:-$(ls -d $HOME/Android/Sdk/ndk/* | sort -V | tail -1)}
TC=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin
API=28
PROFILE=${PROFILE:-release}
APP=android/app/src/main
declare -A ABI=( [aarch64-linux-android]=arm64-v8a [x86_64-linux-android]=x86_64 )
for T in "${!ABI[@]}"; do
  [[ -n "${ONLY:-}" && "$T" != ${ONLY}* ]] && continue   # ONLY=aarch64 or the full triple
  U=$(echo $T | tr a-z- A-Z_)
  export CARGO_TARGET_${U}_LINKER=$TC/${T}${API}-clang
  export CC_${T//-/_}=$TC/${T}${API}-clang
  export AR_${T//-/_}=$TC/llvm-ar
  cargo build -p catsy-ffi --lib --target $T --profile $PROFILE
  mkdir -p $APP/jniLibs/${ABI[$T]}
  cp target/$T/$PROFILE/libcatsy_ffi.so $APP/jniLibs/${ABI[$T]}/
done
cargo build -q -p catsy-ffi --lib
cargo run -q -p catsy-ffi --bin uniffi-bindgen -- generate --library target/debug/libcatsy_ffi.so --language kotlin --out-dir $APP/java --no-format
echo "built: $(ls $APP/jniLibs/*/libcatsy_ffi.so)"
