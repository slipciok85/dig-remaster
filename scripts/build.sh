#!/bin/bash
# Builds The Dig Remaster. Usage: scripts/build.sh linux|windows   (on Ubuntu 24.04 or later)
# Packages: build-essential cmake ninja-build meson git nasm pkg-config; for windows also g++-mingw-w64-x86-64-posix;
# for linux also the usual SDL2 build dependencies (X11, Wayland, PulseAudio, PipeWire, ALSA, udev headers).
set -e
T=${1:?linux or windows}; ROOT=$(cd "$(dirname "$0")/.." && pwd); W=$ROOT/build; P=$W/dep-$T; mkdir -p "$W" "$P/bin" "$P/lib" "$P/include"; cd "$W"
get() { [ -d "$1" ] || git clone -q --depth 1 -b "$2" "$3" "$1"; }
get scummvm v2026.4.0 https://github.com/scummvm/scummvm.git
get ncnn 20261020 https://github.com/Tencent/ncnn.git; (cd ncnn && git submodule update --init --depth 1 glslang)
get zlib v1.3.1 https://github.com/madler/zlib.git
get libpng v1.6.44 https://github.com/pnggroup/libpng.git
get freetype VER-2-13-3 https://github.com/freetype/freetype.git
get SDL release-2.30.9 https://github.com/libsdl-org/SDL.git
get ogg v1.3.5 https://github.com/xiph/ogg.git
get vorbis v1.3.7 https://github.com/xiph/vorbis.git
get dav1d 1.5.1 https://github.com/videolan/dav1d.git
[ -e scummvm/graphics/remaster.h ] || git -C scummvm apply "$ROOT/patches/scummvm-2026.4.0-dig-remaster.patch"
X="-GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$P -DCMAKE_PREFIX_PATH=$P -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_POSITION_INDEPENDENT_CODE=ON"
if [ $T = windows ]; then H=x86_64-w64-mingw32
  X="$X -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=x86_64 -DCMAKE_C_COMPILER=$H-gcc-posix -DCMAKE_CXX_COMPILER=$H-g++-posix -DCMAKE_RC_COMPILER=$H-windres -DCMAKE_FIND_ROOT_PATH=$P"
  export CC=$H-gcc-posix CXX=$H-g++-posix; HOST=--host=$H
fi
inst() { local s=$1; shift; cmake -S "$s" -B "b-$T/$s" $X "$@" >/dev/null; ninja -C "b-$T/$s" install >/dev/null; }
inst zlib
if [ $T = windows ]; then cp "$P/lib/libzlibstatic.a" "$P/lib/libz.a"; rm -f "$P/lib/libzlib.dll.a"; else rm -f "$P"/lib/libz.so*; fi
inst libpng -DPNG_SHARED=OFF -DPNG_TESTS=OFF -DPNG_TOOLS=OFF -DZLIB_INCLUDE_DIR=$P/include -DZLIB_LIBRARY=$P/lib/libz.a
inst freetype -DFT_DISABLE_HARFBUZZ=ON -DFT_DISABLE_BROTLI=ON -DFT_DISABLE_BZIP2=ON -DFT_DISABLE_PNG=ON -DFT_DISABLE_ZLIB=ON
inst SDL -DSDL_SHARED=OFF -DSDL_STATIC=ON -DSDL_TEST=OFF
inst ogg -DBUILD_TESTING=OFF -DINSTALL_DOCS=OFF
inst vorbis -DOGG_INCLUDE_DIR=$P/include -DOGG_LIBRARY=$P/lib/libogg.a
# the player of the painted movies
[ $T = windows ] && CROSS="--cross-file dav1d/package/crossfiles/x86_64-w64-mingw32.meson"
[ -d "b-$T/dav1d" ] || env -u CC -u CXX meson setup "b-$T/dav1d" dav1d $CROSS --prefix "$P" --libdir lib --buildtype release --default-library static -Dbitdepths=8 -Denable_tools=false -Denable_tests=false >/dev/null
ninja -C "b-$T/dav1d" install >/dev/null
# only the ncnn layers that the network needs
KEEP=" input split convolution prelu pixelshuffle interp binaryop packing cast padding flatten innerproduct crop concat quantize dequantize requantize convert unaryop reshape permute relu eltwise "
OFF=""; for f in ncnn/src/layer/*.cpp; do n=$(basename $f .cpp); case "$KEEP" in *" $n "*) ;; *) OFF="$OFF -DWITH_LAYER_$n=OFF";; esac; done
inst ncnn -DNCNN_VULKAN=ON -DNCNN_SIMPLEVK=ON -DNCNN_SYSTEM_GLSLANG=OFF -DNCNN_OPENMP=OFF -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_BENCHMARK=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_INT8=OFF -DNCNN_BF16=OFF -DNCNN_AVXNECONVERT=OFF -DNCNN_AVXVNNI=OFF -DNCNN_AVXVNNIINT8=OFF -DNCNN_AVXVNNIINT16=OFF -DNCNN_AVX512BF16=OFF -DNCNN_AVX512FP16=OFF -DNCNN_AVX512VNNI=OFF -DNCNN_XOP=OFF $OFF
printf '#!/bin/sh\nfor a in "$@"; do case $a in --cflags) echo "-I%s/include/freetype2";; --libs) echo "-L%s/lib -lfreetype";; --version) echo 2.13.3;; --prefix) echo %s;; esac; done\n' "$P" "$P" "$P" > "$P/bin/freetype-config"; chmod +x "$P/bin/freetype-config"
mkdir -p "b-$T/scummvm"; cd "b-$T/scummvm"; export PATH=$P/bin:$PATH PKG_CONFIG_LIBDIR=$P/lib/pkgconfig
"$W/scummvm/configure" $HOST --disable-all-engines --enable-engine=scumm-7-8 --enable-release --disable-debug --with-sdl-prefix=$P/bin --with-zlib-prefix=$P --with-png-prefix=$P --with-freetype2-prefix=$P --enable-vorbis --with-ogg-prefix=$P --with-vorbis-prefix=$P --disable-fluidsynth --disable-mt32emu --disable-lua --disable-nuked-opl --disable-eventrecorder --disable-updates --disable-cloud --disable-libcurl --disable-sdlnet --disable-tts --disable-hq-scalers --disable-discord --disable-imgui --disable-alsa --disable-seq-midi --disable-timidity --disable-sndio --disable-gtk $([ $T = windows ] && echo --enable-static --disable-windows-console)
cat >> config.mk <<X
INCLUDES += -I$P/include
LIBS += -L$P/lib -ldav1d -lncnn -lglslang -lMachineIndependent -lGenericCodeGen -lOSDependent -lSPIRV -lglslang-default-resource-limits $([ $T = windows ] && echo -lcomdlg32 -lwinpthread)
LDFLAGS += $([ $T = windows ] && echo -static) -static-libgcc -static-libstdc++
ASFLAGS += -Wa,-I$W/scummvm
X
make -j$(nproc)
O=$ROOT/dist/DigRemaster-$T; mkdir -p "$O/data"; S=$W/scummvm
if [ $T = windows ]; then $H-strip -o "$O/DigRemaster.exe" scummvm.exe; else strip -o "$O/DigRemaster" scummvm; fi
cp $S/gui/themes/{scummremastered.zip,gui-icons.dat} $S/dists/engine-data/fonts.dat "$O/data/"
# The painted places, creatures, menus and tables (.dat) that were made for this project: out of the newest release, they are too big for
# the repository. Whoever has a package already names its data folder: DATA=/path/to/DigRemaster-linux/data scripts/build.sh linux
if [ -z "$DATA" ]; then
  R=https://github.com/slipciok85/dig-remaster/releases/latest/download
  for n in data-1 data-2 linux; do  # the program's package last: what it holds is newer
    Z=$W/$n.zip; [ -e "$Z" ] || curl -fL -o "$Z" "$R/DigRemaster-$n.zip"
    unzip -qoj "$Z" '*/data/*' -d "$W/release-data"
  done; DATA=$W/release-data
fi
for f in "$DATA"/*.dat "$DATA"/dig-*; do [ "$(basename "$f")" = fonts.dat ] || cp "$f" "$O/data/"; done
echo "Done: $O"
