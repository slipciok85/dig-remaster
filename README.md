<p align="center"><img src="docs/menu.webp" width="100%" alt="The animated title menu of the remaster"></p>

<h1 align="center">The Dig Remaster</h1>

<p align="center">
An unofficial fan remaster of the 1995 LucasArts adventure for Windows 11 and Linux.<br>
Modern pixel art, true widescreen, dynamic light, 60 fps, remastered sound, full gamepad support.
</p>

<p align="center">
<a href="../../raw/main/download/DigRemaster-windows.zip"><b>⬇ Windows 10 / 11</b></a> &nbsp;·&nbsp;
<a href="../../raw/main/download/DigRemaster-linux.tar.gz"><b>⬇ Linux</b></a> &nbsp;·&nbsp;
<a href="#controls">Controls</a> &nbsp;·&nbsp;
<a href="#build-it-yourself">Build it yourself</a>
</p>

> [!IMPORTANT]
> You need your own copy of the game (CD version). Neither this repository nor the downloads contain its files.

## Then and now

<img src="docs/comparison.jpg" width="100%" alt="The same place in the original and in the remaster">

<p align="center">Left: 1995. Right: the remaster.</p>

Press **F9** in the game to switch between the two at any time.

## What is new

**Picture**
- Pixel art on a grid twice as fine, in full colour and without dithering. A small neural network does this on your computer while you play. A painted look and the untouched original are there as well.
- True 16:9. Wide places show more of the scene, nothing is stretched. Made for 1080p, 1440p and 4K; 16:10 and 21:9 work too.
- Movies fill the screen, with a frame chosen for each of their 196 shots. The original 4:3 is one switch away: Options, Movie format.
- Glow, shafts of light, shadows that follow the light of the room, dust in the air.
- The camera and the characters glide at 60 fps. Hand drawn animation keeps its original timing.

**Sound**
- Real-time mastering at 48 kHz: deeper bass, clearer voices, wider stereo.

**Play**
- Gamepads: walk with the stick, the closest object is picked by itself. Plug one in at any time.
- Hold Tab to see everything you can use. Run, walk with the keyboard, skip lines, fast forward.
- Quick save, autosave, saved games with pictures, a log of everything that was said, large subtitles.

<table>
<tr><td><img src="docs/canyon.jpg" alt="Canyon"></td><td><img src="docs/crystal.jpg" alt="Crystal cave"></td></tr>
<tr><td><img src="docs/garden.jpg" alt="Garden"></td><td><img src="docs/wreck.jpg" alt="Wreck"></td></tr>
<tr><td><img src="docs/hotspots.jpg" alt="Names of everything you can use"></td><td><img src="docs/movie.jpg" alt="A movie in full widescreen"></td></tr>
<tr><td><img src="docs/pause.jpg" alt="Pause menu"></td><td><img src="docs/options.jpg" alt="Options"></td></tr>
</table>

## Play

1. Download the package for [Windows](../../raw/main/download/DigRemaster-windows.zip) or [Linux](../../raw/main/download/DigRemaster-linux.tar.gz) and unpack it into an ordinary folder, not into Program Files.
2. Put the image of your CD beside the program: `.bin`, `.iso` or `.zip`, also split (`.zip.001`, `.002`, ...).
3. Start `DigRemaster`. The first start unpacks the game, after that the image is not needed.

| | Needs |
|---|---|
| **Windows** | Windows 10 or 11, 64-bit. SmartScreen may warn, because the program is not signed: *More info*, *Run anyway*. |
| **Linux** | 64-bit, glibc 2.38 or later: Ubuntu 24.04, Mint 22, Debian 13, Fedora 39 and later. |
| **Graphics** | OpenGL 2.1. Vulkan speeds up the finer picture, otherwise the processor does the work. |

Version 1.0, tested with the USA rerelease. It has not been played from start to finish yet, so keep more than one saved game and [report](../../issues) what you find.

## Controls

| Keyboard and mouse | Gamepad (Xbox) | |
|---|---|---|
| Left / right button | **A** / **X** | Walk, use / inventory |
| WASD, arrows | Left stick, D-pad | Walk directly |
| Double click, Shift | Stick all the way, **LT** | Run |
| Mouse | Right stick | Move the cursor |
| Tab (hold) | **Y** | Show everything you can use |
| Q / E | **LB** / **RB** | Cursor to the previous / next object |
| . | **B** | Skip one line of dialogue |
| Esc | **Back** | Skip the scene, otherwise the menu |
| F (hold) | **RT** | Fast forward |
| L | **R3** | Dialogue log |
| F5 | **Start** | Menu, save, load, options |
| F6 / F7 | | Quick save / quick load |
| F1 | **L3** | All controls |

PlayStation gamepads show their own button names in the game.

## Build it yourself

```
scripts/build.sh linux
scripts/build.sh windows
```

On Ubuntu 24.04. The script fetches ScummVM 2026.4.0 and the libraries, applies `patches/` and leaves the result in `dist/`.

## Credits and rights

The Dig © 1995 LucasArts. This is a free fan project, not affiliated with or endorsed by Lucasfilm or Disney. Screenshots only show what the program does.

The code is a modified [ScummVM](https://www.scummvm.org), GPLv3 or later: without the work of its team this would not exist. Image network: [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), run by [ncnn](https://github.com/Tencent/ncnn). Title landscape: made for this project with ElevenLabs image and video generation. All licences: [THIRD_PARTY.txt](THIRD_PARTY.txt).
