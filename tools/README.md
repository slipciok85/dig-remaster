Tools that made the data files. None of them contains anything from the game; they need your own copy.

- `convert-model.py`: the image network for ncnn
- `light/`: shape of the rooms (Depth Anything V2 small, Apache-2.0), light sources, moving parts of the backgrounds, `light.dat`
- `movies/`: movement between movie frames (RIFE 4.6, MIT), `movies60.dat`
- `polish/`: Polish texts by the tag of the line, `polish.dat`
- `hints/`: the hints and the conditions they appear under; `test.py` plays through the story and looks for gaps
- `plus/`: the text of New Game+, `memory.dat`. The recordings were made with ElevenLabs and are not kept here, the finished sounds are in `data/memory.dat`
- `wide/`: what is beside the narrow rooms. `paint.py` needs whole room pictures exported from your own copy and the LaMa model, `gen.py` paints with Stable Diffusion, `pick.txt` says which version is used, `fix.py` has the rooms that wanted handwork; writes `sides.dat`
- `wide/water.py`: outlines of the water in each room, height of its waves, `water.dat`
- `icons/`: pictures of things, topics, medals and the parts of the cursor, `icons.dat`. The painted sheets were made with ElevenLabs
- `heads/`: finds the heads in the costumes of your own copy, says where they look, and lays the painted ones over them, `heads.dat`. In turn: `akos`, `find`, `match`, `pose`, `proto`, `label`, `helm`, `simp`, `missview`, `extra`, `left`, `cover`, `export`. `portrait2` cuts the painted portrait sheets (base, mouths open, eyes shut; made with ElevenLabs, not kept here) into the four pictures of each portrait for `memory.dat`
- `sounds/`: cuts, levels and loops the newer sounds for `memory.dat`; `layers.py` does the same for the layers under the old effects
- `bodies/`: the painted people of the HD style, `suits.dat`. The sheets were made with ElevenLabs and are not kept here. In turn: `people` cuts them out, `allf` collects the pictures of every costume that your own copy shows, `auto` finds the drawing that fits each of them, `lying` has the poses for one place only, `pack2` writes the file; `viewpack` shows old and new side by side
- `suit/`: the same for the space suits
