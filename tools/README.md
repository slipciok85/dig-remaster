Tools that made the data files. None of them contains anything from the game; they need your own copy.

- `convert-model.py`: the image network for ncnn
- `light/`: shape of the rooms (Depth Anything V2 small, Apache-2.0), light sources, moving parts of the backgrounds, `light.dat`; `datall` has the places that are higher than the screen
- `movies/`: movement between movie frames (RIFE 4.6, MIT), `movies60.dat`
- `polish/`: Polish texts by the tag of the line, `polish.dat`
- `hints/`: the hints and the conditions they appear under; `test.py` plays through the story and looks for gaps
- `plus/`: the text of New Game+, `memory.dat`. The recordings were made with ElevenLabs and are not kept here, the finished sounds are in `data/memory.dat`
- `wide/`: what is beside the narrow rooms. `paint.py` needs whole room pictures exported from your own copy and the LaMa model, `gen.py` paints with Stable Diffusion, `pick.txt` says which version is used, `fix.py`, `redo.py`, `room9.py`, `room10b.py` and `room15.py` have the rooms that wanted handwork, `grain.py` looks for sides that are too smooth; writes `sides.dat`
- `wide/water.py`: outlines of the water in each room, height of its waves, `water.dat`
- `icons/`: pictures of things, topics, medals and the parts of the cursor, `icons.dat`. The painted sheets were made with ElevenLabs
- `heads/`: finds the heads in the costumes of your own copy, says where they look, and lays the painted ones over them, `heads.dat`. In turn: `akos`, `find`, `match`, `pose`, `proto`, `label`, `helm`, `simp`, `missview`, `extra`, `left`, `cover`, `export`. `portrait2` cuts the painted portrait sheets (base, mouths open, eyes shut; made with ElevenLabs, not kept here) into the four pictures of each portrait for `memory.dat`
- `sounds/`: cuts, levels and loops the newer sounds for `memory.dat`; `layers.py` does the same for the layers under the old effects, `creatures.py` for the animals and the spirits
- `bodies/`: the painted people of the HD style, `suits.dat`. The sheets were made with ElevenLabs and are not kept here. In turn: `people` cuts them out, `allf` collects the pictures of every costume that your own copy shows, `rematch` finds the drawings for the five costumes they walk and talk in, `auto` those for all the others, `fix` and `scenes` have what was put right by hand, `lying` and `torch` the poses for one place only, `pack2` writes the file. `troupe` gives all sheets one size and the colours of 1995. `viewpack`, `viewmix` and `viewold` show old and new side by side
- `suit/`: the same for the space suits; `portraits.py` cuts the portraits in helmets out of them
- `paint/`: four painted surfaces (rock, ground, metal, what has grown; made with ElevenLabs, not kept here) as one picture that repeats without a seam, for `icons.dat`
- `beasts/`: looks at the costumes of the creatures of your own copy; `cel.py` is the first version of how the game redraws them
- `panels/`: the painted panels beside the movies, for `icons.dat`. The four pictures were made with ElevenLabs and are not kept here
- `shuttle/`: the arm of the shuttle and the carrier, `arm.dat`. `cels` reads the pictures of both animations as your own copy shows them, `fit4` and `fit5` find the joints in each, `poses` smooths them, `pig3` turns the drawn carrier into a body seen from every side, `scene` and `bay` put all together for a look, `packarm` writes the file. The two drawings were made with ElevenLabs and are not kept here

`intro/`: the painted movies. `smush_dump.cpp` writes out what the game shows of a movie, `keys.py` puts the moments that were painted on sheets, `render.py` (`pig.py` for the lifting of the Pig) moves the paintings the way the movie moves, `pack.py` packs them as AV1 for `films.dat`. The pictures themselves are not here: they come from your own disc.
