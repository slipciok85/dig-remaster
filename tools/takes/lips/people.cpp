// Draws people with the module of the game. Usage: people DATA_DIR < list > out: each line "take number mouth lids mirrored fine", each answer: w h x y and RGBA
#define FORBIDDEN_SYMBOL_ALLOW_ALL
#include <SDL.h>
#include <stdio.h>
#include <stdint.h>
#include <unistd.h>
#include <chrono>
#include "backends/platform/sdl/posix/posix.h"
#include "backends/graphics/opengl/remaster_takes.h"
#include "common/archive.h"
#include "common/fs.h"
class HarnessSystem : public OSystem_POSIX {
public:
	uint32 getMillis(bool) override { return SDL_GetTicks(); }
};

int main(int argc, char **argv) {
	SDL_Init(0);
	g_system = new HarnessSystem();
	g_system->init();
	SearchMan.addDirectory("data", Common::FSNode(Common::Path(argv[1])), 0, 1);
	static OpenGL::RemasterTakes T;
	if (!T.open()) { fprintf(stderr, "no films\n"); return 1; }
	int id, n, mouth, lids, mirrored; float fine; double ms = 0; int count = 0;
	const OpenGL::RemasterTakes::Take *first = T.find(0, 0, 0);
	const OpenGL::RemasterTakes::Take *all = first - first->id;
	while (scanf("%d %d %d %d %d %f", &id, &n, &mouth, &lids, &mirrored, &fine) == 6) {
		OpenGL::RemasterTakes::View v;
		v.take = all + id; v.number = n; v.mouth = mouth; v.lids = lids; v.mirrored = mirrored; v.fine = fine;
		OpenGL::RemasterTakes::Picture p;
		for (int k = 0; k < 400 && !T.has(v); k++) SDL_Delay(3);
		const auto t = std::chrono::steady_clock::now();
		const bool ok = T.draw(v, p, true);
		ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); count++;
		float h[4] = { ok ? (float)p.w : 0, ok ? (float)p.h : 0, p.x, p.y };
		fwrite(h, 4, 4, stdout);
		if (ok) fwrite(p.px.data(), 1, p.px.size(), stdout);
		fflush(stdout);
	}
	fprintf(stderr, "%d drawn, %.2f ms each\n", count, ms / (count ? count : 1));
	fflush(stdout);
	_exit(0);
}
