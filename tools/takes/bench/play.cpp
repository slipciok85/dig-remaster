// plays the animations of the game with the people that were drawn for it, as RemasterRenderer does: play data out.rgb W H ox oy fine < script
// script: "A frames-before frames-after" begins one;  "P ms n" then n lines "art ax ay scale flip cut w h";  "." ends it. Everything at 60 pictures a second, every k-th is written
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <vector>
#include <string>
#define FORBIDDEN_SYMBOL_ALLOW_ALL
#include "backends/graphics/opengl/remaster_crew.h"
#include "common/archive.h"
#include "common/stream.h"
#include "common/system.h"
using namespace OpenGL;
struct Disk : public Common::SeekableReadStream { FILE *f; bool bad = false; Disk(FILE *q) : f(q) {} ~Disk() { fclose(f); } bool err() const override { return bad; } bool eos() const override { return bad; } uint32 read(void *p, uint32 n) override { const uint32 r = fread(p, 1, n, f); if (r != n) bad = true; return r; } int64 pos() const override { return ftello(f); } int64 size() const override { const int64 p = ftello(f); fseeko(f, 0, SEEK_END); const int64 s = ftello(f); fseeko(f, p, SEEK_SET); return s; } bool seek(int64 o, int w) override { return fseeko(f, o, w) == 0; } };
struct Folder : public Common::Archive { std::string dir; std::string at(const Common::Path &p) const { return dir + "/" + p.toString('/').c_str(); } bool hasFile(const Common::Path &p) const override { FILE *f = fopen(at(p).c_str(), "rb"); if (f) fclose(f); return f != nullptr; } int listMembers(Common::ArchiveMemberList &) const override { return 0; } const Common::ArchiveMemberPtr getMember(const Common::Path &) const override { return Common::ArchiveMemberPtr(); } Common::SeekableReadStream *createReadStreamForMember(const Common::Path &p) const override { FILE *f = fopen(at(p).c_str(), "rb"); return f ? new Disk(f) : nullptr; } };
struct Step { double ms; RemasterSuits::Pose *pose; };
int main(int c, char **v) {
	{ Folder *q = new Folder; q->dir = v[1]; SearchMan.add("data", q); }
	const int W = atoi(v[3]), H = atoi(v[4]), every = atoi(v[8]);
	const float ox = atof(v[5]), oy = atof(v[6]), fine = atof(v[7]), size = 8 * fine;
	FILE *o = fopen(v[2], "wb");
	RemasterCrew crew;
	if (!crew.open()) { fprintf(stderr, "no takes\n"); return 1; }
	std::vector<Step> all;
	char line[200];
	std::vector<uint8_t> img(W * H * 3);
	double clock = 1000;
	int id = 0, late = 0, count = 0;
	double used = 0;
	while (fgets(line, sizeof(line), stdin)) {
		if (line[0] == 'A') { for (Step &s : all) delete s.pose; all.clear(); id++; }
		else if (line[0] == 'P') {
			Step s; int n; sscanf(line + 1, "%lf %d", &s.ms, &n); s.pose = new RemasterSuits::Pose(); s.pose->costume = 20; s.pose->kind = 2; s.pose->key = (uint32)(size_t)s.pose;
			for (int i = 0; i < n; i++) { RemasterSuits::Pose::Part p; if (!fgets(line, sizeof(line), stdin)) break; sscanf(line, "%d %f %f %f %d %d %d %d", &p.art, &p.ax, &p.ay, &p.scale, &p.flip, &p.cut, &p.w, &p.h); s.pose->parts.push_back(p); }
			all.push_back(s);
		} else if (line[0] == '.') {
			RemasterCrew::Member &m = crew.member(id, 1);
			int shown = 0; double at = 0; size_t i = 0; double until = all.empty() ? 0 : all[0].ms, whole = 0; for (Step &s : all) whole += s.ms;
			m.bodies.resize(4);
			clock += 5000;
			for (int f = 0; at < whole - 1e-3; f++, at = f * 1000 / 60.0) {
				while (at >= until - 1e-3 && i + 1 < all.size()) until += all[++i].ms;
				const RemasterSuits::Pose *pose = all[i].pose;
				Common::Array<RemasterCrew::Role> roles; Common::Array<int> left;
				crew.cast(*pose, roles, left);
				const bool shows = f % every == 0;
				if (shows) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { uint8_t *q = &img[(y * W + x) * 3]; const bool odd = ((int)floorf((x - ox) / size / 8) + (int)floorf((y - oy) / size / 3)) & 1; q[0] = odd ? 96 : 90; q[1] = odd ? 104 : 98; q[2] = odd ? 96 : 90; }
				for (uint r = 0; r < roles.size() && r < 4; r++) {
					RemasterCrew::Body &b = m.bodies[r];
					if (b.person != roles[r].person) { b = RemasterCrew::Body(); b.person = roles[r].person; }
					RemasterWalker::Want w; w.now = clock + at; w.x = w.goX = 100; w.y = w.goY = 100; w.sx = w.sy = 1; w.goes = false; w.runs = false; w.talks = false; w.quiet = true; w.facing = 0;
					crew.move(b, &roles[r], pose, w);
					if (!shows) continue;
					RemasterTakes::View V; crew.look(b, V); V.fine = fine * roles[r].each * roles[r].grows * 8;
					const float X = ox + (b.x - 100) * size, Y = oy + (b.y - 100) * size; V.x = X - floorf(X); V.y = Y - floorf(Y);
					auto t0 = std::chrono::steady_clock::now(); if (!crew.takes().draw(V, b.picture, true)) late++; used += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); count++;
					const RemasterTakes::Picture &p = b.picture; b.drawn = true;
					if (roles[r].covered) { b.rim = roles[r].covered; b.rimFlip = pose->parts[roles[r].part].flip != 0; b.paintingW = roles[r].w; RemasterCrew::hide(b, p.x - (X - floorf(X)) + (ox + roles[r].x * size - X) + (X - floorf(X)), p.y + (oy + roles[r].y * size - Y), roles[r].each * size, roles[r].each * size); }
					const int l = (int)floorf(X - p.x + .5f), t = (int)floorf(Y - p.y + .5f);
					for (int y = 0; y < p.h; y++) for (int x = 0; x < p.w; x++) { const int a = l + x, d = t + y; if (a < 0 || d < 0 || a >= W || d >= H) continue; const uint8_t *s = &p.px[(y * p.w + x) * 4]; uint8_t *q = &img[(d * W + a) * 3]; for (int z = 0; z < 3; z++) q[z] = (uint8_t)std::min(255, s[z] + q[z] * (255 - s[3]) / 255); }
					printf("%d %.0f %d person %d %s take %d n %d%s spin %.0f x %.2f y %.2f%s left %d\n", id, at, (int)i, b.person, b.acts ? "acts" : b.waits ? "waits" : "walks", V.take ? V.take->id : -1, V.number, V.mirrored ? "m" : "", V.spin, b.x - 100, b.y - 100, b.actor.jumped && b.acts ? " JUMP" : "", (int)left.size());
				}
				if (shows) { fwrite(img.data(), 1, img.size(), o); shown++; }
			}
			printf("END %d %d\n", id, shown);
		}
	}
	fclose(o);
	fprintf(stderr, "%d pictures, %.2f ms each, %d late\n", count, used / MAX(1, count), late);
	fflush(stdout);
	_Exit(0);
}
