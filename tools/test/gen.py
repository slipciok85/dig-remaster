# makes the test copies of the sources: input_test.cpp takes commands, renderer_cost.cpp says how long everything takes
import os
W='/home/claude/work/scummvm/'
s=open(W+'engines/scumm/input.cpp').read(); k="void ScummEngine_v7::processInput() {\n"; i=s.index(k)+len(k); s=s[:i]+open('/home/claude/run/test_block.inc').read()+s[i:]
s=s.replace("	if (event.type == Common::EVENT_LBUTTONDOWN || event.type == Common::EVENT_RBUTTONDOWN || event.type == Common::EVENT_KEYDOWN","	if (event.type == Common::EVENT_LBUTTONDOWN)\n		fprintf(stderr, \"CLICK at %u\\n\", _system->getMillis(true));\n	if (event.type == Common::EVENT_LBUTTONDOWN || event.type == Common::EVENT_RBUTTONDOWN || event.type == Common::EVENT_KEYDOWN",1)
i=s.index('#include "scumm/'); s=s[:i]+'#define protected public\n#include "scumm/actor.h"\n#undef protected\n#include "scumm/boxes.h"\n#include "backends/graphics/opengl/remaster_suits.h"\n#include "scumm/object.h"\n'+s[i:]
s='void filmClock(bool on); extern int g_recLeft, g_recId, g_testTalk; extern int g_testSpeed; static int g_testRelease = 0;\n'+s; open('/home/claude/run/input_test.cpp','w').write('#define FORBIDDEN_SYMBOL_ALLOW_ALL\n'+s)
s=open(W+'backends/graphics/opengl/remaster_renderer.cpp').read(); a="#define COST_BEGIN(n)\n#define COST_END(n)\n"; assert s.count(a)==1
s=s.replace('#include <thread>\n','#include <thread>\n#include <chrono>\n',1)
s=s.replace(a,'''#include <time.h>
static double cpuMs() { timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec * 1000.0 + t.tv_nsec / 1e6; }
struct CostMeter { const char *name; CostMeter(const char *t) : name(t) {} double sum = 0, most = 0, wall = 0; int n = 0; void add(double ms, double real) { static const double slow = getenv("SLOW") ? atof(getenv("SLOW")) : 1e9; if (ms > slow) fprintf(stderr, "SLOW %s %.1f real %.1f room %d\\n", name, ms, real, Remaster::g_state.room); sum += ms; if (ms > most) most = ms; if (real > wall) wall = real; if (++n == 60) { fprintf(stderr, "COST %s average %.2f most %.2f wall %.1f\\n", name, sum / n, most, wall); sum = most = wall = 0; n = 0; } } };
#define COST_BEGIN(n) static CostMeter cost_##n(#n); const auto from_##n = ::std::chrono::steady_clock::now(); const double cpu_##n = cpuMs()
#define COST_END(n) cost_##n.add(cpuMs() - cpu_##n, ::std::chrono::duration<double, ::std::milli>(::std::chrono::steady_clock::now() - from_##n).count())
''')
# PARTS of capture() and commit()
def part(name,stmt,n=1):
    global s
    assert s.count(stmt)==n,(stmt,s.count(stmt)); s=s.replace(stmt,'\tCOST_BEGIN(%s);\n%s\tCOST_END(%s);\n'%(name,stmt,name))
if os.environ.get('PARTS'):
    i=s.index('void RemasterRenderer::capture('); j=s.index('/** Does it go on beside the room?'); keep=(s[:i],s[j:]); s=s[i:j]
    part('p_pixels',s[s.index("	for (int y = 0; y < s.h; y++) {\n		const byte *src"):s.index("	s.plate = mask && s.w == s.state.frameW")])
    part('p_plate',s[s.index("	s.plate = mask && s.w == s.state.frameW"):s.index("	memset(s.armShade, 0, sizeof(s.armShade));\n	if (mask && s.state.anyUnder)")])
    part('p_scenery1',"	if (mask && !s.state.video)\n		takeScenery(s, palette, false);\n"); part('p_scenery2',"	if (mask && !s.state.video)\n		takeScenery(s, palette, true);\n")
    part('p_machines1',"	takeMachines(s, palette, false);\n"); part('p_machines2',"	takeMachines(s, palette, true);\n")
    part('p_resting',"	if (mask && !s.state.video && s.state.hd && s.state.effects)\n		restingShadow(s, palette);\n")
    part('p_sides',"	if (s.w == s.state.frameW)\n		_sides.apply(s.rgba.begin(), s.back.begin(), s.w, s.h, palette, s.state);\n")
    part('p_people',"	if (mask && s.w == s.state.frameW)\n		peopleBeside(s, palette);\n")
    part('p_place','\tkeepPlace(s);\n'+'\tputSuits(s, palette);\n'); part('p_suits','\tputSuits(s, palette);\n')
    part('p_gaps',"	closeGaps(s);\n")
    part('p_both',s[s.index("	if (s.state.hd && s.state.style != Remaster::kStyleRetro) {\n		// Two pictures"):s.index("	// The network has the scene without the new drawings")])
    part('p_things',"	if (s.plate)\n		_plate.things(s.state, s.plate, palette, s.plateGain, s.back.begin(), s.w, s.h, s.things);\n")
    part('p_want',"	wantBodies(s.state, palette);\n"); part('p_drawn',s[s.index("	for (uint i = 0; i < s.drawn.size(); i++) {\n		const RemasterArm::Layer &l"):s.index("	if (s.plate)\n		_plate.things(")]); part('p_steps',"	takeSteps(s);\n")
    s=keep[0]+s+keep[1]
s=s.replace("	_committed = g_system->getMillis(true);\n","""	_committed = g_system->getMillis(true);
	{
		static uint32 before = 0; static float lx = 0, ly = 0;
		for (int i = 0; i < _cur.state.numActors; i++)
			if (_cur.state.actors[i].id == 3) {
				const float x = _cur.state.actors[i].x + _cur.state.scrollX, y = _cur.state.actors[i].y + _cur.state.scrollY;
				if (x != lx || y != ly || _cur.state.actors[i].moving) fprintf(stderr, "MOVES at %u: %.0f %.0f after %u\\n", _committed, x, y, _committed - before);
				lx = x; ly = y;
			}
		before = _committed;
	}
""",1)
import os
if os.environ.get('LITE'): # what no ordinary place needs is not there at all: the shader is ready much sooner with software drawing
    for a,b in (('uniform float sight; ','const float sight = 0.0; '),('uniform float taint; ','const float taint = 0.0; '),('uniform vec4 mood; ','const vec4 mood = vec4(0.0); '),('uniform float crisp; ','const float crisp = 0.0; '),('uniform vec4 panel; ','const vec4 panel = vec4(0.0); '),('uniform float hdOn, fxOn, videoOn, roomSeed;','uniform float hdOn, fxOn, roomSeed;\nconst float videoOn = 0.0;'),('uniform vec2 tween; ','const vec2 tween = vec2(-1.0, 0.0); ')):
        assert s.count(a)==1,a; s=s.replace(a,b)
k9="q.steps = q.pose && s.state.smoothActors && suit.by == &_suits ? _suits.steps(*q.pose, *suit.pose) : 0;"; assert s.count(k9)==1
s=s.replace(k9,k9+"""
			if (q.pose && getenv("SHIPLOG")) {
				Common::String l_;
				for (uint z = 0; z < q.pose->parts.size(); z++) l_ += Common::String::format(" %d%s@%.1f,%.1f*%.2f", q.pose->parts[z].art, q.pose->parts[z].flip ? "f" : "", q.pose->parts[z].ax, q.pose->parts[z].ay, q.pose->parts[z].scale);
				l_ += " ->";
				for (uint z = 0; z < suit.pose->parts.size(); z++) l_ += Common::String::format(" %d%s@%.1f,%.1f*%.2f", suit.pose->parts[z].art, suit.pose->parts[z].flip ? "f" : "", suit.pose->parts[z].ax, suit.pose->parts[z].ay, suit.pose->parts[z].scale);
				fprintf(stderr, "POSE %d costume %d:%s steps %d%s%s\\n", f.id, suit.pose->costume, l_.c_str(), q.steps, q.pose->rest.empty() ? "" : " tools", suit.pose->rest.empty() ? "" : " tools");
			}
""")
k_="s.heads[i].talks ? says(d.id, now)"; assert s.count(k_)==1; s=s.replace(k_,"(s.heads[i].talks || g_testTalk == d.id) ? says(d.id, now)"); k_="namespace OpenGL {"; s=s.replace(k_,"int g_testTalk = 0;\n"+k_,1)
k_="const double real = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();"; assert s.count(k_)==1
s=s.replace(k_,"const double real = g_filmOn ? g_filmTime : std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();"); s=s.replace("int g_testTalk = 0;\n","int g_testTalk = 0; extern double g_filmTime; extern bool g_filmOn;\n",1)
k_="	_ship.at(moment - _lag, x, y);\n"; assert s.count(k_)==1
s=s.replace(k_,k_+"	if (getenv(\"SHIPLOG\")) fprintf(stderr, \"SHIPLOG %u time %u x %.2f y %.2f v %d %d at %.1f beat %.1f lag %.1f moment %.1f now %u shows %.2f %.2f\\n\", clock.tick, clock.tickDue, l.x, l.y, l.vx, l.vy, _tickAt, _beat, _lag, moment, now, x, y);\n")
k_="	const float now = (float)(fmod(moment, 3600000.0) / 1000.0);"; assert s.count(k_)==1
s=s.replace(k_,"""	if (getenv("SHIPLOG")) for (uint i = 0; i < _glides.size(); i++) if (_glides[i].id == 3) { float x_, y_, cx_, cy_; _glides[i].at(m.shows, x_, y_); _camera.at(m.shows, cx_, cy_); fprintf(stderr, "WALKLOG %u due %u moment %.1f shows %.1f lag %.1f tickat %.1f to %.1f x %.2f y %.2f cam %.2f\\n", _cur.state.tick, _cur.state.tickDue, moment, m.shows, _lag, _tickAt, _glides[i].toX, x_, y_, cx_); }
"""+k_)
if os.environ.get('GPU'): # how long the card, here the processor in its place, needs for the light and for the picture
    k_="		lamps = _lamps.render("; assert s.count(k_)==1; s=s.replace(k_,"		glFinish(); const double g0_ = gpuNow();\n"+k_); i=s.index(k_); j=s.index(";\n",i)+2; s=s[:j]+"		glFinish(); gpuTell(0, gpuNow() - g0_, _cur.state.room);\n"+s[j:]
    k_="	glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);\n\n	const bool few"; assert s.count(k_)==1; s=s.replace(k_,"	glFinish(); const double g1_ = gpuNow();\n	glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);\n	glFinish(); gpuTell(1, gpuNow() - g1_, _cur.state.room);\n\n	const bool few")
    s=s.replace("namespace OpenGL {\n","static double gpuNow() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }\nstatic void gpuTell(int w, double t, int room) { static double sum[2]; static int n[2]; sum[w] += t; if (++n[w] >= 5) { fprintf(stderr, \"GPU %s room %d %.1f\\n\", w ? \"picture\" : \"light\", room, sum[w] / n[w]); sum[w] = 0; n[w] = 0; } }\nnamespace OpenGL {\n",1)
k_="	return there;\n}\n\nbool RemasterRenderer::drawPicture("; assert s.count(k_)==1; s=s.replace(k_,"	if (getenv(\"SHIPLOG\")) fprintf(stderr, \"FILMLOG frame %d motion %d at %.2f there %d levels %.2f %.2f fade %.2f start %u ms %u covered %d\\n\", s.videoFrame, _cur.motion, at, there, _black, _gain, Remaster::g_state.fade, _fadeStart, g_system->getMillis(true), _cur.covered);\n"+k_)
open('/home/claude/run/renderer_cost.cpp','w').write(s)

# a clock that goes on by a thirtieth of a second with every picture, and a film of what is drawn
s=open(W+'backends/platform/sdl/sdl.cpp').read(); a="uint32 OSystem_SDL::getMillis(bool skipRecord) {\n"; assert s.count(a)==1
s=s.replace(a,"""int g_testSpeed = 1; static double g_speedFrom = 0, g_speedBase = 0; static int g_speedWas = 1;
static uint32 testClock() { const double t = SDL_GetTicks(); if (!g_speedFrom) { g_speedFrom = t; g_speedBase = t; } if (g_testSpeed != g_speedWas) { g_speedBase += (t - g_speedFrom) * g_speedWas; g_speedFrom = t; g_speedWas = g_testSpeed; } return (uint32)(g_speedBase + (t - g_speedFrom) * g_speedWas); }
double g_filmTime = 0; bool g_filmOn = false; int g_filmIdle = 0; long g_filmFrame = 0; double g_filmFrom = 0;
static SDL_threadID g_filmThread = 0; void filmClock(bool on) { g_filmThread = SDL_ThreadID(); g_filmOn = on; g_filmFrom = g_filmTime = SDL_GetTicks(); g_filmFrame = 0; }
"""+a+"	if (g_filmOn)\n		return (uint32)g_filmTime;\n	if (g_testSpeed != 1 || g_speedFrom) return testClock();\n")
a="void OSystem_SDL::delayMillis(uint msecs) {\n"; assert s.count(a)==1
s=s.replace(a,a+"	if (g_testSpeed > 1) { static double owed = 0; owed += (double)msecs / g_testSpeed; const int q = (int)owed; owed -= q; if (q > 0) SDL_Delay(q); return; }\n");
s=s.replace(a,a+"	if (g_filmOn && SDL_ThreadID() == g_filmThread) {\n		if (++g_filmIdle > 60)\n			g_filmTime += MIN<uint>(msecs, 5);\n		SDL_Delay(1);\n		return;\n	}\n")
open('/home/claude/run/clock_test.cpp','w').write(s)
s=open(W+'backends/graphics/openglsdl/openglsdl-graphics.cpp').read(); a="	SDL_GL_SwapWindow(_window->getSDLWindow());\n"; assert s.count(a)==1
s=s.replace(a,"""	{
		// also where no commands are read, in the menus: a file that holds the number of the film and how many pictures it has
		static bool own = false;
		if (g_recLeft <= 0) {
			if (own) { own = false; filmClock(false); }
			if (FILE *f = fopen(getenv("DIGFILM") ? getenv("DIGFILM") : "/tmp/dig-film", "r")) {
				if (fscanf(f, "%d %d", &g_recId, &g_recLeft) == 2) { filmClock(true); own = true; }
				fclose(f); remove(getenv("DIGFILM") ? getenv("DIGFILM") : "/tmp/dig-film");
			}
		}
		if (g_recLeft > 0) {
			GLint v[4]; glGetIntegerv(GL_VIEWPORT, v);
			int w = 0, h = 0; SDL_GetWindowSize(_window->getSDLWindow(), &w, &h); w &= ~1; h &= ~1;
			static FILE *pipe_ = nullptr; static Common::Array<byte> px;
			if (!pipe_) {
				Common::String c = Common::String::format("ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s %dx%d -r 30 -i - -vf vflip -c:v libx264 -preset veryfast -crf 14 -pix_fmt yuv420p /home/claude/work/film/clip_%d.mp4", w, h, g_recId);
				pipe_ = popen(c.c_str(), "w");
			}
			px.resize(w * h * 3);
			glPixelStorei(GL_PACK_ALIGNMENT, 1);
			glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.begin());
			fwrite(px.begin(), 1, px.size(), pipe_);
			if (--g_recLeft == 0) { pclose(pipe_); pipe_ = nullptr; fprintf(stderr, "FILM %d ready\\n", g_recId); }
		}
	}
"""+a+"""	if (g_filmOn) {
		if (getenv("SHIPLOG")) fprintf(stderr, "FILMCLOCK frame %ld time %.1f idle %d real %u left %d refresh %d\\n", g_filmFrame, g_filmTime, g_filmIdle, SDL_GetTicks(), g_recLeft, Remaster::g_state.refresh);
		g_filmIdle = 0;
		g_filmFrame++;
		g_filmTime = MAX(g_filmTime + 0.01, g_filmFrom + g_filmFrame * 1000.0 / 30);
	}
""")
i=s.index("void OpenGLSdlGraphicsManager::refreshScreen() {"); s=s[:i]+"extern double g_filmTime, g_filmFrom; extern bool g_filmOn; extern int g_filmIdle; extern long g_filmFrame; int g_recLeft = 0, g_recId = 0; void filmClock(bool on);\n"+s[i:]
open('/home/claude/run/swap_test.cpp','w').write('#define FORBIDDEN_SYMBOL_ALLOW_ALL\n'+s)

# the menu listens to the same commands: snap tells the page, pick N chooses a line, back goes back
s=open(W+'engines/scumm/remaster_menu.cpp').read(); k_="		while (m.open && _eventMan->pollEvent(e)) {\n			switch (e.type) {\n			case Common::EVENT_MOUSEMOVE:"; assert s.count(k_)==1,s.count(k_)
s=s.replace(k_,"""		{
			static const char *file = getenv("DIGCMD");
			if (FILE *c = file ? fopen(file, "r") : nullptr) {
				char l[256];
				while (fgets(l, sizeof(l), c)) {
					int a = 0;
					fprintf(stderr, "TEST %s", l);
					if (!strncmp(l, "snap", 4)) {
						fprintf(stderr, "PAGE {\\"screen\\":%d,\\"page\\":%d,\\"selected\\":%d,\\"heading\\":\\"%s\\",\\"body\\":[", _rmScreen, _rmPage, m.selected, m.heading.c_str());
						for (uint i = 0; i < m.body.size(); i++) { Common::String t = m.body[i]; for (uint k = 0; k < t.size(); k++) if (t[k] == '"' || t[k] == '\\\\' || t[k] == '\\n') t.setChar(' ', k); fprintf(stderr, i ? ",\\"%s\\"" : "\\"%s\\"", t.c_str()); }
						fprintf(stderr, "],\\"items\\":[");
						for (uint i = 0; i < m.items.size(); i++) { Common::String c_ = m.items[i].text; for (uint k = 0; k < c_.size(); k++) if (c_[k] == '"') c_.setChar('\\'', k); fprintf(stderr, "%s[\\"%s\\",\\"%s\\",%d,%d,%d]", i ? "," : "", c_.c_str(), m.items[i].value.c_str(), m.items[i].action, m.items[i].arg, (int)m.items[i].enabled); }
						fprintf(stderr, "]}\\n");
					}
					if (sscanf(l, "pick %d", &a) == 1 && a < (int)m.items.size()) { m.selected = a; use = true; }
					if (!strncmp(l, "back", 4)) back = true;
				}
				fclose(c); remove(file);
			}
		}
"""+k_)
open('/home/claude/run/menu_test.cpp','w').write('#define FORBIDDEN_SYMBOL_ALLOW_ALL\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n'+s)

# every line that is spoken, and whether there is a recording of it
s=open(W+'engines/scumm/string.cpp').read(); k="		_sound->talkSound(0, 0, DIGI_SND_MODE_TALKIE);\n"; assert s.count(k)==1; s='#define FORBIDDEN_SYMBOL_ALLOW_ALL\n'+s.replace(k,k+'		if (getenv("VOICELOG")) fprintf(stderr, "VOICE %s running %d actor %d room %d\\n", pointerStr.c_str(), _imuseDigital->isSoundRunning(kTalkSoundID), _actorToPrintStrFor, _currentRoom);\n'); open('/home/claude/run/string_test.cpp','w').write(s)
