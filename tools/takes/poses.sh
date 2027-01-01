cd /home/claude/work/drawn
date > /tmp/poses.time
SOFT=1 python3 poses.py match/suits.mid /tmp/suits.new match/rm_all 33 34 50 100 105 172 178 53 58 59 60 69 70 71 72 94 124 126 164 170 171 201 203 204 212 213 214 231 262 263 305 306 307 308 309 310 312 313 57 103 47 48 73 188 215 223 68 158 137 138 20 98 67 311 45 151 52 37 261 260 77 173 174 230 104 107 114 199 189 55 44 46 229 232 99 117 102 106 153 154 155 38 127 8 1 > /tmp/scenes.log 2>&1
echo "poses $?" >> /tmp/scenes.log; date >> /tmp/poses.time
