M=$(ls -d rife-*/rife-v4.6)
for r in $(ls -S ../dump/*.raw); do b=$(basename $r .san.raw); [ -s fl/$b.done ] || { ./flow $M $r fl/$b.fl && echo ok > fl/$b.done; }; done; echo finished > fl/ALL
