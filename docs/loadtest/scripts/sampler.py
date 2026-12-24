import psutil, sys, time, json
pid=int(sys.argv[1]); out=open(sys.argv[2],"w"); root=psutil.Process(pid); cache={}
psutil.cpu_percent(None)
while True:
    try:
        procs=[root]+root.children(recursive=True)
        for k in procs:
            if k.pid not in cache: cache[k.pid]=k; k.cpu_percent(None)
        rss=cpu=0
        for k in procs:
            c=cache[k.pid]; rss+=c.memory_info().rss; cpu+=c.cpu_percent(None)
        out.write(json.dumps(dict(t=time.time(),rss_mb=rss/2**20,proc_cpu=cpu,sys_cpu=psutil.cpu_percent(None),n=len(procs)))+"\n"); out.flush()
    except psutil.NoSuchProcess: break
    time.sleep(2)
