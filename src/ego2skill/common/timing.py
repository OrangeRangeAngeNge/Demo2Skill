"""Wall-clock event accounting; nested agent/tool durations are not additive."""
import json
import threading
import time
from pathlib import Path


class Timings:
    def __init__(self, root):
        self.path=Path(root)/'timings.json';self.lock=threading.RLock()
        self.events=json.loads(self.path.read_text()).get('events',[]) if self.path.exists() else []

    def save(self):
        totals={}
        for e in self.events:
            if 'elapsed_s' in e:totals[e['stage']]=totals.get(e['stage'],0.)+e['elapsed_s']
        value=dict(totals_s=totals,events=self.events,
                   accounting='Wall times. *_grasp_optimization includes nested compilation, simulation and rendering waits; do not sum it with tool totals. Reused reconstruction is reported separately by the run supervisor.')
        tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(self.path)

    def call(self, stage, fn, *args, **kwargs):
        started=time.perf_counter();event=dict(stage=stage,started_unix_s=time.time(),status='running')
        with self.lock:self.events.append(event);self.save()
        try:
            value=fn(*args,**kwargs);event['status']='completed';return value
        except BaseException as exc:
            event.update(status='failed',error=type(exc).__name__+': '+str(exc));raise
        finally:
            with self.lock:
                event.update(elapsed_s=time.perf_counter()-started,ended_unix_s=time.time());self.save()
