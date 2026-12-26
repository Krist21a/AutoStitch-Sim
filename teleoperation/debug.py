"""Hold-to-move bimanual keyboard controller."""
import numpy as np
from control.servo import Servo,exp
from simulation.inspect_robot import run
class Teleop:
    def __init__(self,b):
        self.b=b
        self.local=False
        self.toggle=False
        self.reset()
    def reset(self):
        self.c=Servo(self.b)
        self.vel=np.zeros((2,7))
        self.status='World | hold Shift to rotate'
        self.braking=False
    def stop(self):
        self.braking=True
    def update(self,keys,hand,speed):
        if 86 in keys and not self.toggle:
            self.local=not self.local
            self.stop()
        self.toggle=86 in keys
        rotate=340 in keys or 344 in keys
        q=self.b.observe()
        goals=[]
        grip=q[:,10].copy()
        active=[]
        def axis(a,b):return int(ord(a) in keys)-int(ord(b) in keys)
        for k,c in enumerate(self.c.chains):
            t,_,_,_,_,u=c.state(q[k])
            cmd=np.zeros(7)
            if hand in (k,2) and not self.braking:
                mapping='DAWSEQGBTY' if hand!=2 or not k else 'LJIKOU P;NM'.replace(' ','')
                x,y,z,g,insert=[axis(*mapping[i:i+2]) for i in range(0,10,2)]
                d=np.array([x,y,z],float)
                d/=max(1,np.linalg.norm(d))
                if self.local:d=t[:3,:3]@d
                if rotate:cmd[3:6]=d*.055
                else:cmd[:3]=d*.003
                cmd[:3]+=insert*u*.003
                cmd[6]=g*.12
                cmd*=speed
            self.vel[k]+=np.clip(cmd-self.vel[k],-np.array([.00015]*3+[.002]*3+[.005]),np.array([.00015]*3+[.002]*3+[.005]))
            v=self.vel[k]
            t[:3,3]+=v[:3]*.01
            t[:3,:3]=exp(v[3:6]*.01)@t[:3,:3]
            goals.append(t)
            grip[k]=np.clip(grip[k]+v[6]*.01,0,.6)
            active.append(bool(np.any(v) or np.max(abs(self.c.prev.reshape(2,11)[k]))>1.e-5))
        if self.braking and not np.any(self.vel):self.braking=False
        self.targets=goals
        try:
            if any(active):
                dq=self.c.solve(goals,grip,active)
                self.c.apply(dq)
            else:
                self.b.d.time+=.01
                self.b.d.qvel[:]=0
                self.c.prev[:]=0
            d,pair=self.b.distance()
            self.status=('Tool' if self.local else 'World')+(' rotate' if rotate else ' translate')+f'  gap {d*1000:.2f}mm'
            if d<.0015:return 'Proximity '+pair
            return ''
        except ValueError as e:
            self.stop()
            self.vel[:]=0
            return 'Rejected: '+str(e)
if __name__=='__main__':run(Teleop)
