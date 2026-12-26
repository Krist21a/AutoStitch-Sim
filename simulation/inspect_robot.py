import glfw,time,argparse
from .views import *

def run(control=None):
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='configs/bench.yaml')
    p.add_argument('--seconds',type=float,default=0)
    p.add_argument('--size',type=int,default=1440)
    args=p.parse_args()
    b=Backend(args.config)
    ctrl=control(b) if control else None
    if not glfw.init():raise RuntimeError("GLFW initialization failed")
    w=glfw.create_window(args.size,args.size*9//16,'AutoStitch | offline simulation',None,None)
    if not w:raise RuntimeError('Cannot open OpenGL window')
    glfw.make_context_current(w)
    glfw.swap_interval(0)
    m=b.m
    scene=mj.MjvScene(m,maxgeom=3000)
    context=mj.MjrContext(m,mj.mjtFontScale.mjFONTSCALE_150)
    opt=options()
    cams=[camera(b,i) for i in range(7)]
    view=4 if ctrl else 0
    hand=axis=shell=0
    keys=set()
    pause=False
    hud=True
    speed=1
    msg=''
    def stop(*args):
        keys.clear()
        if ctrl:ctrl.stop()
    def key(win,k,scan,action,mods):
        nonlocal view,hand,axis,pause,shell,hud,speed,msg
        if action==glfw.RELEASE:
            keys.discard(k)
            return
        if action!=glfw.PRESS:return
        if k==glfw.KEY_ESCAPE:glfw.set_window_should_close(win,True)
        elif k in (49,50,51):
            hand=min(k-49,2 if ctrl else 1)
            stop()
        elif k==glfw.KEY_TAB:
            axis=(axis+1)%15
            stop()
        elif k==32:
            pause=not pause
            stop()
        elif k==82:
            stop()
            b.reset()
            if ctrl:ctrl.reset()
            msg=''
        elif k==72:
            shell=(shell+1)%3
            for s in 'LR':
                for part in ('shell_left','shell_right'):m.geom(s+part).rgba[3]=[1,.23,0][shell]
        elif glfw.KEY_F1<=k<=glfw.KEY_F5:view=k-glfw.KEY_F1
        elif k==glfw.KEY_F6:
            opt.frame=0 if opt.frame else mj.mjtFrame.mjFRAME_BODY
            opt.sitegroup[4]=int(bool(opt.frame))
        elif k==glfw.KEY_F7:view=5+min(hand,1)
        elif k==67:opt.geomgroup[3]^=1
        elif k==glfw.KEY_F8:hud=not hud
        elif k==glfw.KEY_F9:speed=3-speed
        elif not pause:keys.add(k)
    last=[0,0]
    def cursor(win,x,y):
        dx,dy=x-last[0],y-last[1]
        last[:]=[x,y]
        for button,action in [(0,mj.mjtMouse.mjMOUSE_ROTATE_V),(1,mj.mjtMouse.mjMOUSE_MOVE_V)]:
            if glfw.get_mouse_button(w,button):mj.mjv_moveCamera(m,action,dx/800,dy/800,scene,cams[view])
    glfw.set_cursor_pos_callback(w,cursor)
    glfw.set_scroll_callback(w,lambda w,x,y:mj.mjv_moveCamera(m,mj.mjtMouse.mjMOUSE_ZOOM,0,-.05*y,scene,cams[view]))
    glfw.set_key_callback(w,key)
    glfw.set_window_focus_callback(w,stop)
    start=tick=time.monotonic()
    frames=0
    try:
        while not glfw.window_should_close(w):
            glfw.poll_events()
            now=time.monotonic()
            if args.seconds and now-start>=args.seconds:break
            if now-tick>.1:
                stop()
                tick=now
                msg='Frame delay - input cleared'
            while tick<=now:
                tick+=.01
                if pause:continue
                if ctrl:
                    msg=ctrl.update(keys,hand,speed)
                    continue
                sign=int(262 in keys)-int(263 in keys)
                dq=np.zeros((2,11))
                if axis<11:dq[hand,axis]=sign*speed*(.009 if axis==6 else .19)
                else:b.d.qpos[b.disks[hand,axis-11]]+=.005*sign*speed
                dq[hand,10]+=.2*(int(71 in keys)-int(66 in keys))
                for _ in range(5):
                    msg=b.step(dq)
                    if msg:break
            width,height=glfw.get_framebuffer_size(w)
            rect=mj.MjrRect(0,0,width,height)
            mj.mjv_updateScene(m,b.d,opt,None,cams[view],mj.mjtCatBit.mjCAT_ALL,scene)
            mj.mjr_render(rect,scene,context)
            if hud or msg:
                val=b.observe()[min(1,hand),axis] if axis<11 else b.d.qpos[b.disks[hand,axis-11]]
                name=['UR1','UR2','UR3','UR4','UR5','UR6','Insertion','Roll','Pitch','Yaw','Grip','Disk1','Disk2','Disk3','Disk4'][axis]
                state=['Left UR5','Right UR5e','Both'][hand]
                status=ctrl.status if ctrl else f'{name} {val:.4f} '+('m' if axis==6 else 'rad')
                line=f'{state}   {status}   x{speed}   provisional   '+('PAUSED' if pause else '')+'  '+msg
                mj.mjr_overlay(0,mj.mjtGridPos.mjGRID_BOTTOMLEFT,rect,line,'',context)
            glfw.swap_buffers(w)
            frames+=1
    finally:
        print('frames',frames,'elapsed',time.monotonic()-start,'status',msg,'q',b.observe())
        context.free()
        glfw.destroy_window(w)
        glfw.terminate()
if __name__=='__main__':run()
