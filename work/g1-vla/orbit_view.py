"""Independent living-room view. All GL calls run on the rendering thread."""
import math
import threading
from concurrent.futures import Future


class OrbitView:
    def __init__(self, pose, setup, draw):
        self.changed = threading.Condition()
        self.pose = tuple(pose)
        self.heading_relative = False
        self.floor_texture = True
        self.heading_time = None
        self.heading = 0.
        self.snapshot = None
        self.revision = self.sequence = self.epoch = 0
        self.frame = None
        self.failure = None
        ready = Future()
        threading.Thread(target=self.run, args=(setup,draw,ready), name='orbit-render',daemon=True).start()
        ready.result()

    def orbit(self, pose, *, heading_relative=False):
        with self.changed:
            pose = tuple(pose)
            if pose != self.pose or heading_relative != self.heading_relative:
                self.heading_relative = heading_relative
                self.pose = pose
                self.revision += 1
                self.changed.notify_all()

    def reset(self, pose):
        with self.changed:
            self.epoch += 1
            self.heading_relative = False
            self.heading_time = None
            self.pose = tuple(pose)
            self.snapshot = self.frame = None
            self.changed.notify_all()

    def set_floor_texture(self, enabled):
        with self.changed:
            if self.floor_texture != enabled:
                self.floor_texture = enabled
                self.revision += 1
                self.changed.notify_all()

    def update(self, qpos, estimates, images, sim_time):
        with self.changed:
            if self.failure:raise RuntimeError('Orbit renderer failed') from self.failure
            w,x,y,z = qpos[3:7]
            yaw = math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            if self.heading_time is None:
                self.heading = yaw
            else:
                delta = math.remainder(yaw-self.heading,2*math.pi)
                self.heading += -math.expm1(-(sim_time-self.heading_time)/.24)*delta
            self.heading_time = sim_time
            self.snapshot = (qpos.copy(),tuple(None if e is None else e.copy() for e in estimates),images,self.heading)
            self.revision += 1
            self.changed.notify_all()

    def latest(self, after=None):
        with self.changed:
            if after is not None:
                self.changed.wait_for(lambda: self.failure or (self.frame and self.sequence != after),timeout=1.5)
            return self.sequence,self.frame

    def run(self, setup, draw, ready):
        last = -1
        try:
            setup()
            ready.set_result(True)
            while True:
                with self.changed:
                    self.changed.wait_for(lambda: self.snapshot is not None and self.revision != last)
                    pose, snapshot, last, epoch = self.pose,self.snapshot,self.revision,self.epoch
                    relative = self.heading_relative
                    floor_texture = self.floor_texture
                qpos, estimates, images, heading = snapshot
                frame = dict(images,view=draw(qpos,estimates,pose,heading if relative else None,
                                             use_floor=floor_texture))
                with self.changed:
                    if epoch == self.epoch:
                        self.frame = frame
                        self.sequence += 1
                        self.changed.notify_all()
        except Exception as exc:
            with self.changed:
                self.failure = exc
                self.changed.notify_all()
            if not ready.done():ready.set_exception(exc)
            raise
