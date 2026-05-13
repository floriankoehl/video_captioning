import time

class FrameSampler:

    def __init__(self, interval=1):
        self.interval = interval
        self.last_time = 0

    def should_sample(self):
        now = time.time()

        if now - self.last_time >= self.interval:
            self.last_time = now
            return True

        return False