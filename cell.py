"""셀의 공통 뼈대: 로봇 프로그램(제너레이터)을 프레임마다 한 걸음씩 돌리고, 닿지 못하는 자세나 설비 고장이 나오면 그 프로그램만 세운다."""

from arm import Unreachable


class Fault(RuntimeError):
    """설비가 제 할 일을 하지 못했다(셔터가 닫히지 않는다 등). 계속하면 위험하니 그 프로그램을 세운다."""


class Cell:
    name = "셀"
    alarm = False  # 화재 경보가 울리는 중이다(firefighter.py가 켜고 끈다)

    def stand_by(self, arm):
        """경보가 울리는 동안에는 새 일을 시작하지 않고 그 자리에서 기다린다. 일과 일 사이(팔이 home에 있을 때)에 부른다."""
        while self.alarm:
            self.task = "화재 경보로 대기한다"
            yield from arm.wait(0.2)

    def start(self, clock, *routines):
        """clock()은 시뮬레이션 시간(s). routines는 (팔, 제너레이터) 쌍들이다."""
        self.clock, self.routines, self.faults = clock, list(routines), []

    def tick(self):
        for pair in list(self.routines):
            arm, routine = pair
            if arm.paused:  # 멈춘 팔(화재)의 프로그램은 돌리지 않는다. 풀리면 멈춘 자리에서 이어서 한다
                continue
            try:
                next(routine)
            except (Unreachable, Fault) as error:  # 계속 밀어붙이면 설비를 치거나 상하게 한다. 이 프로그램만 세우고 나머지는 계속 돈다
                self.routines.remove(pair)
                self.faults.append(str(error))
                self.say(f"정지: {error}")

    def say(self, text):
        print(f"[{self.clock():7.1f}s] [{self.name}] {text}", flush=True)
