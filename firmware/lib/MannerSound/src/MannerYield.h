#pragma once
// 판정 계산(1초 창 하나에 약 0.3초) 도중에 펌웨어가 다른 일을 끼워 넣는 자리.
// firmware_anc 의 LV 모드가 여기에 USB 전송을 건다: 판정하는 동안에도 화면용 스트림이 끊기지 않는다.
// 계산 자체는 바뀌지 않는다 (중간중간 함수 하나를 부를 뿐이다).
// -DMANNER_YIELD 로 빌드할 때만 들어간다. 없으면 아무 코드도 생기지 않는다 (다른 펌웨어의 바이너리는 그대로다).
#ifdef MANNER_YIELD
extern void (*mannerYieldHook)();
inline void mannerYield() { if (mannerYieldHook) mannerYieldHook(); }
#else
inline void mannerYield() {}
#endif
