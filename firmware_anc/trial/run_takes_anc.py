"""B 전용 ANC 를 한 줄로: 스피커 경로를 재고 -> 표를 만들고 -> 같은 B 를 틀어 잰다
==============================================================================
[왜] 상쇄 표는 '지금 이 배치, 이 앰프 볼륨' 의 스피커 경로로 만들어야 맞는다 (2026-11-19 의 경로는 지금과 다르다).
     그래서 틀기 직전에 경로를 재고, 그 자리에서 표를 만들어 바로 잰다. 음원 쪽은 미리 받아 둔 평균 파형
     (B_template.npz: record_takes.py 로 받은 녹음을 host/make_b_template.py 로 평균한 것)을 쓴다.

[하는 일]
  1. 스피커 경로를 잰다 (host/speaker_path.py). 스피커에서 14초 동안 시험음이 난다: 휴대폰 재생은 끄고 조용히 한다.
     takes/speaker_path_<시각>.npz 로 남긴다. 앞선 측정(speaker_path.npz)이 있으면 얼마나 달라졌는지도 찍는다
     (크기만 달라졌으면 앰프 볼륨, 모양이 달라졌으면 자리가 바뀐 것이다).
  2. 표를 만든다 (host/make_takes_asset.py): B_takes<cutoff>.pcm / .json. 스피커가 얼마나 모자라는지 찍고,
     시뮬레이터(host/sim_board.py)로 받아 둔 녹음 하나에 돌려 보드가 무엇을 할지 미리 본다.
  3. 같은 02_urine_B.mp3 를 두 번 재생해 (A, B) 상쇄를 켠 구간과 끈 구간을 대역별로 견준다
     (run_hybrid.py 의 흐름. 800 Hz 위에는 자연음 클립 nature_mask_spk (시냇물 + 새소리) 을 같이 낸다: 기본 +2 dB.
      --mask-noise 면 클립 대신 1000 Hz 위의 마스킹 잡음, --no-mask 면 상쇄만 낸다).
     --listen 은 한 번만 재생하고 처음부터 끝까지 상쇄한다 (귀로 들어 볼 때. 보드가 처음 3~5초는 듣기만 한다).
     --listen 에서는 마스킹이 B 를 찾자마자 시작하고, B 가 끝난 뒤에도 1.5초 더 나다가 꺼진다 (--mask-tail 로 바꾼다).
     기본 평균 파형은 B_template_spk.npz (시연용 음원 스피커로 받은 것. 없으면 B_template.npz) 이다.

[조건] 1 과 3 사이에 아무것도 바꾸지 않는다: 스피커, 마이크, 앰프 볼륨, 문. 휴대폰은 평균 파형을 받을 때와 같은 자리,
     같은 볼륨으로 0초부터 한 번 재생한다. 하나라도 바뀌었으면 처음부터 다시 돌린다 (자리가 바뀌었으면 녹음부터 다시).

실행 (firmware_anc/trial 에서):
    python run_takes_anc.py                          # 700 Hz 아래를 상쇄 + 자연음 클립 +2 dB, A / B 두 번 재생으로 잰다
    python run_takes_anc.py --listen                 # 한 번 재생, 처음부터 끝까지 상쇄 + 마스킹 (귀로 듣기)
    python run_takes_anc.py --no-mask                # 마스킹 없이 상쇄만 (상쇄가 얼마나 줄이는지만 볼 때)
    python run_takes_anc.py --mask-db 3              # 마스킹 레벨을 바꾼다 (-18~12 dB)
    python run_takes_anc.py --mask-noise             # 자연음 클립 대신 마스킹 잡음 (1000 Hz 위)
    python run_takes_anc.py --mask-clip nature_mask.json            # 다른 클립 (휴대폰 음원의 B 에 맞춘 것)
    python run_takes_anc.py --listen --mask-late     # 귀로 듣기. 마스킹을 상쇄가 시작될 때부터 (기본은 B 를 찾자마자)
    python run_takes_anc.py --listen --mask-tail 2   # 귀로 듣기. B 가 끝난 뒤에도 마스킹을 2초 더 낸다 (기본 1.5초, 0.3~2.5)
    python run_takes_anc.py --listen --mask-fade-long        # 귀로 듣기. 자연음 클립을 0.6초에 걸쳐 내린다 (기본 0.3초)
    python run_takes_anc.py --listen --cancel-at-lock        # 귀로 듣기. 상쇄도 B 를 찾자마자 시작한다 (새로 만든 표에서만)
    python run_takes_anc.py --listen --search-stagger        # 귀로 듣기. 보드에 엇갈려 찾기를 청한다 (2026-11-25 의 펌웨어 소스에만
                                                             # 있다. 보드의 펌웨어가 모르면 알리고 그 선택 없이 돈다. 기본은 꺼짐)
    python run_takes_anc.py --cutoff 500             # 500 Hz 아래만
    python run_takes_anc.py --skip-calibration takes/speaker_path_20261124_083000.npz   # 방금 잰 경로를 다시 쓴다
    python run_takes_anc.py --resume TAKES_20261124_083500      # A 만 받고 끊겼을 때 이어서 (표는 그 폴더의 것)
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys

import numpy as np

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER / "host"))

from run_anc import capture_one                              # noqa: E402  (READY 안내와 기록 파일 처리)
from run_hybrid import NO_MASK_DB, mask_ok, measure_pair      # noqa: E402
from compare_hybrid import TAKES_BANDS                        # noqa: E402
from compare_known_capture import TRACE                       # noqa: E402
from mcu_sound import fields                                  # noqa: E402
import make_takes_asset as M                                  # noqa: E402

LATEST = FOLDER / "speaker_path.npz"          # 가장 최근에 잰 스피커 경로 (make_takes_asset.py 의 기본값)
MIN_SNR_DB = 15.0                             # 상쇄 대역의 SNR 중앙값이 이보다 낮으면 표를 만들지 않는다
CLIP_WARN = 0.03                              # 시뮬레이터에서 ±3900 에 닿는 프레임이 이보다 많으면 경고
# 마스킹의 기본 레벨 (dB. 0 dB = DAC RMS 1000). 2026-11-24 저녁, 시연용 음원 스피커와 그 B 에 맞춘 자연음 클립
# (nature_mask_spk) 으로 상쇄와 같이 틀어 정했다: +5 는 B 보다 10 dB 나 크고 700 Hz 아래에 스피커의 왜곡이 생긴다 -> +2.
# (낮에 휴대폰 음원과 잡음 마스킹으로는 +5 였다. 음원과 마스킹이 바뀌면 다시 정한다.)
DEFAULT_MASK_DB = 2.0
# 기본으로 쓰는 것: 시연용 음원 스피커로 받은 평균 파형과, 그 B 의 대역 모양에 맞춘 자연음 클립. 없으면 예전 것 / 잡음.
DEFAULT_TEMPLATE = next((p for p in (FOLDER / "B_template_spk.npz", FOLDER / "B_template.npz") if p.is_file()),
                        FOLDER / "B_template_spk.npz")
DEFAULT_CLIP = FOLDER / "nature_mask_spk.json"
# --listen 에서 B 가 끝난 뒤에도 마스킹을 더 내는 시간 (초). 2026-11-24 저녁에 사용자가 정했다: 실제 소리가 꺼지고 1~2초는
# 더 나야 한다 (바로 줄면 티가 난다). 보드에는 시작 명령 앞의 'KO <ms> <flags>' 로 보낸다 (A / B 측정은 보내지 않는다: 0.3초).
# 위쪽 끝이 2.5초(길게 내리면 2.2초)인 까닭: 이 시험은 B 를 찾고 18초 뒤에 기록을 내려받으며 스피커를 끈다 (KT).
# 끝까지 튼 재생은 14.9초 동안 잡혀 있으므로, 꼬리와 내리는 시간을 더해 3.1초를 넘으면 마스킹이 내려가기 전에 뚝 끊긴다.
DEFAULT_MASK_TAIL = 1.5
MASK_TAIL_RANGE = (0.3, 2.5, 2.2)             # 아래 끝, 위 끝, --mask-fade-long 일 때의 위 끝
STAGES = ("모으는 중", "계산 중", "확인 중", "통과", "통과", "탈락")     # KnownSourceAdapt 의 단계 0~5
# 보드가 B 를 찾지 못하거나 맞춤이 탈락할 때 가장 흔한 까닭: 평균 파형을 받을 때와 휴대폰 자리 / 볼륨이 다르다
RETAKE_HINT = ("  보드가 B 를 찾지 못했거나 맞춤이 탈락했다면, 휴대폰의 자리나 볼륨이 녹음 때와 달라진 것일 수 있다.\n"
               "  그 자리에서 B 를 다시 받아 평균 파형부터 새로 만든다 (5분쯤):\n"
               "      python record_takes.py --takes 8\n"
               "      python host/make_b_template.py --glob \"takes/B_<방금 받은 날짜_시각>_*.wav\"\n"
               "      python run_takes_anc.py")


def cancel_snr(speaker, cutoff):
    """상쇄 대역(160 Hz ~ cutoff)에서 대상 마이크 / J4 의 SNR 중앙값 (dB)."""
    freq = np.asarray(speaker["freq"], dtype=float)
    bins = np.asarray(speaker["bins"], dtype=int)
    inside = bins[(freq[bins] >= M.LOW_EDGE[1]) & (freq[bins] <= cutoff)]
    if not len(inside):
        return float("-inf"), float("-inf")

    def middle(key):
        values = np.asarray(speaker[key], dtype=float)
        return float(np.median(values[inside] if len(values) == len(freq) else values[np.isin(bins, inside)]))

    return middle("snr_error"), middle("snr_ref")


def calibrate(a):
    """스피커 경로를 재서 takes/speaker_path_<시각>.npz 로 남긴다. 반환: 그 경로."""
    import speaker_path as S
    table, info = S.make_probe(peak=a.peak)
    print(f"시험음: {info['lo']:g}~{info['hi']:g} Hz, 최대 {info['peak']}, {info['seconds']:.1f}초", flush=True)
    if not a.no_prompt:
        input(f"음원 재생을 끄고 조용히 한 뒤 Enter (스피커에서 {info['seconds']:.0f}초 동안 시험음이 난다) ")
    trace, side = S.measure(a.port, table, info, ref=4, error=a.error)
    result = S.fit(trace, info)
    out = FOLDER / "takes"
    out.mkdir(exist_ok=True)
    stamp = str(side.get("stamp") or datetime.now().strftime("%Y%m%d_%H%M%S"))
    path = Path(S.save(out / f"speaker_path_{stamp}.npz", result, info, side, trace) or out / f"speaker_path_{stamp}.npz")
    print(f"스피커 경로 저장 · {path}", flush=True)
    return path


def check_speaker(path, a, compare=True):
    """측정을 읽어 요약을 찍고, 쓸 수 있는지 본다. 반환: speaker dict 또는 None (쓸 수 없다)."""
    import speaker_path as S
    speaker = M.load_speaker(path)
    for line in S.summary(speaker):
        print(line)
    if int(M.plain(speaker["error_channel"])) != a.error:
        print(f"이 측정은 J{M.plain(speaker['error_channel'])} 로 잰 것입니다. --error {a.error} 와 다릅니다.")
        return None
    if compare and LATEST.is_file() and LATEST.resolve() != Path(path).resolve() and hasattr(S, "compare"):
        try:
            for line in S.compare(speaker, S.load(LATEST))[0]:
                print(line)
        except (OSError, KeyError, ValueError) as exc:
            print(f"앞선 측정({LATEST.name})과 견주지 못했다. {exc}")
    snr_error, snr_ref = cancel_snr(speaker, a.cutoff)
    if not snr_error >= MIN_SNR_DB:
        print(f"스피커 소리가 J{a.error} 에 거의 닿지 않았다 ({M.LOW_EDGE[1]:g}~{a.cutoff:g} Hz 의 SNR 중앙값 {snr_error:.1f} dB, "
              f"{MIN_SNR_DB:g} dB 는 넘어야 한다).")
        print("앰프가 켜져 있는지, 스피커가 연결됐는지, 재는 동안 조용했는지 확인하고 다시 돌리세요.")
        return None
    if not snr_ref >= MIN_SNR_DB:
        print(f"참고: 스피커 소리가 J4 에는 약하게 닿는다 (SNR 중앙값 {snr_ref:.1f} dB). J4 로 새는 몫이 작다는 뜻이면 괜찮다.")
    return speaker


def predict(profile, speaker, take):
    """시뮬레이터로 받아 둔 녹음 하나에 돌려 본다 (닫힌 고리, 처음부터 끝까지 상쇄). 미리 보는 값일 뿐이라
    무엇이 틀려도 측정은 그대로 이어 간다."""
    try:
        import sim_board as B
        table, config = B.load_profile(profile)
        settings = B.profile_settings(config)
        settings.pop("cutoff", None)
        h_ref, h_err = B.speaker_impulses(speaker)
        x, fs = B.read_wav(take)
        result = B.simulate(x, table, h_ref=h_ref, h_err=h_err, fs=int(fs), **settings)
        bands = [(float(lo), float(hi)) for lo, hi in TAKES_BANDS[:-1]]
        text, _ = B.describe(result, bands, "    ")
        driven = result["drive"] != 0
        clipped = float(np.mean(np.abs(result["drive"][driven].astype(np.int32)) >= M.DRIVE_LIMIT)) if driven.any() else 0.0
    except Exception as exc:                                  # noqa: BLE001  (미리 보기는 없어도 된다)
        print(f"  (시뮬레이터로 미리 보지 못했다: {exc})")
        return None
    print(f"  시뮬레이터로 미리 본 값 ({Path(take).name}. 평균에 든 녹음이라 실제보다 좋게 나온다. 감소는 dB, 양수 = 줄었다):")
    print(text)
    if result["fit"]["stage_name"] == "rejected":
        print("    보드가 이 재생의 맞춤을 받아들이지 않는다: 스피커로 아무것도 내지 않는다")
    if clipped > CLIP_WARN:
        print(f"    경고: 보드가 낸 출력의 {100 * clipped:.0f}% 가 ±{M.DRIVE_LIMIT} 에 닿는다 (잘린다). 700 Hz 위가 커지면 "
              "--q target 으로 다시 돌려 보세요.")
    return clipped


def build(a, speaker, pair):
    """표를 만들어 firmware_anc/trial 과 기록 폴더에 둔다. 반환: 기록 폴더 안의 프로필 경로."""
    template_path = Path(a.template)
    with np.load(template_path, allow_pickle=False) as z:
        template, native_fs = np.asarray(z["template"], dtype=np.float64), float(z["native_fs"])
        used = [str(s) for s in z["used"]] if "used" in z.files else []
    rows, summary = M.build_table(template, native_fs, a.cutoff, speaker, error_ch=a.error, regular=a.regular,
                                  q_target=M.Q_CHOICE[a.q])
    pcm, profile = M.write_profile(f"B_takes{a.cutoff:g}", rows, summary, speaker, template_path)
    print(f"표 저장 · {pcm.name} / {profile.name}  (J{a.error} 를 {M.LOW_EDGE[1]:g}~{a.cutoff:g} Hz 에서 상쇄)")
    for line in M.describe(summary) + M.describe_check(summary):
        print(line)
    for source in (pcm, profile):                 # 이 측정에 쓴 표를 기록 폴더에 같이 남긴다 (--resume 이 이것을 쓴다)
        shutil.copyfile(source, pair / source.name)
    if not a.no_predict:
        takes = [FOLDER / "takes" / wav for wav in used] + sorted((FOLDER / "takes").glob("B_*.wav"))
        take = next((p for p in takes if p.is_file()), None)
        if take is None:
            print("  (받아 둔 녹음 takes/B_*.wav 가 없어 시뮬레이터로 미리 보지 않는다)")
        else:
            predict(pair / profile.name, speaker, take)
    return pair / profile.name


def fit_report(log):
    """재생 기록(.log)의 상태 줄에서 보드의 재생별 맞춤이 어떻게 끝났는지 읽는다. 반환: 한 줄 글 또는 None."""
    last = None
    try:
        for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("SD1 ") and "known_stage=" in line:
                state = fields(line)
                if last is None or state.get("known_stage") in ("3", "4", "5") or last.get("known_stage") not in ("3", "4", "5"):
                    last = state
    except OSError:
        return None
    if last is None:
        return None
    stage = int(last.get("known_stage", 0))
    text = f"맞춤 {STAGES[stage] if 0 <= stage < len(STAGES) else stage}"
    if stage >= 3:
        text += f" · 확인 {float(last.get('known_quality', 'nan')):+.1f} dB"
        if "known_proj" in last:
            text += f" · 투영 {float(last['known_proj']):.2f} (0.6 을 넘어야 통과)"
    elif stage == 0:
        text += f" (표본 {last.get('known_n', '?')} / 31902: 맞춤에 쓸 2.45초를 다 듣지 못했다)"
    return text + f" · 출력 최대 {last.get('known_peak_max', '?')}"


def listen_once(profile, pair, a):
    """한 번 재생하며 처음부터 끝까지 상쇄한다 (KNH). 기록은 listen.trace 로 남긴다."""
    trace = pair / "listen.trace"
    if trace.exists():
        print(f"{trace.name} 가 이미 있습니다. 새로 들으려면 --resume 없이 다시 돌리세요.")
    else:
        at_lock = bool(getattr(a, "cancel_at_lock", False))
        if at_lock:
            # 찾자마자 상쇄는 둘째 열이 '출력의 소리가 대상 마이크에 닿은 값' 인 표에서만 된다 (make_takes_asset.py 가 적는다)
            try:
                made = json.loads(Path(profile).read_text(encoding="utf-8-sig")).get("takes") or {}
            except (OSError, ValueError, AttributeError):
                made = {}
            if not isinstance(made, dict) or made.get("ref_correction") != "drive_at_error":
                print(f"{Path(profile).name} 로는 찾자마자 상쇄할 수 없다 (설정을 새로 돌려 만든 것이어야 한다). "
                      "--resume 없이 python run_takes_anc.py --listen --cancel-at-lock 으로 표부터 다시 만든다.")
                return 1
        if not a.no_prompt:
            input("음원을 0초에 두세요. 준비가 되면 Enter 를 누르고 READY 를 기다리세요. ")
        if at_lock:
            print("보드는 B 를 찾자마자 상쇄를 시작한다 (0.2초쯤 뒤).", flush=True)
        else:
            print("보드는 B 를 찾은 뒤 2.5초쯤 듣고 나서 상쇄를 시작한다 (재생 3~5초쯤부터 끝까지).", flush=True)
        hybrid = dict(hp=a.mask_hp, db=a.mask_db)
        if getattr(a, "mask_clip", None):                 # 자연음 클립 (main 이 찾아 둔 .json 의 경로)
            hybrid["clip"] = str(a.mask_clip)
        if getattr(a, "mask_early", False):
            hybrid["early"] = True
            print("마스킹은 보드가 B 를 찾자마자 시작한다 (예전처럼 상쇄와 같이 시작하려면 --mask-late).", flush=True)
        masked = a.mask_db != NO_MASK_DB
        tail = getattr(a, "mask_tail", None)
        if masked and tail is not None:                   # 꼬리: B 가 끝난 뒤에도 마스킹을 더 낸다 (보드에 KO 로 보낸다)
            hybrid["tail_ms"] = round(1000 * tail)
            long_fade = bool(getattr(a, "mask_fade_long", False))
            print(f"마스킹은 B 가 끝난 뒤 {tail:g}초 더 나고, {'0.6' if long_fade else '0.3'}초에 걸쳐 꺼진다 (--mask-tail).", flush=True)
        flags = (1 if at_lock else 0) | (2 if masked and getattr(a, "mask_fade_long", False) else 0)
        if getattr(a, "search_stagger", False):           # 엇갈려 찾기 (KO 의 flags 4). 청할 때만 보낸다
            flags |= 4
            print("보드에 엇갈려 찾기를 청한다 (못 찾은 동안 훑는 자리를 한 번 걸러 4행 옮긴다. "
                  "보드의 펌웨어에 이 선택이 없으면 빼고 돈다).", flush=True)
        if flags:
            hybrid["flags"] = flags
        settings = argparse.Namespace(profile=profile, port=a.port, quiet_reference=False, raw=False, capture=trace,
                                      seconds=120, half_drive=False, crossover_arm=None,
                                      hybrid=hybrid)
        capture_one(settings, "READY")
        try:                                              # 옛 펌웨어는 꼬리 설정을 모른다: 기록에 남은 그 말을 화면에도 적는다
            logged = trace.with_suffix(".log").read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            logged = []
        noted = [line for line in logged if line.startswith("이 펌웨어에는 꼬리 설정(KO)이 없다")]
        if noted:
            print(noted[0] + " (새 firmware_anc 를 올리면 --mask-tail 대로 된다).", flush=True)
        # 엇갈려 찾기를 청했는데 보드의 펌웨어가 모른다: 기록에 남은 그 한 줄도 화면에 적는다 (청하지 않았으면 그 줄이 없다)
        staggered = [line for line in logged if line.startswith("이 펌웨어에는 엇갈려 찾기")]
        if staggered:
            print(staggered[0] + ".", flush=True)
        if not trace.is_file():
            print(f"기록이 저장되지 않았습니다 (B 를 찾지 못했다). {trace.with_suffix('.log').name} 를 확인하세요.")
            print(RETAKE_HINT)
            return 1
    rows = np.fromfile(trace, dtype=TRACE)
    rate = 52083 / 4
    locked, driven = rows["index"] >= 0, rows["command"] != 0
    print(f"기록 저장 · {trace.name} · B 를 따라간 시간 {np.count_nonzero(locked) / rate:.1f}초 · "
          f"상쇄 출력 {np.count_nonzero(driven) / rate:.1f}초 · 출력 최대 {int(np.max(np.abs(rows['command'].astype(np.int32))))}")
    report = fit_report(trace.with_suffix(".log"))
    if report:
        print("  " + report)
    if not driven.any():
        print("  스피커로 나간 상쇄 출력이 없다 (위치를 늦게 찾았거나 보드가 이 재생의 맞춤을 받아들이지 않았다).")
        return 1
    print("  몇 dB 줄었는지는 --listen 없이 돌려 A / B 두 번 재생으로 잰다.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="B 전용 ANC: 스피커 경로를 재고, 표를 만들고, 같은 B 를 틀어 잰다")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--cutoff", type=float, default=700.0, help="상쇄가 맡는 위쪽 끝 (Hz, 200~900)")
    ap.add_argument("--error", type=int, default=2, help="대상 마이크 (줄이려는 자리, 1~3)")
    ap.add_argument("--peak", type=int, default=3000, help="스피커 경로를 재는 시험음의 최댓값 (DAC 값, 3900 까지)")
    ap.add_argument("--skip-calibration", metavar="npz", help="스피커 경로를 다시 재지 않고 이 측정을 쓴다")
    ap.add_argument("--template", default=str(DEFAULT_TEMPLATE),
                    help=f"make_b_template.py 가 만든 평균 파형 (기본 {DEFAULT_TEMPLATE.name})")
    ap.add_argument("--listen", action="store_true", help="A / B 대신 한 번 재생하며 처음부터 끝까지 상쇄한다 (귀로 듣기)")
    ap.add_argument("--mask-hp", type=float, default=1000.0, help="마스킹 잡음의 아래쪽 끝 (Hz, 300~3000)")
    ap.add_argument("--mask-db", type=float, default=DEFAULT_MASK_DB,
                    help=f"마스킹 레벨 (dB, -18~12. 0 dB = DAC RMS 1000). 기본 {DEFAULT_MASK_DB:g}")
    ap.add_argument("--no-mask", action="store_true", help="마스킹 없이 상쇄만 (= --mask-db -99)")
    ap.add_argument("--mask-clip", metavar="json", help="마스킹으로 낼 자연음 클립 (host/make_nature_mask.py 가 만든 .json). "
                    f"기본 {DEFAULT_CLIP.name} (있을 때). 레벨은 --mask-db, 아래쪽 끝은 클립의 것을 쓴다 (--mask-hp 는 쓰지 않는다)")
    ap.add_argument("--mask-noise", action="store_true", help="자연음 클립 대신 마스킹 잡음(BandMask, --mask-hp 위)을 낸다")
    ap.add_argument("--mask-early", action="store_true",
                    help="--listen 에서 마스킹을 보드가 B 를 찾자마자 시작한다 (--listen 의 기본. 2026-11-24 에 사용자가 정했다)")
    ap.add_argument("--mask-late", action="store_true",
                    help="--listen 에서 마스킹을 상쇄가 시작될 때(B 를 찾고 2.5초쯤 뒤)부터 낸다 (예전 동작)")
    ap.add_argument("--mask-tail", type=float, metavar="초",
                    help=f"--listen 에서 B 가 끝난 뒤에도 마스킹을 이만큼 더 낸다 (기본 {DEFAULT_MASK_TAIL:g}초, "
                         f"{MASK_TAIL_RANGE[0]:g}~{MASK_TAIL_RANGE[1]:g}. 그 뒤에 0.3초에 걸쳐 꺼진다)")
    ap.add_argument("--mask-fade-long", action="store_true",
                    help="--listen 에서 자연음 클립을 0.6초에 걸쳐 내린다 (기본 0.3초)")
    ap.add_argument("--cancel-at-lock", action="store_true",
                    help="--listen 에서 상쇄도 B 를 찾자마자 시작한다 (기본은 2.5초쯤 들은 뒤. 이 옵션으로 새로 만든 표에서만 된다)")
    ap.add_argument("--search-stagger", action="store_true",
                    help="--listen 에서 보드에 엇갈려 찾기를 청한다 (KO 의 flags 4: 못 찾은 동안 훑는 자리를 한 번 걸러 4행 옮긴다. "
                         "2026-11-25 의 펌웨어 소스에만 있다: 보드의 펌웨어가 모르면 알리고 이 선택 없이 돈다. 기본은 꺼짐)")
    ap.add_argument("--q", choices=tuple(M.Q_CHOICE), default="auto",
                    help="표의 q 열 (make_takes_asset.py 의 머리말 [q 열]). 잘리는 소리가 나면 target")
    ap.add_argument("--regular", type=float, help="경로를 거꾸로 풀 때의 바닥을 직접 준다 (기본: 자동)")
    ap.add_argument("--no-predict", action="store_true", help="시뮬레이터로 미리 보지 않는다 (녹음 하나를 돌리는 10~40초를 아낀다)")
    ap.add_argument("--resume", metavar="폴더", help="이어서 받을 TAKES_ 폴더 (스피커 경로와 표는 그 폴더의 것을 쓴다)")
    ap.add_argument("--no-prompt", action="store_true", help="Enter 를 기다리지 않는다")
    a = ap.parse_args(argv)
    if not 200 <= a.cutoff <= 900 or a.error not in (1, 2, 3):
        ap.error("--cutoff 는 200~900 Hz, --error 는 1~3 (J4 는 재생 위치를 찾는 기준 마이크)")
    if a.no_mask:
        a.mask_db = NO_MASK_DB
    if not mask_ok(a.mask_hp, a.mask_db):
        ap.error("--mask-hp 는 300~3000 Hz, --mask-db 는 -18~12 dB (마스킹 없이는 --no-mask)")
    if a.mask_clip and (a.mask_db == NO_MASK_DB or a.mask_noise):
        ap.error("--mask-clip 은 --no-mask / --mask-db -99 / --mask-noise 와 같이 쓸 수 없습니다")
    if not a.mask_clip and not a.mask_noise and a.mask_db != NO_MASK_DB and DEFAULT_CLIP.is_file():
        a.mask_clip = str(DEFAULT_CLIP)               # 기본: 자연음 클립 (없으면 전과 같이 잡음)
    if a.mask_early and (not a.listen or a.mask_db == NO_MASK_DB or a.mask_late):
        ap.error("--mask-early 는 --listen 과 같이, 마스킹을 켠 채로 씁니다 (--mask-late 와는 같이 쓰지 않는다)")
    if a.listen and a.mask_db != NO_MASK_DB and not a.mask_late:
        a.mask_early = True                           # 귀로 듣기의 기본: B 를 찾자마자 마스킹
    if (a.mask_tail is not None or a.mask_fade_long or a.cancel_at_lock) and not a.listen:
        ap.error("--mask-tail / --mask-fade-long / --cancel-at-lock 은 --listen 과 같이 씁니다 (A / B 측정은 전과 같이 잽니다)")
    if a.search_stagger and not a.listen:
        ap.error("--search-stagger 는 --listen 과 같이 씁니다 (A / B 측정은 전과 같이 잽니다)")
    if (a.mask_tail is not None or a.mask_fade_long) and a.mask_db == NO_MASK_DB:
        ap.error("--mask-tail / --mask-fade-long 은 마스킹을 켠 채로 씁니다 (--no-mask 와 같이 쓰지 않는다)")
    if a.mask_tail is None:
        a.mask_tail = DEFAULT_MASK_TAIL               # 귀로 듣기의 기본: B 가 끝난 뒤 1.5초 더
    if a.listen and not MASK_TAIL_RANGE[0] <= a.mask_tail <= MASK_TAIL_RANGE[2 if a.mask_fade_long else 1]:
        ap.error("--mask-tail 은 --listen 에서 0.3~2.5초입니다 (--mask-fade-long 과 같이 쓰면 2.2초까지). 이 시험은 B 를 찾고 "
                 "18초 뒤에 기록을 내려받으며 스피커를 끕니다: 더 긴 꼬리는 demo_scope.py 에서 듣습니다.")
    if a.regular is not None and not 0 < a.regular <= 1:
        ap.error("--regular 는 0~1")
    clip = None
    if a.mask_clip:
        import nature_clip
        try:
            clip = nature_clip.load_clip(nature_clip.find_clip(a.mask_clip, FOLDER))
        except ValueError as exc:
            print(exc)
            return 1
        a.mask_clip, a.mask_hp = clip["json_path"], clip["mask_hp_hz"]
    if a.resume:
        pair = (FOLDER / a.resume).resolve()
        found = [p for p in pair.glob("B_*.json") if p.with_suffix(".pcm").is_file()] if pair.is_dir() else []
        if not pair.name.startswith("TAKES_") or len(found) != 1:
            print("이어서 받을 TAKES_ 폴더를 지정하세요 (그 안에 표 B_takes*.json / .pcm 이 하나 있어야 합니다).")
            return 1
        profile = found[0]
        print(f"이어서 받는다 · {pair} · 표 {profile.name}", flush=True)
    else:
        if not Path(a.template).is_file():
            print(f"{a.template} 가 없습니다. 먼저 python record_takes.py 로 B 를 여러 번 받고 "
                  "python host/make_b_template.py 를 실행하세요.")
            return 1
        if a.skip_calibration and not Path(a.skip_calibration).is_file():
            print(f"{a.skip_calibration} 가 없습니다.")
            return 1
        print("[1/3] 스피커 경로", flush=True)
        if a.skip_calibration:
            made = datetime.fromtimestamp(Path(a.skip_calibration).stat().st_mtime).strftime("%m-%d %H:%M")
            print(f"  다시 재지 않고 {Path(a.skip_calibration).name} ({made} 에 잰 것) 을 쓴다.\n"
                  "  그 뒤에 앰프 볼륨이나 스피커 / 마이크 자리를 바꿨다면 이 측정은 맞지 않는다 (350~700 Hz 가 오히려 커진다): "
                  "--skip-calibration 을 빼고 다시 돌린다.", flush=True)
        path = Path(a.skip_calibration) if a.skip_calibration else calibrate(a)
        speaker = check_speaker(path, a)
        if speaker is None:
            return 1
        if path.resolve() != LATEST.resolve():        # 가장 최근 측정으로 남긴다 (다음 측정이 이것과 견준다)
            shutil.copyfile(path, LATEST)
            if path.with_suffix(".json").is_file():
                shutil.copyfile(path.with_suffix(".json"), LATEST.with_suffix(".json"))
        stamp = datetime.now().strftime("TAKES_%Y%m%d_%H%M%S")
        pair = next(p for p in [FOLDER / stamp] + [FOLDER / f"{stamp}_{k}" for k in range(2, 100)] if not p.exists())
        pair.mkdir()
        print(f"[2/3] 표 만들기 · 기록 폴더 {pair}", flush=True)
        profile = build(a, speaker, pair)
    print("[3/3] 재생 · 음원(시연용 스피커)의 자리와 볼륨을 녹음 때와 같게 두고 원본 02_urine_B.mp3 를 준비하세요.", flush=True)
    if clip:
        for line in nature_clip.level_lines(clip, a.mask_db):
            print(line, flush=True)
    if a.listen:
        return listen_once(profile, pair, a)
    if clip:
        report = measure_pair(profile, pair, a.port, a.mask_hp, a.mask_db, a.no_prompt, bands=TAKES_BANDS,
                              mask_clip=a.mask_clip)
    else:
        report = measure_pair(profile, pair, a.port, a.mask_hp, a.mask_db, a.no_prompt, bands=TAKES_BANDS)
    for arm in ("a", "b"):
        text = fit_report(pair / f"{arm}.log")
        if text:
            print(f"  {arm.upper()}: {text}")
    if report is None:
        print(RETAKE_HINT)
        if (pair / "a.trace").is_file() and (pair / "b.trace").is_file():
            # 두 기록이 다 있는데 견줄 수 없다 (보드가 출력하지 않았다): 이어서 돌려도 같은 기록을 다시 볼 뿐이다
            print(f"  이 폴더({pair.name})의 두 기록으로는 견줄 수 없다. 이어서 돌리지 말고 새로 돌린다:")
            print(f"      python run_takes_anc.py --skip-calibration {LATEST.name}    (앰프와 자리를 그대로 뒀을 때)")
        else:
            print(f"중단된 곳부터 다시 받으려면: python run_takes_anc.py --resume {pair.name}")
        return 1
    print("  '줄어든 dB' 가 양수면 상쇄를 켰을 때 조용해진 것이다. '재생 사이 차이' 보다 작은 값은 믿기 어렵다.")
    print(f"  귀로 들으려면: python run_takes_anc.py --listen --skip-calibration {LATEST.name} --cutoff {a.cutoff:g}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("측정을 중단했습니다.", file=sys.stderr)
        raise SystemExit(130)
    except (EOFError, OSError, RuntimeError, ValueError, KeyError, TimeoutError) as exc:
        print(f"측정을 끝내지 못했습니다. {exc}", file=sys.stderr)
        raise SystemExit(1)
