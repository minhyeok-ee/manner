"""
Freesound 실제 소변 녹음 원본 다운로드
======================================
data/urine_sources/freesound_candidates.csv 의 후보(use=positive_candidate)를
Freesound APIv2로 '원본 파일' 그대로 받는다. 미리듣기 MP3는 압축 흔적이 양성에만
생겨 새 지름길이 되므로 쓰지 않는다. 원본 다운로드는 OAuth2가 필요하다.

[준비] 1) freesound.org 가입 -> https://freesound.org/apiv2/apply 에서 자격증명 신청
          (Callback URL: http://freesound.org/home/app_permissions/permission_granted/)
       2) PowerShell에서 키 저장 후 '새 터미널'을 연다 (채팅에 붙여넣지 말 것)
            setx FREESOUND_CLIENT_ID "Client id"
            setx FREESOUND_CLIENT_SECRET "Client secret/Api key"

[흐름] 메타데이터 조회(API 키) -> 개수/용량/라이선스 확인 -> 승인 주소를 브라우저로 열고
       Authorize -> 화면의 코드를 붙여넣기(10분 안) -> 원본 다운로드(토큰 24시간 유효)
       끊기면 다시 실행하면 된다. 이미 받은 파일은 건너뛰고, 24시간 안이면 재승인도 없다.

[약관] 각 소리의 CC 라이선스를 지킬 것 (CC BY = 출처 표기, NC = 상업적 이용 금지).
       파일을 재배포하지 말 것. 프로젝트에 더 필요 없어지면 사본을 지울 것.
       출처 표기용 ATTRIBUTION.txt 를 받은 폴더에 자동으로 만든다.

실행 (detector 폴더에서, requirements.txt 를 설치한 파이썬으로):
    python download_freesound.py
    python download_freesound.py --dry-run             # 메타데이터/용량만 확인
    python download_freesound.py --no-nc               # 비상업(NC) 라이선스 제외
    python download_freesound.py --include-negatives   # 모의 소변음도 음성용으로 따로 받기
"""

import os
import re
import csv
import sys
import json
import time
import argparse
import webbrowser
import collections
import urllib.error
import urllib.parse
import urllib.request

import paths

API = "https://freesound.org/apiv2"
CANDIDATES = os.path.join(paths.DATA, "urine_sources", "freesound_candidates.csv")
TOKEN_FILE = os.path.join(paths.DATA, "urine_sources", ".freesound_token.json")
OUT_POS = os.path.join(paths.RAW, "urine_real")
OUT_NEG = os.path.join(paths.RAW, "urine_real_negative")
FIELDS = "id,name,username,license,type,filesize,samplerate,bitdepth,channels,duration,url"
MIN_INTERVAL = 1.1          # 초. 분당 60회 이하로 유지 (과도한 요청 금지 약관)
UA = "manner-capstone/1.0 (Incheon National University, academic research)"
_last_call = 0.0


# ---------------------------------------------------------------- HTTP
def _throttle():
    global _last_call
    wait = MIN_INTERVAL - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()


def http(url, headers=None, data=None, stream_to=None, tries=5):
    """GET/POST. 429/5xx는 기다렸다 재시도. stream_to가 있으면 파일로 저장."""
    body = urllib.parse.urlencode(data).encode() if data else None
    for attempt in range(tries):
        _throttle()
        req = urllib.request.Request(url, data=body, headers={"User-Agent": UA, **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if stream_to is None:
                    return json.loads(r.read().decode("utf-8"))
                tmp = stream_to + ".part"
                with open(tmp, "wb") as fh:
                    while True:
                        chunk = r.read(1 << 16)
                        if not chunk:
                            break
                        fh.write(chunk)
                os.replace(tmp, stream_to)
                return True
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                wait = int(e.headers.get("Retry-After", 0) or 0) or min(60, 5 * 2 ** attempt)
                print(f"    서버 응답 {e.code} -> {wait}초 후 재시도", flush=True)
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            wait = min(60, 5 * 2 ** attempt)
            print(f"    네트워크 오류({e}) -> {wait}초 후 재시도", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"요청 실패 (재시도 {tries}회): {url}")


# ---------------------------------------------------------------- 자격증명
def credentials():
    cid = os.environ.get("FREESOUND_CLIENT_ID", "").strip()
    sec = os.environ.get("FREESOUND_CLIENT_SECRET", "").strip()
    if not cid or not sec:
        sys.exit("환경변수 FREESOUND_CLIENT_ID / FREESOUND_CLIENT_SECRET 이 없습니다.\n"
                 "PowerShell에서 setx 로 저장한 뒤 '새 터미널'에서 다시 실행하세요.\n"
                 '  setx FREESOUND_CLIENT_ID "Client id"\n'
                 '  setx FREESOUND_CLIENT_SECRET "Client secret/Api key"')
    return cid, sec


def _save_token(tok):
    tok["expires_at"] = time.time() + int(tok.get("expires_in", 86399)) - 300
    os.makedirs(os.path.dirname(TOKEN_FILE), exist_ok=True)
    with open(TOKEN_FILE, "w", encoding="utf-8") as fh:
        json.dump(tok, fh)
    return tok["access_token"]


def extract_code(text):
    """코드만 붙여넣어도, 코드가 든 주소 전체를 붙여넣어도 된다."""
    text = text.strip()
    if "code=" in text:
        return urllib.parse.parse_qs(urllib.parse.urlparse(text).query).get("code", [""])[0]
    return text


def access_token(cid, sec):
    """저장된 토큰이 유효하면 재사용, 만료면 refresh, 없으면 브라우저 승인."""
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, encoding="utf-8") as fh:
            tok = json.load(fh)
        if time.time() < tok.get("expires_at", 0):
            print("저장된 승인 토큰을 사용합니다 (24시간 유효).")
            return tok["access_token"]
        if tok.get("refresh_token"):
            try:
                new = http(f"{API}/oauth2/access_token/", data={
                    "client_id": cid, "client_secret": sec,
                    "grant_type": "refresh_token", "refresh_token": tok["refresh_token"]})
                print("승인 토큰을 갱신했습니다.")
                return _save_token(new)
            except Exception as e:
                print(f"토큰 갱신 실패({e}) -> 다시 승인합니다.")

    url = f"{API}/oauth2/authorize/?" + urllib.parse.urlencode(
        {"client_id": cid, "response_type": "code", "state": "manner"})
    print("\n" + "=" * 70)
    print("브라우저에서 아래 주소를 열고, 로그인 후 [Authorize!] 를 누르세요.")
    print("표시되는 코드를 복사해 여기에 붙여넣으세요. (10분 안에)")
    print("=" * 70)
    print(url + "\n")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    code = extract_code(input("코드: "))
    if not code:
        sys.exit("코드가 비어 있습니다.")
    try:
        tok = http(f"{API}/oauth2/access_token/", data={
            "client_id": cid, "client_secret": sec,
            "grant_type": "authorization_code", "code": code}, tries=1)
    except urllib.error.HTTPError as e:
        sys.exit(f"토큰 발급 실패 ({e.code}). 코드가 10분을 넘겼거나 이미 쓴 코드일 수 있습니다. "
                 "다시 실행하세요.")
    return _save_token(tok)


# ---------------------------------------------------------------- 후보/메타데이터
def load_candidates(include_negatives):
    if not os.path.exists(CANDIDATES):
        sys.exit(f"후보 목록이 없습니다: {CANDIDATES}")
    with open(CANDIDATES, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    want = {"positive_candidate"} | ({"negative_simulated", "check_simulated"}
                                     if include_negatives else set())
    return [r for r in rows if r["use"] in want]


def fetch_meta(rows, api_key):
    """현재 시점의 메타데이터 (라이선스는 업로더가 바꿀 수 있어 목록보다 이게 정확)."""
    out, gone = [], []
    for i, r in enumerate(rows, 1):
        sid = r["freesound_id"]
        try:
            m = http(f"{API}/sounds/{sid}/?fields={FIELDS}",
                     headers={"Authorization": f"Token {api_key}"})
            m["use"] = r["use"]
            out.append(m)
        except urllib.error.HTTPError as e:
            if e.code == 401:
                sys.exit("API 키가 거부되었습니다 (401). FREESOUND_CLIENT_SECRET 값을 확인하세요.")
            gone.append((sid, e.code))
        print(f"\r  메타데이터 {i}/{len(rows)}", end="", flush=True)
    print()
    return out, gone


def license_short(u):
    """API의 license 값(보통 CC 주소, 때로는 이름)을 짧은 이름으로."""
    u = (u or "").lower()
    if "publicdomain" in u or "/zero/" in u or "creative commons 0" in u:
        return "CC0"
    if "by-nc" in u or "noncommercial" in u:
        return "CC BY-NC"
    if "sampling" in u:
        return "Sampling+"
    if "/by/" in u or "attribution" in u:
        return "CC BY"
    return "기타"


def safe(s, n=60):
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", s).strip(" ._")
    return s[:n] or "sound"


def target_path(m):
    folder = OUT_NEG if m["use"] != "positive_candidate" else OUT_POS
    ext = (m.get("type") or "wav").lower()
    return os.path.join(folder, f"fs{m['id']}__{safe(m['username'], 30)}__{safe(m['name'])}.{ext}")


# ---------------------------------------------------------------- 기록
def write_records(metas):
    for folder in (OUT_POS, OUT_NEG):
        ms = [m for m in metas if os.path.dirname(target_path(m)) == folder
              and os.path.exists(target_path(m))]
        if not ms:
            continue
        with open(os.path.join(folder, "sources.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "freesound_id", "use", "username", "name", "license",
                        "license_url", "type", "samplerate", "bitdepth", "channels",
                        "duration_s", "filesize", "url"])
            for m in ms:
                w.writerow([os.path.basename(target_path(m)), m["id"], m["use"], m["username"],
                            m["name"], license_short(m["license"]), m["license"], m.get("type"),
                            m.get("samplerate"), m.get("bitdepth"), m.get("channels"),
                            m.get("duration"), m.get("filesize"), m.get("url")])
        with open(os.path.join(folder, "ATTRIBUTION.txt"), "w", encoding="utf-8") as fh:
            fh.write("Sounds from Freesound (https://freesound.org), used for non-commercial "
                     "academic research (Incheon National University capstone).\n\n")
            for m in sorted(ms, key=lambda x: int(x["id"])):
                fh.write(f'"{m["name"]}" by {m["username"]} -- {m.get("url")} -- '
                         f'{license_short(m["license"])} ({m["license"]})\n')


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser(description="Freesound 소변 녹음 원본 다운로드")
    ap.add_argument("--dry-run", action="store_true", help="메타데이터/용량만 확인하고 끝냄")
    ap.add_argument("--no-nc", action="store_true", help="비상업(NC) 라이선스 제외")
    ap.add_argument("--include-negatives", action="store_true",
                    help="모의 소변음(음성 후보)도 urine_real_negative 에 받기")
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 N개만 (시험용)")
    ap.add_argument("--yes", action="store_true", help="확인 질문 없이 진행")
    a = ap.parse_args()

    cid, sec = credentials()
    rows = load_candidates(a.include_negatives)
    if a.limit:
        rows = rows[:a.limit]
    print(f"후보 {len(rows)}개의 현재 정보를 조회합니다 (약 {len(rows) * MIN_INTERVAL / 60:.0f}분)...")
    metas, gone = fetch_meta(rows, sec)
    if gone:
        print(f"  조회 실패/삭제된 소리 {len(gone)}개: " + ", ".join(f"{s}({c})" for s, c in gone))
    if a.no_nc:
        n0 = len(metas)
        metas = [m for m in metas if license_short(m["license"]) != "CC BY-NC"]
        print(f"  NC 라이선스 {n0 - len(metas)}개 제외")

    todo = [m for m in metas if not (os.path.exists(target_path(m))
                                     and os.path.getsize(target_path(m)) == m.get("filesize"))]
    lic = collections.Counter(license_short(m["license"]) for m in metas)
    typ = collections.Counter((m.get("type") or "?").lower() for m in metas)
    sr = collections.Counter(int(m.get("samplerate") or 0) for m in metas)
    print("\n" + "=" * 70)
    print(f"받을 수 있는 소리 {len(metas)}개  (이미 받은 것 {len(metas) - len(todo)}개 제외 "
          f"-> 새로 받을 것 {len(todo)}개)")
    print(f"  새로 받을 용량 약 {sum(m.get('filesize') or 0 for m in todo) / 1048576:.0f} MB, "
          f"길이 합 약 {sum(m.get('duration') or 0 for m in metas) / 60:.1f}분")
    print(f"  라이선스: {dict(lic)}")
    print(f"  형식: {dict(typ)}   샘플레이트: {dict(sorted(sr.items()))}")
    print(f"  저장: {OUT_POS}" + (f"\n        {OUT_NEG} (음성 후보)" if a.include_negatives else ""))
    print("=" * 70)
    if a.dry_run:
        return
    if not todo:
        write_records(metas)
        print("새로 받을 파일이 없습니다. 기록 파일만 갱신했습니다.")
        return
    if not a.yes and input("다운로드할까요? [y/N]: ").strip().lower() != "y":
        print("취소했습니다.")
        return

    token = access_token(cid, sec)
    os.makedirs(OUT_POS, exist_ok=True)
    if a.include_negatives:
        os.makedirs(OUT_NEG, exist_ok=True)
    ok, fail = 0, []
    for i, m in enumerate(todo, 1):
        dst = target_path(m)
        print(f"  [{i}/{len(todo)}] fs{m['id']} {m['name'][:40]} "
              f"({(m.get('filesize') or 0) / 1048576:.1f} MB)", flush=True)
        try:
            http(f"{API}/sounds/{m['id']}/download/",
                 headers={"Authorization": f"Bearer {token}"}, stream_to=dst)
            if m.get("filesize") and os.path.getsize(dst) != m["filesize"]:
                print(f"    주의: 크기가 다릅니다 ({os.path.getsize(dst)} vs {m['filesize']})")
            ok += 1
        except urllib.error.HTTPError as e:
            if e.code == 401:
                print("    승인이 만료되었습니다. 다시 실행하면 이어서 받습니다.")
                break
            fail.append((m["id"], e.code))
            print(f"    실패 ({e.code})")
        except Exception as e:
            fail.append((m["id"], str(e)))
            print(f"    실패 ({e})")

    write_records(metas)
    print("\n" + "=" * 70)
    print(f"완료: {ok}개 받음, 실패 {len(fail)}개" + (f" {fail}" if fail else ""))
    print(f"출처 표기: {os.path.join(OUT_POS, 'ATTRIBUTION.txt')}")
    print("다음 단계: 각 파일을 들어보고 소변 구간을 표시합니다 (물내림/말소리/손씻기 제외).")
    print("=" * 70)


if __name__ == "__main__":
    main()
