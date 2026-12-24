"""Download one webcam frame every 10 minutes (08:30-16:00, resort local time).

The camera address is not stored in this repository. Set it yourself, with the
operator's permission, as a strftime pattern:
    export CAMERA_URL="https://example.org/cam/%Y/%m/%d/%H-%M.jpg"
    export CAMERA_TZ="Europe/Paris"      # time zone used in the file names
"""
import argparse, datetime as dt, os, pathlib, time, urllib.error, urllib.request
from zoneinfo import ZoneInfo

LOCAL = ZoneInfo("America/Toronto")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=dt.date.fromisoformat)
    ap.add_argument("end", type=dt.date.fromisoformat)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("frames"))
    a = ap.parse_args()
    url, tz = os.environ["CAMERA_URL"], ZoneInfo(os.environ.get("CAMERA_TZ", "America/Toronto"))
    a.out.mkdir(exist_ok=True)
    day = a.start
    while day <= a.end:
        for slot in range(51, 97):
            t = dt.datetime(day.year, day.month, day.day, slot // 6, slot % 6 * 10, tzinfo=LOCAL)
            f = a.out / t.strftime("%Y-%m-%d_%H-%M.jpg")
            if f.exists():
                continue
            try:
                f.write_bytes(urllib.request.urlopen(t.astimezone(tz).strftime(url), timeout=20).read())
            except urllib.error.URLError as e:
                print("missing", f.name, e)
            time.sleep(0.2)  # be gentle with the server
        day += dt.timedelta(1)


if __name__ == "__main__":
    main()
