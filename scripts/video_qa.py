#!/usr/bin/env python3
"""Generate contact sheets and a local QA report for short video clips.

Usage: python scripts/video_qa.py shots/ -o reports/
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import pathlib
import re
import subprocess
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import signal

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
FONT_CANDIDATES = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("C:/Windows/Fonts/msyh.ttc", 0),
    ("/System/Library/Fonts/PingFang.ttc", 0),
    ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
    ("/System/Library/Fonts/Supplemental/Songti.ttc", 1),
]


def natural_key(name: str) -> list[int | str]:
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path, idx in FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size, index=idx)
            except Exception:
                pass
    return ImageFont.load_default(size=size)


def ffprobe_meta(video_path: pathlib.Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-protocol_whitelist", "file,pipe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,duration:format=duration",
        "-of",
        "json",
        str(video_path.resolve()),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    if p.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {p.stderr.strip()[:200]}")
    data = json.loads(p.stdout)
    streams = data.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not v_streams:
        raise ValueError(f"{video_path.name} 没有可读取的视频流")
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    dur = float(data.get("format", {}).get("duration") or 0.0)
    w = h = 0
    fps = 0.0
    vcodec = ""
    if v_streams:
        vs = v_streams[0]
        w = int(vs.get("width") or 0)
        h = int(vs.get("height") or 0)
        vcodec = str(vs.get("codec_name") or "")
        fr = vs.get("avg_frame_rate") or vs.get("r_frame_rate") or "0/1"
        if "/" in str(fr):
            num, den = str(fr).split("/", 1)
            fps = round(float(num) / max(float(den), 1.0), 2)
        else:
            fps = round(float(fr), 2)
        if dur <= 0 and vs.get("duration"):
            dur = float(vs["duration"])
    return {
        "width": w,
        "height": h,
        "fps": fps,
        "duration_s": round(dur, 3),
        "video_codec": vcodec,
        "has_audio": bool(a_streams),
    }


def resolve_sample_times(duration_s: float, raw_times: list[float], evenly: bool) -> list[float]:
    if duration_s <= 0.3:
        return [0.0]
    safe_end = max(0.05, duration_s - 0.12)
    defaults = raw_times == [0.2, 1.3, 2.5, 3.7, 4.8]
    if evenly or (duration_s > 8.5 and defaults):
        n = max(2, len(raw_times))
        start = min(0.2, safe_end * 0.05)
        return [round(float(t), 2) for t in np.linspace(start, safe_end, n)]
    if duration_s < 4.95 and defaults:
        scale = safe_end / 4.8
        return [round(max(0.05, min(safe_end, t * scale)), 2) for t in raw_times]
    return [round(max(0.05, min(safe_end, t)), 2) for t in raw_times]


def extract_frame_rgb(video_path: pathlib.Path, ts: float) -> Image.Image:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-protocol_whitelist", "file,pipe",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{ts:.3f}",
        "-i",
        str(video_path.resolve()),
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    raw = subprocess.check_output(cmd, timeout=25)
    if not raw:
        raise ValueError(f"{ts:.2f}s 没有可读取的帧，请用 --times 指定更早的时间")
    return Image.open(io.BytesIO(raw)).convert("RGB")


def detect_bars_and_corners(arr: np.ndarray) -> tuple[tuple[int, int, int, int], bool]:
    """检测上下左右纯黑遮幅像素，以及四角是否出现纯黑圆角片门框。"""
    h, w, _ = arr.shape
    r_m, r_s = arr.mean(axis=(1, 2)), arr.std(axis=(1, 2))
    c_m, c_s = arr.mean(axis=(0, 2)), arr.std(axis=(0, 2))
    is_black_row = (r_m < 2.0) & (r_s < 2.0)
    is_black_col = (c_m < 2.0) & (c_s < 2.0)
    tb = int(next((i for i, b in enumerate(is_black_row) if not b), h))
    bb = int(next((i for i, b in enumerate(is_black_row[::-1]) if not b), h))
    lb = int(next((i for i, b in enumerate(is_black_col) if not b), w))
    rb = int(next((i for i, b in enumerate(is_black_col[::-1]) if not b), w))

    # 检查四角 8x8 块是否同时纯黑而紧邻内侧显著更亮（圆角边框特征）
    rounded = False
    if max(tb, bb, lb, rb) <= 2 and h >= 100 and w >= 100:
        cs = 8
        corners = [
            arr[:cs, :cs],
            arr[:cs, w - cs :],
            arr[h - cs :, :cs],
            arr[h - cs :, w - cs :],
        ]
        inners = [
            arr[cs * 2 : cs * 4, cs * 2 : cs * 4],
            arr[cs * 2 : cs * 4, w - cs * 4 : w - cs * 2],
            arr[h - cs * 4 : h - cs * 2, cs * 2 : cs * 4],
            arr[h - cs * 4 : h - cs * 2, w - cs * 4 : w - cs * 2],
        ]
        c_black = all(c.mean() < 1.2 and c.std() < 1.2 for c in corners)
        i_lit = sum(1 for inn in inners if inn.mean() > 8.0) >= 3
        rounded = bool(c_black and i_lit)

    return (tb, bb, lb, rb), rounded


def analyze_audio(video_path: pathlib.Path, has_audio: bool) -> dict[str, Any]:
    if not has_audio:
        return {
            "has_audio": False,
            "mean_db": None,
            "max_db": None,
            "lead_silence_ms": None,
            "tail_silence_ms": None,
            "bgm_score": 0.0,
            "bgm_suspect": False,
        }

    sr = 16000
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-protocol_whitelist", "file,pipe",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path.resolve()),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-",
    ]
    raw = subprocess.check_output(cmd, timeout=30)
    samples = np.frombuffer(raw, dtype=np.float32)
    if samples.size < 160:
        return {
            "has_audio": True,
            "mean_db": -99.0,
            "max_db": -99.0,
            "lead_silence_ms": int(samples.size * 1000 / sr),
            "tail_silence_ms": int(samples.size * 1000 / sr),
            "bgm_score": 0.0,
            "bgm_suspect": False,
        }

    eps = 1e-10
    rms = float(np.sqrt(np.mean(samples**2) + eps))
    peak = float(np.max(np.abs(samples)) + eps)
    mean_db = round(20.0 * math.log10(rms), 1)
    max_db = round(20.0 * math.log10(peak), 1)

    # 10ms 窗口计算首尾静音缝（阈值 -52 dBFS）
    win = sr // 100  # 160 samples = 10ms
    n_win = samples.size // win
    frames = samples[: n_win * win].reshape(n_win, win)
    win_rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1) + eps))
    thresh_db = -52.0
    non_silent = np.where(win_rms_db > thresh_db)[0]
    if non_silent.size == 0:
        lead_ms = int(n_win * 10)
        tail_ms = int(n_win * 10)
    else:
        lead_ms = int(non_silent[0] * 10)
        tail_ms = int((n_win - 1 - non_silent[-1]) * 10)

    # STFT 窄带多谐波持续性 + 音高切换度分析（粗略标记可能的旋律或固定音高）
    bgm_score = 0.0
    sustained_s = 0.0
    tonal_ratio = 0.0
    pitch_mobility = 0.0
    max_chord_change = 0.0
    bgm_level = "none"  # none | tonal_check | bgm_p0
    if samples.size >= 2048 and mean_db > -65.0:
        nperseg = 2048
        noverlap = 1536  # hop = 512 (32ms)
        freqs, times, zxx = signal.stft(samples, fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
        mag_db = 20.0 * np.log10(np.abs(zxx) + 1e-9)
        band = (freqs >= 120.0) & (freqs <= 2400.0)
        band_freqs = freqs[band]
        band_db = mag_db[band, :]  # shape: (F, T)
        band_lin = np.abs(zxx[band, :]) ** 2
        frame_energy_db = 10.0 * np.log10(np.mean(band_lin, axis=0) + 1e-12)
        active = frame_energy_db > max(float(np.percentile(frame_energy_db, 50)) - 14.0, -72.0)

        if np.sum(active) >= 8:
            # 沿频率轴中值滤波估噪声基底（约 140Hz 宽）
            baseline = signal.medfilt(band_db, kernel_size=(19, 1))
            prom = band_db - baseline  # 局部窄带突出度 (dB)

            # 统计每帧独立显著窄带音调峰数量（局部极大值且突出度 > 13.5 dB）
            is_local_max = np.zeros_like(prom, dtype=bool)
            is_local_max[1:-1, :] = (prom[1:-1, :] > prom[:-2, :]) & (prom[1:-1, :] >= prom[2:, :])
            strong_peaks = is_local_max & (prom > 13.5)

            n_peaks = np.sum(strong_peaks, axis=0)
            multi_tonal = active & (n_peaks >= 2)
            rich_tonal = active & (n_peaks >= 3)

            active_cnt = int(np.sum(active))
            tonal_ratio = float(np.sum(multi_tonal)) / max(active_cnt, 1)
            rich_ratio = float(np.sum(rich_tonal)) / max(active_cnt, 1)

            hop_s = (nperseg - noverlap) / sr
            max_run = 0
            cur_run = 0
            gap = 0
            for flag in multi_tonal:
                if flag:
                    cur_run += 1
                    gap = 0
                    if cur_run > max_run:
                        max_run = cur_run
                else:
                    gap += 1
                    if gap > 2:
                        cur_run = 0
            sustained_s = round(max_run * hop_s, 2)

            # 按 ~0.38s 窗口追踪前 4 强窄带峰频率集合，计算跨窗音高切换度（旋律/和弦变动特征）
            step = 12
            win_peaks: list[list[float]] = []
            for k in range(0, prom.shape[1] - step + 1, step):
                seg = prom[:, k : k + step].mean(axis=1)
                lm = (seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]) & (seg[1:-1] > 11.0)
                idxs = np.where(lm)[0] + 1
                if idxs.size >= 2:
                    top_idx = sorted(idxs, key=lambda i: float(seg[i]), reverse=True)[:4]
                    win_peaks.append(sorted(float(band_freqs[i]) for i in top_idx))
            changes: list[float] = []
            for a_set, b_set in zip(win_peaks, win_peaks[1:]):
                matched = sum(1 for fa in a_set if any(abs(fa - fb) <= 20.0 for fb in b_set))
                union = len(a_set) + len(b_set) - matched
                changes.append(1.0 - matched / max(union, 1))
            if changes:
                pitch_mobility = round(float(np.mean(changes)), 3)
                max_chord_change = round(float(np.max(changes)), 3)

            peak_prom_mean = float(np.mean(prom[strong_peaks])) if np.any(strong_peaks) else 0.0
            raw_score = (
                tonal_ratio * 55.0
                + rich_ratio * 35.0
                + min(sustained_s / 2.5, 1.0) * 25.0
                + max(0.0, (peak_prom_mean - 13.5) * 1.5)
            )
            bgm_score = round(min(100.0, raw_score), 1)
            has_sustained_tonal = (
                (tonal_ratio >= 0.42 and sustained_s >= 1.2)
                or (rich_ratio >= 0.30 and sustained_s >= 1.0)
                or bgm_score >= 62.0
            )
            if has_sustained_tonal:
                # 明显音高/和弦切换（如 Am->G->D5）或超长多音调旋律直接判 P0；固定泛音（如单口古钟）标 P1 提示人工复核
                if max_chord_change >= 0.85 or (sustained_s >= 3.8 and pitch_mobility >= 0.30):
                    bgm_level = "bgm_p0"
                else:
                    bgm_level = "tonal_check"

    return {
        "has_audio": True,
        "mean_db": mean_db,
        "max_db": max_db,
        "lead_silence_ms": lead_ms,
        "tail_silence_ms": tail_ms,
        "bgm_score": bgm_score,
        "bgm_tonal_ratio": round(tonal_ratio, 3),
        "bgm_sustained_s": sustained_s,
        "pitch_mobility": pitch_mobility,
        "max_chord_change": max_chord_change,
        "bgm_level": bgm_level,
        "bgm_suspect": bgm_level == "bgm_p0",
    }


def inspect_one_video(
    video_path: pathlib.Path,
    raw_times: list[float],
    evenly: bool,
    mad_low: float,
    mad_high: float,
    thumb_width: int = 360,
) -> tuple[dict[str, Any], list[tuple[float, Image.Image]]]:
    meta = ffprobe_meta(video_path)
    times = resolve_sample_times(meta["duration_s"], raw_times, evenly)

    frames_with_ts: list[tuple[float, Image.Image]] = []
    worst_bars = [0, 0, 0, 0]
    any_rounded = False
    small_arrays: list[np.ndarray] = []
    mid_luma: dict[str, float] = {}

    for idx, ts in enumerate(times):
        im = extract_frame_rgb(video_path, ts)
        arr = np.array(im, dtype=np.float32)
        bars, rounded = detect_bars_and_corners(arr)
        for k in range(4):
            if bars[k] > worst_bars[k]:
                worst_bars[k] = bars[k]
        if rounded:
            any_rounded = True

        # 缩略用于快速 MAD 计算
        sm = np.array(im.resize((320, 180), Image.Resampling.BILINEAR), dtype=np.float32)
        small_arrays.append(sm)

        if idx == len(times) // 2:
            luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            mid_luma = {
                "mean": round(float(luma.mean()), 1),
                "p05": round(float(np.percentile(luma, 5)), 1),
                "p95": round(float(np.percentile(luma, 95)), 1),
                "dark_pct": round(float(np.mean(luma < 25.0) * 100.0), 1),
            }

        if thumb_width:
            im.thumbnail((thumb_width, thumb_width * 2), Image.Resampling.LANCZOS)
            frames_with_ts.append((ts, im))

    mad_steps: list[float] = []
    for i in range(len(small_arrays) - 1):
        diff = float(np.mean(np.abs(small_arrays[i + 1] - small_arrays[i])))
        mad_steps.append(round(diff, 2))
    avg_mad = round(float(np.mean(mad_steps)), 2) if mad_steps else 0.0
    max_mad = round(float(max(mad_steps)), 2) if mad_steps else 0.0

    audio = analyze_audio(video_path, meta["has_audio"])

    p0_issues: list[str] = []
    p1_issues: list[str] = []

    if max(worst_bars) > 2:
        p0_issues.append(f"BLACK_BARS({tuple(worst_bars)})")
    if any_rounded:
        p0_issues.append("ROUNDED_CORNER_FRAME")
    if not audio["has_audio"]:
        p0_issues.append("NO_AUDIO")
    elif audio["mean_db"] is not None and audio["mean_db"] < -68.0:
        p0_issues.append(f"DEAD_SILENT({audio['mean_db']}dB)")
    if audio.get("bgm_level") == "bgm_p0":
        p0_issues.append(
            f"SUSPECT_BGM(score={audio['bgm_score']},sust={audio['bgm_sustained_s']}s,chg={audio['max_chord_change']})"
        )
    elif audio.get("bgm_level") == "tonal_check":
        p1_issues.append(
            f"TONAL_AUDIO_CHECK(score={audio['bgm_score']},sust={audio['bgm_sustained_s']}s,chg={audio['max_chord_change']})"
        )

    if max_mad > mad_high:
        p1_issues.append(f"HIGH_MAD_JUMP({max_mad})")
    if avg_mad < mad_low and meta["duration_s"] >= 2.0:
        p1_issues.append(f"LOW_MAD_STILL({avg_mad})")
    if audio["has_audio"] and audio["max_db"] is not None and audio["max_db"] > -0.3:
        p1_issues.append(f"CLIPPING({audio['max_db']}dB)")
    if audio["has_audio"] and audio["lead_silence_ms"] is not None and audio["lead_silence_ms"] > 60:
        p1_issues.append(f"LEAD_SILENCE({audio['lead_silence_ms']}ms)")

    verdict = "P0_FAIL" if p0_issues else ("P1_WARN" if p1_issues else "PASS")

    record = {
        "name": video_path.name,
        "verdict": verdict,
        "p0": p0_issues,
        "p1": p1_issues,
        "meta": meta,
        "sample_times": times,
        "max_bars": {"top": worst_bars[0], "bottom": worst_bars[1], "left": worst_bars[2], "right": worst_bars[3]},
        "rounded_corner": any_rounded,
        "mad": {"avg": avg_mad, "max": max_mad, "steps": mad_steps},
        "mid_luma": mid_luma,
        "audio": audio,
    }
    return record, frames_with_ts


def render_qa_grid_pages(
    results: list[tuple[dict[str, Any], list[tuple[float, Image.Image]]]],
    out_target: pathlib.Path,
    per_page: int,
    thumb_w: int,
    compact: bool = False,
) -> list[pathlib.Path]:
    font_hdr = load_font(30 if compact else 20)
    font_ts = load_font(23 if compact else 16)
    gap = 8
    header_h = 56 if compact else 34
    pad = 14
    saved_paths: list[pathlib.Path] = []

    single_file_out = out_target.suffix.lower() in {".jpg", ".jpeg", ".png"}
    if not single_file_out:
        out_target.mkdir(parents=True, exist_ok=True)
    else:
        out_target.parent.mkdir(parents=True, exist_ok=True)

    total_pages = max(1, math.ceil(len(results) / per_page))
    for page_idx in range(total_pages):
        chunk = results[page_idx * per_page : (page_idx + 1) * per_page]
        if not chunk:
            continue

        # 以第一条视频的宽高比和帧数确定网格尺寸
        n_cols = max(len(frames) for _, frames in chunk)
        first_im = chunk[0][1][0][1]
        thumb_h = max(90, round(thumb_w * first_im.height / max(first_im.width, 1)))
        row_h = header_h + thumb_h + pad
        canvas_w = pad * 2 + n_cols * thumb_w + (n_cols - 1) * gap
        canvas_h = pad + len(chunk) * row_h

        canvas = Image.new("RGB", (canvas_w, canvas_h), (22, 24, 28))
        draw = ImageDraw.Draw(canvas)

        for r_idx, (rec, frames) in enumerate(chunk):
            y0 = pad + r_idx * row_h
            verdict = rec["verdict"]
            if verdict == "P0_FAIL":
                bar_bg = (138, 34, 34)
            elif verdict == "P1_WARN":
                bar_bg = (132, 92, 22)
            else:
                bar_bg = (30, 88, 56)

            if compact:
                draw.rectangle([pad, y0 + 9, pad + 6, y0 + header_h - 14], fill=(245, 184, 95))
            else:
                draw.rectangle([pad, y0, canvas_w - pad, y0 + header_h - 2], fill=bar_bg)

            bars = rec["max_bars"]
            bars_txt = f"({bars['top']},{bars['bottom']},{bars['left']},{bars['right']})"
            aud = rec["audio"]
            vol_txt = f"{aud['mean_db']}/{aud['max_db']}dB" if aud["has_audio"] else "NO_AUDIO"
            issues = rec["p0"] + rec["p1"]
            issue_txt = " | " + ", ".join(issues) if issues else ""
            hdr = (
                f"[{verdict}] {rec['name']}  {rec['meta']['width']}x{rec['meta']['height']} "
                f"{rec['meta']['duration_s']:.2f}s | bars={bars_txt} | "
                f"MAD={rec['mad']['avg']}(max {rec['mad']['max']}) | "
                f"Luma={rec['mid_luma'].get('mean', '-')}(p95={rec['mid_luma'].get('p95', '-')}) | "
                f"Vol={vol_txt} | BGM={aud['bgm_score']}{issue_txt}"
            )
            if compact:
                hdr = pathlib.Path(rec["name"]).stem
            max_text_w = canvas_w - pad * 2 - 22
            hdr_font = font_hdr
            if hdr_font.getlength(hdr) > max_text_w:
                for fs in (17, 15, 13):
                    cand = load_font(fs)
                    if cand.getlength(hdr) <= max_text_w:
                        hdr_font = cand
                        break
                else:
                    hdr_font = load_font(13)
            while hdr and hdr_font.getlength(hdr) > max_text_w:
                hdr = hdr[:-1]
            draw.text((pad + (21 if compact else 10), y0 + 6), hdr, fill=(246, 244, 238), font=hdr_font)

            fy = y0 + header_h
            for c_idx, (ts, im) in enumerate(frames):
                fx = pad + c_idx * (thumb_w + gap)
                thumb = ImageOps.pad(im, (thumb_w, thumb_h), method=Image.Resampling.LANCZOS, color=(22, 24, 28))
                canvas.paste(thumb, (fx, fy))
                # 左上角标记取帧时间
                ts_txt = f"{ts:.2f}s"
                bx = draw.textbbox((0, 0), ts_txt, font=font_ts)
                tw, th = bx[2] - bx[0] + 10, bx[3] - bx[1] + 6
                draw.rectangle([fx + 4, fy + 4, fx + 4 + tw, fy + 4 + th], fill=(12, 12, 16))
                draw.text((fx + 9 - bx[0], fy + 7 - bx[1]), ts_txt, fill=(245, 240, 224), font=font_ts)

        if single_file_out and total_pages == 1:
            out_path = out_target
        elif single_file_out:
            out_path = out_target.with_name(f"{out_target.stem}_p{page_idx + 1}{out_target.suffix}")
        else:
            out_path = out_target / f"qa_grid_p{page_idx + 1}.jpg"

        if out_path.suffix.lower() == ".png":
            canvas.save(out_path, format="PNG")
        else:
            canvas.save(out_path, format="JPEG", quality=90, optimize=True)
        saved_paths.append(out_path)

    return saved_paths


def collect_videos(inputs: list[str], only: list[str] | None, exclude: list[str] | None) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    for raw in inputs:
        p = pathlib.Path(raw)
        if not p.exists():
            sys.exit(f"找不到路径: {raw}")
        if p.is_file():
            if p.suffix.lower() in VIDEO_EXTS:
                found.append(p)
        else:
            vids = [
                f
                for f in p.iterdir()
                if f.is_file() and f.suffix.lower() in VIDEO_EXTS and not f.name.startswith(".")
            ]
            vids.sort(key=lambda x: natural_key(x.name))
            found.extend(vids)

    if only:
        only_set = {s.strip() for s in only}
        found = [v for v in found if v.stem in only_set or v.name in only_set or any(v.stem.startswith(o) for o in only_set)]
    if exclude:
        ex_set = {s.strip() for s in exclude}
        found = [v for v in found if v.stem not in ex_set and v.name not in ex_set]
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description="短视频抽帧、拼图与音画检查工具")
    ap.add_argument("inputs", nargs="+", help="视频目录或单个/多个视频文件路径")
    ap.add_argument("-o", "--output", required=True, help="输出目录（推荐）或单图路径（.jpg/.png）")
    ap.add_argument("--times", default="0.2,1.3,2.5,3.7,4.8", help="抽帧时间点（逗号分隔，默认 0.2,1.3,2.5,3.7,4.8）")
    ap.add_argument("--evenly", action="store_true", help="忽略固定秒数，按视频全长均匀抽取 5 帧")
    ap.add_argument("--only", nargs="*", help="仅检查指定文件名/前缀，如 01 05 12")
    ap.add_argument("--exclude", nargs="*", help="排除指定文件名/stem")
    ap.add_argument("--per-page", type=int, default=6, help="每页拼图最多包含的镜头行数（默认 6）")
    ap.add_argument("--thumb-width", type=int, default=360, help="单帧缩略图宽度（默认 360px）")
    ap.add_argument("--mad-low", type=float, default=4.5, help="疑似僵硬活照片的 MAD 均值预警下限（默认 4.5）")
    ap.add_argument("--mad-high", type=float, default=32.0, help="疑似镜内切镜/叠化的单步 MAD 预警上限（默认 32.0）")
    ap.add_argument("--workers", type=int, default=4, help="并发分析线程数（默认 4）")
    ap.add_argument("--compact", action="store_true", help="拼图只标文件名和时间点，详细指标仍写入 JSON")
    ap.add_argument("--no-grid", action="store_true", help="仅输出 JSON 与终端体检表，不生成拼图")
    args = ap.parse_args()

    for binary in ("ffmpeg", "ffprobe"):
        if not shutil.which(binary):
            ap.error(f"找不到 {binary}，请安装 FFmpeg 并检查 PATH")
    if min(args.per_page, args.workers) < 1 or args.thumb_width < 96:
        ap.error("页数和线程数必须为正数，缩略图宽度至少为 96")
    try:
        raw_times = [float(x.strip()) for x in args.times.split(",") if x.strip()]
    except ValueError:
        ap.error("--times 需要逗号分隔的非负秒数")
    if not raw_times or any(not math.isfinite(t) or t < 0 for t in raw_times):
        ap.error("--times 需要至少一个有效的非负秒数")
    videos = collect_videos(args.inputs, args.only, args.exclude)
    if not videos:
        sys.exit("未找到可检视频文件。")

    results_map: dict[int, tuple[dict[str, Any], list[tuple[float, Image.Image]]]] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(videos)))) as ex:
        futs = {
            ex.submit(inspect_one_video, v, raw_times, args.evenly, args.mad_low, args.mad_high, 0 if args.no_grid else args.thumb_width): i
            for i, v in enumerate(videos)
        }
        for fut in as_completed(futs):
            idx = futs[fut]
            try:
                results_map[idx] = fut.result()
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                sys.exit(f"无法检查 {videos[idx].name}，请核对媒体文件。{exc}")

    ordered = [results_map[i] for i in range(len(videos))]
    records = [r for r, _ in ordered]

    out_target = pathlib.Path(args.output)
    out_target.parent.mkdir(parents=True, exist_ok=True)
    grid_paths: list[pathlib.Path] = []
    if not args.no_grid:
        grid_paths = render_qa_grid_pages(ordered, out_target, args.per_page, args.thumb_width, args.compact)

    if out_target.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        report_path = out_target.with_name(out_target.stem + "_report.json")
    else:
        out_target.mkdir(parents=True, exist_ok=True)
        report_path = out_target / "qa_report.json"

    p0_list = [r["name"] for r in records if r["verdict"] == "P0_FAIL"]
    p1_list = [r["name"] for r in records if r["verdict"] == "P1_WARN"]
    pass_list = [r["name"] for r in records if r["verdict"] == "PASS"]

    summary = {
        "total": len(records),
        "p0_fail_count": len(p0_list),
        "p1_warn_count": len(p1_list),
        "pass_count": len(pass_list),
        "p0_files": p0_list,
        "p1_files": p1_list,
        "grid_images": [p.name for p in grid_paths],
        "videos": records,
    }
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 终端汇总输出
    print(f"\n=== 共检查 {len(records)} 条视频 ===")
    for r in records:
        b = r["max_bars"]
        bt = f"({b['top']},{b['bottom']},{b['left']},{b['right']})"
        m = r["mad"]
        a = r["audio"]
        vt = f"{a['mean_db']}/{a['max_db']}" if a["has_audio"] else "NONE"
        iss = ", ".join(r["p0"] + r["p1"]) or "-"
        res = f"{r['meta']['width']}x{r['meta']['height']}"
        print(f"{r['verdict']}  {r['name']}  {res}  {r['meta']['duration_s']:.2f}s  "
              f"bars={bt}  MAD={m['avg']}/{m['max']}  audio={vt}  {iss}")
    print(f"PASS: {len(pass_list)} | P1_WARN: {len(p1_list)} | P0_FAIL: {len(p0_list)}")
    print(f"JSON 报告: {report_path}")
    for gp in grid_paths:
        print(f"拼图:  {gp}")


if __name__ == "__main__":
    main()
