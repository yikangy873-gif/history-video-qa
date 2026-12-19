---
name: history-video-qa
description: Inspect local video shots with FFmpeg, make timestamped contact sheets and review black bars, motion, missing audio and suspected music. 适用于短视频分镜抽帧、选片、穿帮复核和重拍前后对照。
---

# 短视频分镜质检

从本技能所在目录运行命令。使用安装好 requirements.txt 的 Python、FFmpeg 和 ffprobe。输入为用户明确提供的本地视频或镜头目录，每个文件占一行。使用新的输出目录，不覆盖原片或旧报告。无需联网或上传任何视频。

1. 参考 README.md 检查运行环境。调用 `python scripts/video_qa.py "<输入>" -o "<新输出目录>" --compact`。
2. 先看 qa_grid_p1.jpg 和后续各页，再核对 qa_report.json 的 videos。默认抽五帧，长短素材会调整取样点。整部成片不会自动按镜头切分。
3. 标明文件名、具体取样时间和肉眼可见的问题。存疑时用 `--times 1.3,1.6,1.9,2.2,2.5` 等参数加密取样。抽帧之间的连续性需回放核实。
4. 区分自动预警与人工观察。标记 SUSPECT_BGM 时先确认是否允许配乐，未听过声音就注明待听。刻意留黑、快速运动、成片配乐等可能触发预警。
5. 输出 P0 必改、P1 建议和 PASS 三组结论。附拼图和报告路径，优先建议裁切可用段落或检查转场。不要自动删除、重拍或提交付费任务。
