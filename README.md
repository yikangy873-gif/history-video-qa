# history-video-qa

把一批短视频排成一张看样图。每条视频占一行，默认抽 5 帧，左上角标时间。适合分镜试拍、挑片和重拍前后对照。另存一份 JSON，列出黑边、画面变化和声音等需要回看的地方。

纯本地运行，不用登录，不用 API Key。输入为已经下载的视频。工具不会调用视频生成服务，也不会改动原片。

## 第一次跑

准备 Python 3.10 或更新版本，以及可以在终端调用的 [ffmpeg 和 ffprobe](https://ffmpeg.org/download.html)。macOS 用户如果已安装 Homebrew，可以运行 `brew install ffmpeg`。Linux 用户如遇中文文件名显示为方框，可以安装 Noto Sans CJK 字体。

```sh
git clone https://github.com/yikangy873-gif/history-video-qa.git
cd history-video-qa
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p shots
```

Windows PowerShell 可用 `py -m venv .venv` 和 `.\\.venv\\Scripts\\Activate.ps1` 创建并启用环境。

把几段视频放进 shots，例如 11.mp4、12.mp4、13.mp4。**每镜一个文件**。工具不会自动把整部片子切成分镜。支持 MP4、MOV、MKV、WebM，默认只读指定目录的第一层。

```sh
python scripts/video_qa.py shots -o reports --compact
```

打开 `reports/qa_grid_p1.jpg` 看第一张拼图，打开 `reports/qa_report.json` 查指标。默认每页 6 行，后续页按 p2、p3 顺延。换一批片子建议另选输出目录，避免同名报告被覆盖或旧页混入。

比如第一排 1.30 秒还是腾空，2.50 秒已经入水。想知道动作有没有断，单独再看这一秒多。

```sh
python scripts/video_qa.py shots/11.mp4 -o reports/detail --times 1.3,1.6,1.9,2.2,2.5
```

## 常用选项

| 选项 | 用途 |
| --- | --- |
| `--compact` | 拼图只标文件名和取样时间，完整指标保留在 JSON 中。去掉它可以直接在图上看预警 |
| `--only 11 12` | 按文件名前缀挑选，包含 11_v2 等版本。要精确选一条可直接传入文件路径 |
| `--exclude 11_v1` | 按文件名或不含扩展名的完整名称排除 |
| `--evenly` | 均匀取样，适合想多看结尾的短片 |
| `--per-page 3 --thumb-width 384` | 每页排 3 行，每格宽 384 像素 |
| `--workers 1` | 逐条处理，降低大分辨率视频占用的内存 |
| `--no-grid` | 只生成 JSON 和终端摘要 |

默认抽取第 0.2、1.3、2.5、3.7、4.8 秒。短于 4.95 秒按比例压缩，超过 8.5 秒改为全长均匀取样，0.3 秒及以下只取首帧。时间标记是请求取样点，具体画面由 FFmpeg 按源帧率解码。

## 怎么读结果

- **P0_FAIL** 优先检查黑边、圆角、无音轨、近乎无声或疑似配乐。默认针对带环境音、无需配乐的素材。有意静音或已经配乐的成片可能触发这些标记。
- **P1_WARN** 回看片段。MAD 衡量相邻采样画面的平均像素差。数值过低可能是静止镜头，过高可能是突然切镜，也可能只是水花或快速运动。音频峰值和开头静音也会提示。
- **PASS** 采样点没有触发规则。仍需回放看动作、转场和听声音。

声音分析依赖频谱特征，乐器、钟声、人声和环境声可能被混淆。指标只能帮你安排看片顺序。人物是否变脸、道具有没有穿帮、前后两镜是否叠出两条狗，都需要人来判断。

脚本运行成功时退出码为 0。需要批处理分流时，请读取 JSON 的 `p0_files`、`p1_files` 和 `videos`。分享报告前检查文件名和画面里是否含有私人信息。

## 作为 Skill 使用

仓库根目录包含 [SKILL.md](SKILL.md)。可把完整仓库放在支持该格式的助手的技能目录，或让助手从仓库根目录直接读 SKILL.md。脚本也可以独立运行。

## 测试与许可

`python -m unittest discover -s tests -v` 会在临时目录合成测试片段，检查抽帧、黑边、音频、拼图和报告。需要 FFmpeg。

本仓库代码按 [MIT](LICENSE) 许可发布。FFmpeg、NumPy、SciPy、Pillow 由使用者另行安装，各自遵循原项目的许可。
