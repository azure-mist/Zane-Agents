---
name: local-bilingual-subtitles
description: 用本机 Whisper 和 Ollama 为英语音视频生成中、英及双语 SRT，可选结合课件、笔记或粗稿逐段重转写。
---

# 本地双语字幕

适用于英语课程、录屏和讲座。新任务默认在视频同目录生成三份 SRT，可在播放器中独立切换：

| 字幕 | 文件示例 |
| --- | --- |
| 简体中文 | `lecture.zh.srt` |
| 英文 | `lecture.en.srt` |
| 中英双语（中文在上，英文在下） | `lecture.zh-en.srt` |

三份新字幕共用编号和时间码。Whisper 转录一次英文，本地 Ollama 的同一份中文译文用于中文和双语文件。翻译由本机工具完成。

视频目录只新增 SRT 和固定的 `字幕复核清单.md`。任务记录、日志、临时音频、缓存和归档统一在 `D:\AI\Workspaces\local-bilingual-subtitles\<科目>\`，不再在视频目录新建 `.subtitle-runs`。从视频祖先目录中的课程代码（如 AMA528）推断科目；无法推断时使用 `--subject '科目名'`。不同科目分开启动任务。

## 新任务开始前

先确认用户希望怎样使用辅助资料，再启动转写。用户尚未提供资料或表达选择时，一次问清：“这批录音只用原音，还是要提供课件、笔记、术语表或已有字幕？如果提供，请说明每份或每类资料适用于哪些录音，以及用来定位进度、提示英文术语、辅助翻译还是其他用途。” 等待答复。资料已给但用途不清时，只追问缺少的部分。明确只用原音、仅补译或已交代用途的，直接执行相应选择。仅供翻译的资料不启用课件辅助重转写。查询状态、续跑已有任务沿用原任务选择。

由主 agent 枚举用户选定的媒体，**每个视频或音频单独创建一个子 agent**，单文件也如此。分别交付一个媒体路径、输出约定、用户指定的辅助文件路径及用途；子 agent 按需读取与本文件有关的页码、章节或字幕区间，并独立负责识别、翻译、复核及报告。主 agent 汇总结果并协调本机 GPU 的使用，资料准备可并行，显存不足以并行时轮流推理。每个媒体使用独立 job；并发名额不足时分批创建。若宿主没有子 agent 工具，告知限制并让用户选择是否接受单 agent 执行。

用户选择课件辅助重转写时，子 agent 按[课件辅助重转写](references/course-context.md)生成该媒体的上下文计划并启用 `--course-context`。常规转写省略此参数。

## 字幕断句与数学记法

- 英文以 15 词左右为断句参考，每条最多 18 词。结合句末、逗号、从句和可识别的停顿选切口，短句可以单独成条。先切英文，再逐条翻译，双语字幕共用切分后的时间码。
- 优先让多词课程术语完整显示，例如把 `maximum likelihood estimation` 放在同一条。脚本识别常用统计和机器学习术语，也读取本次 `--glossary` 的英文词条。必要时把切口移到术语前后，18 词上限始终适用。
- 新转录的字幕按词级发音时间核对。词多而时间短时，脚本会截取附近音频再次识别。老师确实在 1 秒内说完 12 词就保留 1 秒；确认时间戳截掉了发音就校正起止点。与相邻字幕冲突的区间会列入复核清单。
- 讲者说 `small f` 或 `big F` 时，中英文都分别写 `f` 或 `F`。例如英文写 `Use f for the density and F for the distribution function.`，中文写“用 f 表示密度，用 F 表示分布函数。” 其他变量的大小写以原音和课程资料为准。
- 公式直接写成播放器可读的纯文本，如“令 f(x) = x^2。” 正文和公式间留空格，标点紧跟前文。省去 `$...$`、`$$...$$` 等数学定界符，金额中的美元符号照常保留。

## 调用

GitHub 版 1.5.0 首次使用时，把同目录的 `config.example.json` 复制为 `config.local.json`，按本机路径填写 workspace_root、model_path 和 Python 解释器。准备 openai-whisper、PyTorch、FFmpeg（含 ffprobe）和已加载目标翻译模型的本机 Ollama，再运行下方 doctor。下文 D 盘路径是 Windows 配置示例。

使用 `config.local.json` 中的 Python（本机为 `D:\AI\Envs\whisper\main\Scripts\python.exe`）执行本技能目录下 `scripts/subtitles.py`。用终端的参数列表或正确的 PowerShell 引号传递路径。

```powershell
& 'D:\AI\Envs\whisper\main\Scripts\python.exe' '<本技能目录>\scripts\subtitles.py' doctor
& 'D:\AI\Envs\whisper\main\Scripts\python.exe' '<本技能目录>\scripts\subtitles.py' start --input '视频或目录绝对路径' --recursive
& 'D:\AI\Envs\whisper\main\Scripts\python.exe' '<本技能目录>\scripts\subtitles.py' status --job '启动返回的 job 路径'
& 'D:\AI\Envs\whisper\main\Scripts\python.exe' '<本技能目录>\scripts\subtitles.py' resume --job 'job 路径'
```

1. 目录默认筛选 MP4，可用 `--extensions` 指定其他后缀；单个输入可直接传 WAV、M4A、MP3 等音频。技能批处理时每个子 agent 只传自己的媒体路径。常规任务默认跳过已有同名外挂字幕的媒体；辅助重转写默认生成带 `courseware` 标签的新轨，同标签已有字幕时跳过。
2. 首次运行或环境变更时运行 `doctor`。缺少工具、模型或遇到部署需求时，先读取 `D:\AI\Prompts\DeploymentPolicy.md`，不要自动安装或下载。
3. 使用 `start` 启动独立后台进程，记住返回的 `job` 和 PID。以 `status` 查询；有运行中的 worker 时不要重复启动。避免高频轮询，通常间隔 60–120 秒，用户询问时立即查询。
4. 收到新的用户消息后仍通过 `status` 判断任务是否运行。中断或失败时用原 job `resume`，保留检查点。
5. `NEEDS_REVIEW` 时用 `review --job ... --limit 12` 只读异常片段。仅当确需修复、补充术语或更换参数时，读取 [references/operations.md](references/operations.md)。不要重写整套脚本或无依据改动公式、人名。
6. `COMPLETE` 表示结构与文件检查通过，不等于逐句人工校对。报告 SRT 位置、字幕数量、固定复核清单链接、实际科目工作区和清理状态。

## 固定复核清单

每个源视频目录只维护一份 `字幕复核清单.md`；多次运行按视频更新，保留其他视频、相同提示的勾选和自动区域外的手写备注。清单包含科目工作区、任务记录链接、字幕编号、中英文和低置信度/阻断提示；无提示的视频也列出检查状态。

每条片段使用 Media Extended 区间引用：`[[视频的库内完整路径.mp4#t=开始秒数,结束秒数|可读时间范围]]`。自动查找 `.obsidian` 确定库根目录，使用库内路径避免同名视频歧义；库外视频使用同目录文件名。格式依据：[Media Extended 时间引用](https://mx.aidenlx.site/docs/v4/reference/hash-props)。

任务准备、待复核、失败和完成时更新清单。需重新生成时运行 `refresh-checklist --job '任务 JSON 路径'`，不重转录或翻译；运行中的任务应等待 worker 结束。全部视频已有字幕时仍返回 `SKIPPED`，不创建新任务或清单；已有任务可用上述命令更新清单。

## 节省对话 token

- 正常运行只读 CLI 的 JSON 摘要和最终报告摘要。不要把完整 SRT、Whisper JSON、数据库、处理日志或脚本源码送进对话上下文。
- 本地翻译使用独立单条字幕请求、关闭 thinking、短提示词和任务内缓存；不附加完整对话或相邻字幕，避免错位与反复生成。
- 用户可提供简短课程术语表 `--glossary '术语表.txt'`，每行写一对英文术语和中文译名，例如 `minimum cost flow network=最小费用流网络`。断句和翻译共用任务开始时读取的这一份词表。
- 用户明确要求补译现有英文时，才添加 `--reuse-english`，不重做 Whisper。仅在用户明确要求另做一套时使用 `--output-tag whisper`；该参数只检查此 tag 的字幕，输出不同文件名。

## 文件约束

脚本不修改源视频。科目工作区的 `runs/` 保存各次任务 JSON、简短日志、报告、归档及 `.work/` 检查点；`reviews/` 保存跨次合并清单的索引与锁。成功后自动清理该 job 的临时目录，失败或待复核保留检查点。不要删除整个科目工作区或清单索引，否则可能丢失续跑记录或其他批次的视频条目。技能本身和可复用脚本长期保留。

旧 `.subtitle-runs` 不在普通运行中自动移动或删除。用户要求迁移时，确认任务已完成、worker 停止，校验复制后再更新 job/report/work/log/archive 路径与清单；归档中的历史快照保持原样。保护视频和 SRT，不重做转录。
