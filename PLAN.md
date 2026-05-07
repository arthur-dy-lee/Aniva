# Aniva — 本地开源 txt → 视频 Pipeline 方案

> 输入：txt 剧本
> 输出：成片视频（纯 AI 生成 / 自有素材库剪辑 / 两者混合）
> 硬件：RTX 5090 (32GB) + RTX 4080 (16GB) + 196GB DDR
> 信息时效：2025H2 – 2026Q2

---

## 0. 总体架构

**核心判断**：开源生态里**没有任何端到端项目能直接做"剧本 → 剧情片"**（MoneyPrinterTurbo / NarratoAI / ShortGPT 都只能做"主题词 → 短视频"）。必须自己当架构师，**ComfyUI 当渲染服务，Python 当大脑**。

```
[Python 编排器 (主控)]
   ├─ LLM 调用 (Qwen3 via vllm)：剧本 → 镜头表 JSON
   ├─ 素材库检索 (SigLIP2 + Qdrant)
   ├─ ComfyUI HTTP API 调用：T2I / I2V / Phantom / FLF2V workflow
   ├─ TTS 生成 (CosyVoice / IndexTTS-2)
   ├─ 对口型 (LatentSync workflow)
   └─ ffmpeg 合成、加 BGM、烧字幕
```

ComfyUI 当作"无状态的 GPU 渲染服务"，主控逻辑放 Python，可重入、可断点续跑、可批量。

---

## 1. 剧本 → 分镜（Script → Storyboard）

### 首选
**Qwen3-30B-A3B-Thinking-2507** 本地部署（4080 上 4-bit 量化 ~18GB，MoE 激活仅 3B 极快）。
**用途纯文本 LLM**——只负责"读 txt → 输出结构化 JSON 镜头表"，不涉及图像。

### 输出结构（四张表）
- **人物表 (Character Bible)**：name / 外貌 token / 服装 token / 参考图路径 / LoRA 触发词
- **场景表 (Scene Bible)**：location / 光线 / 色调 / 镜头氛围
- **镜头表 (Shot List)**：shot_id / 角色 ID / 场景 ID / 镜头类型（特写/中景/全景/运镜）/ T2I prompt / I2V prompt / 时长 / 台词 / 情绪 / 音效 hint
- **音轨表 (Audio Cues)**：BGM / SFX / 旁白 / 对白

让 LLM 输出 JSON 而非 Markdown，下游直接消费。

### 关键技巧
**人物 token 化**：人物表里固定一句 token 串（如 `char_lin: short black hair, red jacket, scar on left cheek`），镜头 prompt 只引用 `{char_lin}`，避免逐镜重写造成风格漂移。

### 备选
- DeepSeek-V3.1（更强，显存吃紧需 offload）
- GLM-4.5-Air

---

## 2. 角色一致性（核心难点）

### 三段式方案（强烈推荐）
| 层 | 工具 | 投入 | 一致性强度 |
|---|---|---|---|
| 关键帧锁脸 | **PuLID-FLUX / InstantID** | 0（1 张参考图） | 面部 80% |
| 角色锁脸+服装+体型 | **角色 LoRA**（自训） | 中（10–30 张图，1–4h） | 95% |
| 视频内动作一致 | **Wan 2.2 视频 LoRA** | 高（5090 本地可训） | 视频帧间稳定 |
| 多主角同框 | **Phantom-Wan-14B** | 0（zero-shot） | 多主体最强 |

### 关键认知
- PuLID 只锁脸**不锁服装**，配 LoRA 才能整体一致
- 单一方案都不够，**LoRA + PuLID + Phantom 三段式叠用**
- ConsiStory / StoryDiffusion 论文热闹但工程不稳定，不作主路径

---

## 3. 文生图（关键帧）

| 模型 | 商用 license | 优势 | 劣势 |
|---|---|---|---|
| **Qwen-Image 2512** | **Apache 2.0 ✅** | 中文文字渲染最强、人物真实感、商用首选 | 模型 40GB+ 需 GGUF Q8 |
| **FLUX.1-dev** | **非商用 ❌**（Black Forest Labs 商用授权要付费） | 细节、光影、LoRA 生态最成熟 | 商用要购买 license |
| **FLUX.1-schnell** | Apache 2.0 ✅ | 可商用 | 质量比 dev 差一截 |
| **HiDream-I1** | — | 质量好 | LoRA 生态薄 |
| **SD 3.5 Large** | Stability Community（<100万美元免费商用） | 中规中矩 | 被 FLUX/Qwen 夹击 |

### 选型规则
- **商用项目** → Qwen-Image
- **个人/研究** → FLUX.1-dev
- **关键帧里要含中文文字（招牌、海报、字幕）** → Qwen-Image 必选

---

## 4. 视频生成（核心）

### Wan 2.2 14B 显存对照（重要！）

| 精度 | 模型权重 | + UMT5 + VAE + 激活 | 实际占用 | 5090 (32G) | 4080 (16G) |
|---|---|---|---|---|---|
| FP16 全量 | 28GB | + 22GB UMT5 | **65–80GB** | ❌ | ❌ |
| FP8 | 14GB | + offload | 35–45GB | 边界，需 offload | ❌ |
| **GGUF Q6_K** | ~12GB | UMT5 offload 到 RAM | **24–28GB** | ✅ **主流** | ❌ |
| **GGUF Q5_K_M** | ~10GB | 同上 | **20–24GB** | ✅ | 边界 |
| GGUF Q4 | ~8GB | 同上 | 16–20GB | ✅ | ✅ |

**实战**：5090 用 Q5_K_M / Q6_K，质量损失肉眼几乎不可见。

### 模型选型
| 模型 | License | 推荐场景 |
|---|---|---|
| **Wan 2.2 I2V-A14B GGUF** | Apache 2.0 ✅ | **主力**，关键帧驱动 |
| Wan 2.2 T2V-A14B | Apache 2.0 ✅ | 备份方案，一致性弱于 I2V |
| Wan 2.2 5B | Apache 2.0 ✅ | 4080 副流程 |
| Phantom-Wan-14B | Apache 2.0 ✅ | 多角色同框（zero-shot） |
| Wan 2.2 FLF2V | Apache 2.0 ✅ | 跨镜头首尾帧衔接 |
| LTX-Video 2.3 | 商用友好 | 速度优势（5.7× Wan），质量略弱 |
| HunyuanVideo I2V | Tencent Community（有限制） | 电影感强，5090 边界 |

### 实战配置
- 720p × 81 帧（约 5s @16fps）：稳定可跑
- 1080p：基本只能 Q4 + 大量 offload
- **推荐做法**：720p 出片 → 离线超分 1080p/4K（Topaz Astra / SeedVR）

### 关键坑
- 高动作幅度容易脸崩 → 低 CFG (3.5–5)、多次重抽
- 多人物场景 Wan 容易"角色融合" → 必须用 Phantom 或区域 prompt
- GGUF 在 ComfyUI 里更省显存且兼容性好——**优先 GGUF 而非 FP8**

---

## 5. 视频内 / 跨镜头一致性

四套机制叠用：
1. **同一关键帧驱动 I2V**（最强、第一道防线）：所有同一角色的镜头都从同一组 T2I 关键帧出发
2. **Wan 2.2 角色 LoRA**：主角额外训一份视频 LoRA，I2V 推理时叠上
3. **Phantom-Wan 多主体参考**：双人/多人镜头，多个角色参考图 concat 喂入
4. **跨镜头 FLF2V**：镜头 A 末帧 + 镜头 B 首帧作首尾帧约束（或用 VACE 做姿态迁移）

---

## 6. 语音 TTS

| 工具 | 优势 | 劣势 | License |
|---|---|---|---|
| **CosyVoice 2.5** | 中文 CER 0.81%，情感控制，跨语言克隆 | — | Apache 2.0 ✅ |
| **IndexTTS-2** | **精确时长控制 + 字级时间戳**，工业向 | 情感弱于 CosyVoice | Apache 2.0 ✅ |
| F5-TTS | 极轻量（3GB） | 情感稍弱 | MIT ✅ |
| GPT-SoVITS | 5 秒克隆 | 工程化弱 | MIT ✅ |
| Spark-TTS / Fish-Speech | 各有特色 | 被 CosyVoice 3 盖过 | — |

### 选型
- **首选 CosyVoice 2.5**：中文质量第一
- **如需严格字幕对齐 → IndexTTS-2**：原生输出时间戳，省一道 forced alignment

---

## 7. 对口型 / 数字人

### 后期对口型（已生成视频上做 lip-sync）
| 工具 | 嘴型准度 | 身份保持 | 速度 | 显存 |
|---|---|---|---|---|
| **LatentSync 1.5** | 高 | 高 | 中 | ~10GB | **首选** |
| MuseTalk | 中高 | 中 | **快** | ~8GB | 实时/批量 |
| EchoMimic V2 | 中 | 中 | 中 | ~12GB | **支持半身手势** |
| Sonic | 中 | 中 | 中 | ~12GB | — |
| Hallo3 | 中高 | 中 | 慢 | ~16GB | DiT 路线 |
| Wav2Lip | 最准嘴型 | 脸糊 | 极快 | ~3GB | baseline |

### 一步到位音频驱动数字人
- **HunyuanVideo-Avatar (2025-05 开源)**：单图 + 音频 → 全身数字人，目前开源最强
- **OmniHuman-1（字节）**：截至 2026Q1 仅论文+demo，**未真正开源**

### 集成方式
```
Wan 2.2 生成的视频 (无声)         CosyVoice 生成的台词 wav
            │                              │
            └──────────┬───────────────────┘
                       ▼
             【LatentSync 节点】
   (检测人脸 → 仅替换嘴部区域 → 输出新视频)
                       │
                       ▼
          带正确嘴型的视频 + 音轨
```

ComfyUI 有现成的 LatentSync 节点。**只在"特写有台词"的镜头做**，中远景跳过省时间。

### 分流策略
- 单角色独白/讲解 → HunyuanVideo-Avatar 一把梭
- 剧情片，已用 Wan 2.2 出动作视频 → 后期 LatentSync 套对口型
- **4080 16GB 专职跑 lipsync**，不抢 5090 资源

---

## 8. 字幕 / 时间轴对齐

### 关键认知
**已经有剧本文本了为什么还要 WhisperX？**
**答**：不是为了转文字，是为了**对时间轴**。字幕需要按毫秒精确出现/消失，而 txt 只有"说什么"，没有"什么时候说"。

### 三种方案
1. **TTS 直接输出时间戳（最优）**：IndexTTS-2 / CosyVoice 2 streaming → 跳过 WhisperX
2. **Forced Alignment（次优）**：WhisperX `--align_only` 把已知文本 + wav 对齐到字级时间戳，比纯 ASR 准
3. **估算（最糙）**：中文每分钟 240 字均分，**不推荐**

### 推荐流程
```
剧本.txt + CosyVoice/IndexTTS wav
        │
        ├─ TTS 自带时间戳？──是──▶ 直接出 SRT
        │
        否
        ▼
   WhisperX forced-align (txt + wav)
        │
        ▼
      SRT → ffmpeg 烧字幕
```

---

## 9. 音乐 / 音效

| 工具 | License | 用途 |
|---|---|---|
| **Stable Audio Open 1.5** | Stability Community ✅ | **首选**，BGM + SFX，训练数据全 CC0/CC-BY |
| YuE / ACE-Step | 各异 | 带人声的歌曲生成 |
| **MusicGen** | **CC-BY-NC 4.0 ❌ 禁商用** | **避坑** |
| AudioLDM 2 | — | 音乐+音效一体，质量被超过 |

**音效库**：Freesound.org (CC0)、BBC Sound Effects (个人/教育免费)

---

## 10. 素材库混合剪辑

### 现状
开源生态弱——MoneyPrinterTurbo / NarratoAI / ShortGPT 都不能用自有素材库做剧情片。

### 自建检索栈
1. 入库时 **SigLIP 2 (so400m, 多语言 109 种)** 或 **InternVideo2** 出向量（每 1–2 秒抽一帧 + 整段池化）
2. 同时 **WhisperX** 把素材里的对白也 embed 化
3. 入 **Qdrant / LanceDB** 向量库
4. 镜头 prompt → 同模型 embed → top-k 检索

### 调度逻辑
- 每镜头先查素材库 top-5 → LLM 二次评分 → 选最佳
- 命中阈值用素材剪辑（auto-editor 去静音 + moviepy 切片 + ffmpeg 拼接）
- 未命中 fallback 到 AI 生成

---

## 11. 双卡分工

```
RTX 5090 (32GB) — "重武器：视频生成"
  - Wan 2.2 I2V/T2V GGUF Q5/Q6（核心）
  - Phantom-Wan、FLF2V、VACE
  - HunyuanVideo-Avatar（数字人镜头时）
  - FLUX/Qwen-Image 关键帧（与视频串行调度）

RTX 4080 (16GB) — "副武器：辅助管线"
  - Qwen3-30B-A3B (4-bit, ~18GB) ← 全程在线
  - CosyVoice 2.5 (~6GB) ← 常驻
  - WhisperX (~6GB)、SigLIP2 (~3GB)、LatentSync/MuseTalk (~8GB) ← 按需
  - 第二个 ComfyUI 实例做 lipsync / 上采样

196GB DDR — "战略储备"
  - GGUF / FP8 模型 offload 落点（block-swap）
  - Qwen3 KV cache、Qdrant 内存模式
  - 中间帧、未压缩素材缓存
```

### ComfyUI 多卡现状
- **ComfyUI-MultiGPU**（pollockjj）：DeviceSelector 节点把 UNet/CLIP/VAE 分别指派
- **DisTorch 2.0**：UNet 静态部分卸到 DRAM 或另一张卡
- **不是真分布式推理**——同一模型不会被切到两卡同时算
- **实战**：两个 ComfyUI 实例 + 不同端口，主控按需调度

---

## 12. 端到端 Pipeline 流程图

```
[剧本.txt]
    │
    ▼
①【LLM Agent (Qwen3@4080)】解析 → 人物表 + 场景表 + 镜头表 + 音轨表 (JSON)
    │
    ├──▶ ②【角色资产】每个主角：10–30 张多角度图 → FLUX/Qwen LoRA + Wan 视频 LoRA（一次性 6–24h）
    │
    ▼
③【关键帧批渲 (FLUX/Qwen-Image @ 5090)】FLUX-dev + 角色 LoRA + PuLID + 镜头 prompt → keyframe.png
    │
    ├─ 多角色镜头 ─▶ Phantom-Wan 直接 subject-to-video（跳过单帧 I2V）
    │
    ▼
④【素材检索 (SigLIP2 + Qdrant @ 4080)】镜头 prompt vs 素材库 → 命中即剪辑分支，未命中走 AI 生成
    │
    ▼ (AI 生成分支)
⑤【I2V (Wan 2.2 @ 5090)】keyframe → 5s 720p 视频片段；跨镜过渡用 FLF2V
    │
    ▼
⑥【台词配音 (CosyVoice/IndexTTS-2 @ 4080)】镜头表台词 → wav（IndexTTS-2 直出时间戳）
    │
    ▼
⑦【对口型 (LatentSync @ 4080)】视频 + wav → 嘴型同步（仅"特写有台词"镜头）
    │  · 数字人镜头分支 ─▶ HunyuanVideo-Avatar 一步到位
    ▼
⑧【字幕】TTS 时间戳 / WhisperX forced-align → SRT
    │
    ▼
⑨【BGM/SFX】Stable Audio Open + 自有音效库
    │
    ▼
⑩【合成 (ffmpeg)】拼接镜头 + 字幕烧入 + 音频混缩 + 可选超分（720p → 1080p/4K）
    │
    ▼
[成片.mp4]
```

---

## 13. 落地路线（MVP → 进阶）

### 阶段 0 · 装机周（1 周）
- ComfyUI + ComfyUI-Manager + ComfyUI-MultiGPU + WanVideoWrapper + GGUF loader
- 跑通 Wan 2.2 I2V 单镜头官方 workflow（720p × 5s GGUF Q5），确认显存基线
- vllm 部署 Qwen3-30B-A3B 在 4080，CosyVoice 单独 conda 环境

### 阶段 1 · MVP（2–3 周）—— 单主角短片
- Python 脚本：3 行剧本 → Qwen3 → 5 镜头 JSON
- 主角采集 20 张图，训 FLUX/Qwen LoRA（kohya-ss / OneTrainer，5090 上 1–2h）
- ComfyUI API：FLUX 出 keyframe → Wan I2V 出 5s × 5 镜 → ffmpeg 拼接
- CosyVoice 配 1 个角色音 → 时间戳 → 烧字幕
- **目标产出**：30–45 秒成片，一致性可见但不完美

### 阶段 2 · 进阶（4–6 周）
- 训 Wan 2.2 视频 LoRA 强化主角一致性
- 引入 Phantom-Wan 处理双人对话
- 引入 LatentSync 做特写台词对口型
- 跨镜头改用 FLF2V 衔接
- Stable Audio Open 自动出 BGM

### 阶段 3 · 混合素材库（持续迭代）
- SigLIP2 入库自有素材 → Qdrant
- "先检索后生成"调度逻辑
- auto-editor 去静音、moviepy 转场

### 阶段 4 · 生产级（可选）
- SeedVR / Topaz Astra 把 720p 超分到 4K
- HunyuanVideo-Avatar 做开场/结尾的"主持人"镜头
- 多 ComfyUI 实例横向扩展，主控做任务队列（Celery / RQ）

---

## 14. License 一览（商用必读）

| 工具 | License | 商用 |
|---|---|---|
| Wan 2.2 / CogVideoX / LTX-Video | Apache 2.0 | ✅ |
| Qwen-Image / Qwen3 | Apache 2.0 | ✅ |
| **FLUX.1-dev / Krea-dev** | **FLUX Non-Commercial** | ❌ **需付费授权** |
| FLUX.1-schnell | Apache 2.0 | ✅ |
| HunyuanVideo / Hunyuan-Avatar | Tencent Community | ⚠️ 有限制 |
| SD 3.5 | Stability Community | ✅ <100万美元年收入免费 |
| CosyVoice / IndexTTS / F5-TTS / GPT-SoVITS | Apache/MIT | ✅ |
| LatentSync / MuseTalk | MIT/Apache | ✅ |
| **MusicGen** | **CC-BY-NC 4.0** | ❌ |
| Stable Audio Open | Stability Community | ✅ |
| Whisper / WhisperX | MIT/BSD | ✅ |

### 商用干净版替代
- T2I：FLUX → **Qwen-Image**
- BGM：MusicGen → **Stable Audio Open**
- 数字人：HunyuanVideo-Avatar → 谨慎评估条款

---

## 15. 关键取舍小结

1. **不要等"端到端开源项目"**——剧情片级别不存在，自己当架构师
2. **ComfyUI 当渲染服务，Python 当大脑**——比塞进巨型 workflow 靠谱百倍
3. **角色一致性 = LoRA + PuLID + Phantom 三段式**，不靠单一方案
4. **5090 跑视频，4080 跑文本/音频/对口型**，互不抢占
5. **720p 出片 → 离线超分 1080p+**，比硬上 1080p 生成稳得多
6. **GGUF Q5/Q6 > FP8 > FP16**，5090 上 Wan 2.2 14B 的现实选项
7. **TTS 能直出时间戳就用 IndexTTS-2**，省 WhisperX 一道
8. **商用 license 提前规划**，FLUX-dev / MusicGen 是两个最容易踩的坑
---

## 16. 方案可行性评估（Q&A）

### 1. 这套方案是否可行？

**技术上 100% 可行，但"可行"分等级**：

| 评估维度 | 结论 |
|---------|------|
| 硬件能跑通整个 pipeline | ✅ 100% 可以 |
| 出片不报错、不崩 | ✅ 95% |
| 出片"能看" | ✅ 70–80% |
| 出片"看不出是 AI" | ❌ 不到 30%（2026-Q2 全行业都做不到） |
| 出片质量追平 Sora 2 / Veo 3 / 可灵 2.0 | ❌ 差 6–12 个月代差 |

---

### 2. 视频效果会是什么样？

**诚实预期（按时长档划分）**：

#### 30–60 秒短片（甜蜜区）

- **单人独白/讲解**：可达 B+ 级，有"AI 质感"但能用，可发抖音/B 站
- **简单剧情**：1 个主角、3–5 个镜头、无复杂交互 → 可达 B 级
- 已有大量 up 主在做，效果接近这个档位

#### 1–3 分钟微短剧（挑战区）

- 角色一致性会**肉眼可见地飘**（同一个角色在不同镜头脸型微变、衣服花纹换、痣的位置变）
- 即便用 LoRA + PuLID + Phantom 三段式，也只能压制到"勉强连续"
- 这是当前中文圈"AI 短剧"主战场，**绝大部分发布作品有明显瑕疵**，靠风格化（赛博朋克、二次元）或类型化（恐怖、悬疑）掩盖
- 你这套栈能做到的：B- 到 B 级

#### 5 分钟+ 剧情片

- **目前没有任何开源/闭源方案能稳定产出**——观众坐不住
- 主要瓶颈：跨长时段一致性、表演细腻度、对白节奏感

#### 具体硬伤（无论多努力都会有）

- **手部细节**：Wan 2.2 比上代好很多，仍会偶尔出 6 指/扭曲
- **复杂动作**：跑跳、打斗、握持物体——容易物理穿模
- **特写对口型**：LatentSync 在嘴部 30cm 内的特写有违和感
- **眼神/微表情**：AI 视频的眼神普遍"空"，戏剧张力难做
- **多人物互动**：眼神交流、肢体接触、传递物品等几乎必崩
- **长发/裙摆/液体**：物理仿真不稳定

---

### 3. 为什么别人没这么做？

**前提纠正**：别人**做了**，而且做得很多。但他们的做法和你的设想有偏差。

#### 真实情况

- **中文 AI 短剧赛道 2025–2026 极火**，B 站/快手/抖音上有大量产出
- 头部团队用的是**闭源云 API**（可灵 2.0、即梦 3.0、Vidu Q1、Sora 2、Veo 3），不是本地开源栈
- 真正本地开源跑全栈的，多数是**爱好者/研究者**，作品多但工业化少

#### 为什么不主流走"全本地开源"路线？

**A. 质量代差是硬现实**

- Wan 2.2 14B Q5 GGUF vs 可灵 2.0：可灵在动作真实感、面部细节、运镜流畅度上**领先大约半代到一代**
- Veo 3 / Sora 2 还能直接生成同步音效，本地栈做不到
- 专业内容生产者按"出片质量/小时"算账，云 API 性价比更高

**B. 工程复杂度真的高**

- 你这条 pipeline 有 ~10 个模型类别要串
- 每个模块都有自己的失败模式、版本兼容、显存调优
- 胶水代码量比模型代码还多
- 一个人搭通全栈 = 全职 2–3 个月

**C. 经济账不划算**

- 内容创作者付 ¥300/月 用可灵会员 → 出片质量更好、速度更快
- 自建全本地栈 → 几百小时工程时间 + 电费 + 显卡折旧
- 只有"数据敏感（不上云）"或"高频批量生产"或"有 NSFW/违规需求（云端被审核）"或"有特定研究目的"的人才会自建

**D. 一致性问题没真正解决**

- 这是**全行业未解难题**，不是你方案的问题
- 中国头部 AI 短剧团队靠**重抽 + 人工修图 + 后期**硬扛，不是"一键生成"
- 学术界 HoloCine、StoryDiffusion 等论文有进展，但工程化都没跟上

**E. 受众心理门槛**

- 观众对"AI 痕迹"容忍度低，看到第一秒就出戏
- 成功的 AI 短剧多是**风格化、类型化**（恐怖/悬疑/赛博/二次元），靠风格遮丑
- 写实情感剧基本死路

---

## 17. 核心结论

> **不是技术做不到，是技术只能做到 70 分，而做到 70 分要花 100 小时工程时间。**
>
> **专业用户算这笔账后选了云 API，业余用户算完后选了不做。**
