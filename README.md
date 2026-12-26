# DS1214 Metal

Native Metal inference for DeepSeek V4.1 Flash 1214 on Apple Silicon. [English quick start](docs/QUICKSTART.md) · [引擎实现与测试](docs/DEVELOPMENT.md)

面向 **M5 Ultra、256 GiB 统一内存** 的单请求推理引擎。Objective-C++ 调度 Metal 内核，运行时无需 MLX。当前只支持 [指定的 oQ4e 版本](https://huggingface.co/bspar/DeepSeek-V4.1-Flash-1214-Uncensored-oQ4e-ngram-mtp)，使用约 192 GiB 的运行配置。

本仓库只提供实现、配置、测试代码和文档。权重从上游单独获取。测速文本由你在本地选择，程序现场预填充，不附带题目、答案或 KV 缓存。

## 在自己的 Mac 上运行

先安装 Apple Command Line Tools（`xcode-select --install`）。全新部署需要下载约 **477 GiB**，建议本地 SSD 预留 500 GiB。请先退出其他占用大量内存的推理服务。

```sh
git clone --depth 1 https://github.com/chenyuan07gis/ds1214-metal.git
cd ds1214-metal
./ds1214 doctor
./ds1214
```

按提示填写本地 UTF-8 文件的绝对路径，或在项目目录双击 **Run Benchmark.command** 选择文件。默认限速 50 MB/s，可用 `./ds1214 deploy --rate 30` 调到 30 MB/s。权重下载支持续传。已有相同版本时可指定路径，首次运行会准备 Python 依赖。

```sh
export DS1214_MODEL="/absolute/path/to/checkpoint"
./ds1214 bench --prompt "$HOME/input.txt" --runs 3 --limit 2048
./ds1214 ask --prompt "$HOME/input.txt"
```

## 怎样看速度

- 测 100k 长上下文时，请确认程序报告的输入长度达到 100,000 token。模板计入上限 125,000 token。首次预填充可能需要较长时间。
- 每次启动只预填充一次。预热和各轮计时从相同内存状态开始。生成速度含思考 token，排除首 token、权重加载和预填充。请分开比较预填充与生成。
- **100 token/s 是生成目标。** 草稿命中率、上下文、内存压力和 SSD 读取都会改变吞吐。重复输出一致只说明这次运行可复现。混合 2/3 位专家重打包可能改变模型输出，需单独评估任务质量。

原始项目代码采用 [Apache-2.0](LICENSE)。第三方代码与模型许可见 [NOTICE](NOTICE)。
