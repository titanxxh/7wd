# 本地对手「DinoBoard 专家」

该对手使用 CPU 运行策略价值网络和信念网络。
启用万神殿和议会。无需训练。

[固定源码](https://github.com/Dino-Board/DinoBoard/tree/c7d6b46bb86fa65859ba6370a55e54bc768593ab)
的 `web_expert` 档默认每次搜索模拟 100 次。
本地开局时可选择 1 到 1000 的整数。
每次搜索默认最多采样 32 组隐藏信息，温度为 0。
其余参数见 `local/dino/serve.py:12`。

## 调整搜索预算和采样上限

1. 点击「New game」。
2. 选择「DinoBoard 专家」。
3. 在「搜索预算」输入次数或点击预设值。
4. 在「采样上限」输入组数或点击预设值。
5. 点击「Draw seat & start」。

「采样上限」对应 `world_cap`，可填 0 到 1000 的整数。
选择「不限」或填 0，每次模拟都重新采样。
填正数时，搜索轮流使用采样结果。
采样组数最多为模拟次数。
例如，预算为 100，上限为 32 时，每组使用 3 或 4 次。

预算由每次搜索的候选动作共享。
模型评估局面，搜索依据评估结果继续探索。
如果选位置和选神明各需一次搜索，预算就会用两次。
若每次预算为 200，两次搜索共模拟 400 次。
只有一个合法动作时无需搜索。

每局的预算保存在 `session.ai.simulations`。
采样上限保存在 `session.ai.worldCap`。
重试和续局沿用原值。旧存档缺少的字段分别采用 100 和 32。
决策响应的 `search_count` 是本步搜索次数。
`total_simulations` 是本步实际模拟总次数。

本地服务重放已有的洗牌记录和玩家动作。
搜索使用行动席视角，搜索种子独立于发牌种子。
保留当前时代已展示的牌背。
模拟时重新打乱后续时代的暗牌位置。
上游默认跳过支付选择。本地构建启用此选择。
条件与 `cpp/game/seven_wonders_duel.cc:3599` 一致。

## 在 DGX Spark 安装

主机和容器使用相同的 Linux ARM64 和 Python 3.12。
主机需有 Python 开发头文件、Clang 17 和 Ninja。
默认使用 `/opt/onnxruntime` 的 ONNX Runtime 1.18.1。
可用 `--ort` 指定另一个安装目录。

1. 准备输入目录。

   本机已有目录为 `/home/xxh/7wd/artifacts/dino-20261228`。
   新机器可下载[源码压缩包](https://codeload.github.com/Dino-Board/DinoBoard/tar.gz/c7d6b46bb86fa65859ba6370a55e54bc768593ab)和[两份在线模型](https://github.com/Dino-Board/DinoBoard/blob/c7d6b46bb86fa65859ba6370a55e54bc768593ab/models/manifest.json#L358-L379)。
   将发布包内的模型名改为清单中的文件名。

   ```text
   dino.tar.gz
   source/games/sevenwondersduel/model/sevenwondersduel_2p.onnx
   source/games/sevenwondersduel/model/sevenwondersduel_belief_2p.onnx
   ```

2. 从仓库根目录运行安装器。

   ```bash
   A=/home/xxh/7wd/artifacts/dino-20261228
   "$A/venv/bin/python" local/dino/install.py "$A"
   ```

   本机已备好虚拟环境。新环境可用下列命令创建。

   ```bash
   python3.12 -m venv "$A/venv"
   "$A/venv/bin/python" -m pip install pybind11==3.1.0 setuptools==84.2.1 numpy==2.5.5
   ```

   安装器校验源码和两份模型的 SHA-256。
   安装器从压缩包独立构建，不改输入目录。
   默认输出到 `artifacts/local-play/models/dinoboard`。
   若自定义 `LOCAL_PLAY_MODELS`，追加 `--output "$LOCAL_PLAY_MODELS/dinoboard"`。
   更新 `local_replay.inc` 后需重新运行安装器。

3. 按[本地对局说明](../docker/README.md)构建并启动服务。

   容器只读挂载 `/models/dinoboard`。
   在对手列表选择「DinoBoard 专家」。
   缺少模型或校验失败时，该对手不可用。

## 在主机验证双席对局

从仓库根目录运行完整对局测试。
若使用自定义模型目录，请调整 `DINO_MODEL_DIR`。

```bash
PATH="$A/venv/bin:$PATH" \
DUEL_DINO_RUNNER="$PWD/local/dino/serve.py" \
DINO_MODEL_DIR="$PWD/artifacts/local-play/models/dinoboard" \
node --test local/ai-complete-match.test.mjs
```

验证搜索视角和法令支付。

```bash
python3 -B local/dino/test_replay.py -v
DUEL_DINO_RUNNER="$PWD/local/dino/serve.py" \
DINO_MODEL_DIR="$PWD/artifacts/local-play/models/dinoboard" \
node --test --test-name-pattern=DinoBoard local/ai-worker-protocol.test.mjs
```

视角测试会改变对方的阴谋牌和后续时代的暗牌顺序。
这些变动应保持当前席位的搜索统计不变。
改变自己持有的阴谋牌后，测试局面的搜索统计应有变化。
