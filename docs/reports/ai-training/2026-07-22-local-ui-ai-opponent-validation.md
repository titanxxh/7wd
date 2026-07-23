# 本地 UI 人机对战验收报告

## 结论

2026-07-22 的 fresh 验收全部通过。Uniform、50M PPO、Greedy v1 和 One-step v1 均通过真实 PHP runtime 加真实 C++ worker 的双方座位完整对局；8/8 局均在 240 个 canonical actions 内终局。双方每个顶层 player node 都实际比较 C++ 与 PHP 的完整 canonical legal set，非法动作、legal-set mismatch、replay mismatch、未处理错误和座位漂移均为零。

Clang 17 Release 构建、25 项 C++ 测试、211 项 Python AI 测试、512 局双座位差分、267 项 Node 测试、local smoke、Greedy 双座位 Chromium 对局、浏览器恢复门禁和独立性能门禁均通过。50M PPO 使用固定 policy ID 与 SHA，没有降级或跳过。

受测实现为分支 `feat/local-ui-ai-opponent` 的 commit `7734e0e4aa2e87485637bf9ca34189d944b8b1ec`，父 commit 为固定基线 `4828985d4b0826837525f3fdaffe47eaac29e20c`。该 commit 与 fresh 验收时的实现、生成物和测试内容一致；本报告随后单独提交，不改变受测实现。

## 环境

| 项目 | 值 |
| --- | --- |
| 系统 | Linux 5.15.120.bsk.3-amd64, x86_64 |
| CPU | Intel Xeon Platinum 8336C @ 2.30 GHz, 32 CPUs |
| 编译器 | Clang/Clang++ 17.0.6 |
| 构建 | CMake 3.25.1, Release |
| Node | 22.22.2 |
| PHP | 8.2.31 |
| Python | 3.11.2 |
| PyTorch | 2.9.0+cpu, CUDA false |
| OpenSpiel game | 4512 distinct actions, information-state tensor 18134, max game length 512 |
| fresh build | `/tmp/seven-wonders-duel-local-ui-acceptance.gRu2AJ` |
| evaluation runner SHA256 | `af99e4770c929e10816addf168423753e6b3c951e16842a20831ea40929610f3` |

## 固定合同

| 合同 | Version / ID | SHA / hash |
| --- | --- | --- |
| Game action registry | 1 | `9bc81570c4362c352d2e6a39c7174bdbfc3b0b2d5213cdcaec062fcc388751f3` |
| Chance scope registry | 1 | `ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0` |
| Generated schema manifest file | 1 | `120ca322443ab7c34bf81aadd98b3c889e9064141c3fde82ef3e1c120906d996` |
| AI dependency lock file | - | `86c3fbc2e52370b7a7825dc22270f2e2b02bf9408b8b91008e069441ad0b703b` |
| Uniform | `6146931107734637825` | `554e49464f524d01` |
| 50M PPO | `1113273750196487997` | `8b0103133257cd30774f1bd6cd6202018067aa2c892d83d56624a7a3d058f809` |
| Greedy v1 | `11771134370497660197` | `a35b785804e78525` |
| One-step v1 | `8575514777655236622` | `770259415840d80e` |

默认 PPO 文件为 `artifacts/ppo/4a-main/checkpoints/update-002017/policy.ts`，大小 23,483,010 bytes。本机重新计算的 SHA256 与固定合同一致；该路径由仓库 `/artifacts/` ignore 规则排除。

Fresh PPO preflight 报告 `lock_matches_environment: true`，并确认 `pyspiel.module_path` 为 `/tmp/seven-wonders-duel-local-ui-acceptance.gRu2AJ/open_spiel-build/python/pyspiel.so`。Stage 2/3 报告 SHA256 分别为 `0193e6faab15847e1fe2673a52c9b97f97aac7c38291ef349dfa3b8269d35222` 和 `4cfb0590b45d186dd3a148c5cc057f5b832d13d6e9e6be4dfba04d2f38500576`。

## Fresh 构建与规则门禁

| 门禁 | 本次结果 |
| --- | --- |
| Clang 17 Release configure/build | evaluation runner、完整工程与 `pyspiel` 均成功 |
| `pyspiel` import | 成功；4512 actions、max game length 512 |
| CTest | 25/25 通过，0 失败，2780.87 秒 |
| OpenSpiel 上游测试 | 283 项按项目配置主动 Disabled，不是依赖缺失 |
| 生成物 | `generate.py --check` 通过；生成器单测 6/6 通过 |
| Python AI 全套 | 211/211 通过，1884.230 秒；通过 `DUEL_AI_BUILD_DIR` 和 `PYTHONPATH` 使用本次 fresh `pyspiel` |
| PHP/C++ 差分 | seeds 10000–10255、双方策略座位，512/512 通过；978.24 秒 |
| Node 本地全套 | 267 tests、266 pass、0 fail、1 个独立性能用例按开关隔离，121.53 秒 |
| 独立性能用例 | 1/1 通过、0 skip，12.22 秒 |

Node 与 Python 全套保留 W01–W16、10 个 cross-wonder 合同、五类终局和完整扩展流。512 局差分共重放 58,989 个动作和 14,192 个 chance events，覆盖 483 个 civilian、26 个 military 和 3 个 scientific 终局；五类终局定向测试覆盖 scientific、military、political、civilian 与 draw。四种策略在 Age III building、private conspiracy、Pantheon private selection 和 Agora senate 四组成对反事实夹具上均返回相同动作，真实 runner 门禁耗时 32.648 秒。

## 四策略双方座位完整对局

固定根为 human seat 0 使用 seed 7、human seat 1 使用 seed 11。Canonical hash 对完整已提交 action history 的紧凑 JSON 计算 SHA256。

| AI | Human seat | AI seat | Actions | AI / human actions | Canonical SHA256 |
| --- | ---: | ---: | ---: | ---: | --- |
| Uniform | 0 | 1 | 105 | 61 / 44 | `c7c26b2bc66668b494410bfe59162126a3e4c35df8d8e2ea9f37e5e4d6a57025` |
| Uniform | 1 | 0 | 83 | 46 / 37 | `81f1ebae4dd3d960e9fc905474905f470d11b9aff5a3467b8252046de92a6c48` |
| 50M PPO | 0 | 1 | 77 | 41 / 36 | `ea280b2f2db9d4c835f9c4fe4ba0a872092aee489a92fbf5c2ac77ad18b9ab34` |
| 50M PPO | 1 | 0 | 71 | 36 / 35 | `56c14fde6287ec65d6ed10357dd6b94264b6ddd8916bed40d2c490cba54afbca` |
| Greedy v1 | 0 | 1 | 53 | 29 / 24 | `06cf56eb1974da5561cd87896ec1982686e55517f16e1379e7a85b820d5d0c37` |
| Greedy v1 | 1 | 0 | 51 | 29 / 22 | `f580786513ebd88084e73a458cceb7dd36d99f86fa6a6969dc29f0671ea1be8c` |
| One-step v1 | 0 | 1 | 53 | 31 / 22 | `0861e09358c407ffc1cfbfa8c79ab33272148fb043200b503dd8f704dc11dacd` |
| One-step v1 | 1 | 0 | 57 | 35 / 22 | `9046511668b827c3bc31e43c3a3133ed1b739713c626eb25dc44d0a82ed11cb8` |

8 局在双方座位共 550 个顶层 player nodes 枚举并比较 PHP/C++ 完整 legal set，两个座位在每局均有覆盖；合计非法动作 0、legal-set mismatch 0、replay mismatch 0、未处理错误 0、座位漂移 0，mismatch 明细均为空。原子 Decree 付款的第二个 canonical decision 不计作独立顶层节点，由 512 局逐状态差分和 Decree 原子付款专项测试覆盖。完整矩阵耗时 120.385 秒。PPO 双座位使用真实 50M 权重运行，未使用 skip 或 fallback。

## Browser 与恢复

| 门禁 | 结果 |
| --- | --- |
| Local smoke | 95 步到 `gameEnd`；Pantheon/Agora 与 10/10 扩展机制通过，11.79 秒 |
| Chromium, human seat 1 | seed 1，Greedy，33 步、71 canonical actions 到 `gameEnd`，31.915 秒，0 errors |
| Chromium, human seat 0 | seed 7，Greedy，34 步、71 canonical actions 到 `gameEnd`，31.090 秒，0 errors |
| 完整扩展 browser flow | seat 1 局覆盖 10/10 扩展机制、AI extra turn、连续选择、交棒和五类终局 UI |
| AI browser recovery | AI 首步、固定人类视角、刷新、人类/AI 回合恢复、确定性 retry、替换确认及失败回滚全部通过，11.23 秒 |

两局 Chromium 对局均保持开局抽到的人类座位，listener、动画、fit-to-screen 和背景资源检查均通过。失败恢复门禁证明策略合同错误、staged UI build 失败和 staged session store 失败不会覆盖旧 session 或已提交 revision。

## 性能与资源

性能门禁启动前确认没有构建、测试或训练等 CPU 重任务；当时 1 分钟 load average 为 2.65，进程列表只有常驻系统与开发服务。固定晚局夹具使用 seed 23、80 条 canonical history、26 个 chance events，history SHA256 为 `f54f8957268fe9a8938443303eb6f00626d3e1f6e28bd889ec9a665ca52c80be`。

| 常驻策略 | Samples | P50 ms | P95 ms | Max ms | Peak RSS KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 100 | 1.200 | 1.315 | 1.517 | 105560 |
| 50M PPO | 100 | 10.564 | 10.802 | 12.850 | 149244 |
| Greedy v1 | 100 | 9.256 | 10.110 | 13.319 | 133132 |
| One-step v1 | 100 | 24.962 | 30.056 | 39.290 | 153476 |

四种策略的完整 replay 加 decision P95 均低于 100 ms。

| PPO fresh process | 冷启动加首步 ms | Peak RSS KiB |
| ---: | ---: | ---: |
| 1 | 264.195 | 147040 |
| 2 | 255.585 | 147048 |
| 3 | 256.341 | 146640 |

三次 PPO 冷启动均低于 1 秒，所有 worker peak RSS 均低于 4 GiB。

## 复现命令

```bash
BUILD_DIR=/tmp/seven-wonders-duel-local-ui-acceptance.gRu2AJ
VENV=.venv

CC=clang-17 CXX=clang++-17 cmake -S . -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER=ON \
  -DPython3_EXECUTABLE="$VENV/bin/python"
cmake --build "$BUILD_DIR" --parallel 2
cmake --build "$BUILD_DIR" --target pyspiel --parallel 2
PYTHONPATH="$BUILD_DIR/open_spiel-build/python" \
  "$VENV/bin/python" -c 'import pyspiel; pyspiel.load_game("seven_wonders_duel")'
ctest --test-dir "$BUILD_DIR" --output-on-failure

python3 tools/ai/generate.py --check
"$VENV/bin/python" -m unittest tools/ai/tests/test_generation.py
PYTHONPATH="$BUILD_DIR/open_spiel-build/python" \
  "$VENV/bin/python" -m tools.ai.ppo.contract \
  --build-dir "$BUILD_DIR" \
  --output /tmp/seven-wonders-duel-local-ui-ai-preflight.json
DUEL_AI_BUILD_DIR="$BUILD_DIR" \
PYTHONPATH="$BUILD_DIR/open_spiel-build/python" \
  "$VENV/bin/python" -m unittest discover -s tools/ai/tests -p 'test_*.py'
PYTHONPATH="$BUILD_DIR/open_spiel-build/python" \
  "$VENV/bin/python" tools/ai/run_rule_diff.py \
  --seed-start 10000 --seed-end 10255 --seat both --jobs 16

npm run check:local
DUEL_AI_RUNNER="$BUILD_DIR/duel_evaluation_runner" npm run test:local
DUEL_AI_RUNNER="$BUILD_DIR/duel_evaluation_runner" npm run smoke:local
DUEL_AI_RUNNER="$BUILD_DIR/duel_evaluation_runner" npm run smoke:browser
DUEL_AI_RUNNER="$BUILD_DIR/duel_evaluation_runner" npm run smoke:browser:ai
RUN_AI_PERFORMANCE=1 \
DUEL_AI_RUNNER="$BUILD_DIR/duel_evaluation_runner" \
  node --test local/ai-performance.test.mjs
```

## Git 卫生

受测实现 commit 为 `7734e0e4aa2e87485637bf9ca34189d944b8b1ec`，父 commit 为 `4828985d4b0826837525f3fdaffe47eaac29e20c`。`git diff --check`、untracked 文本尾随空白检查和 `npm run check:local` 均通过。`git ls-files` 未发现 `artifacts/`、`build/`、`cache/` 或 `policy.ts`；默认 PPO 文件由 `.gitignore` 的 `/artifacts/` 规则排除。Fresh CMake 目录位于 `/tmp`，不在工作树内。实现 commit 未包含构建产物、缓存、权重或失败输出。
