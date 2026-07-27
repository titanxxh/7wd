"""验证 canonical 回放应按唯一隐藏世界，还是按训练轨迹等价来判定。"""

import argparse


QUESTION = "canonical 回放应要求唯一隐藏世界，还是只要求训练所见轨迹等价？"
PREFIX = (
    {
        "world": "hidden-a",
        "trajectory": (("2a1aec119414d929", "legal:4", 6),),
        "terminal": None,
    },
    {
        "world": "hidden-b",
        "trajectory": (("2a1aec119414d929", "legal:4", 6),),
        "terminal": None,
    },
)
DIVERGENT = (
    PREFIX[0],
    {
        "world": "hidden-c",
        "trajectory": (("different-information", "legal:5", 7),),
        "terminal": None,
    },
)


def classify(worlds, require_exact_world=False):
    if not worlds:
        return "REJECT_NO_WORLD"
    if require_exact_world:
        return "PASS_EXACT" if len({world["world"] for world in worlds}) == 1 else "REJECT_NON_UNIQUE_WORLD"
    fingerprints = {(world["trajectory"], world["terminal"]) for world in worlds}
    if len(fingerprints) != 1:
        return "REJECT_AMBIGUOUS"
    return "PASS_PREFIX_ONLY" if worlds[0]["terminal"] is None else "PASS_TRAJECTORY"


def show(label, worlds, require_exact_world=False):
    print(f"\n{label}: {classify(worlds, require_exact_world)}")


def demo():
    assert classify(PREFIX, True) == "REJECT_NON_UNIQUE_WORLD"
    assert classify(PREFIX) == "PASS_PREFIX_ONLY"
    assert classify(DIVERGENT) == "REJECT_AMBIGUOUS"
    print(QUESTION)
    print("证据: 2 个兼容隐藏世界；information tensor、legal mask、action 6、下一信息状态相同。")
    print("覆盖集: 5 局覆盖 41/41 动作族、44 类通知、4 种真实终局；平局仍需合成 fixture。")
    show("要求唯一隐藏世界", PREFIX, True)
    show("按训练轨迹等价", PREFIX)
    show("注入训练可见分歧", DIVERGENT)
    print("\nPASS_PREFIX_ONLY 只证明首决策；发布前仍须逐决策和终局验证。")


def main():
    parser = argparse.ArgumentParser(description=QUESTION)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo:
        demo()
        return

    print(QUESTION)
    print("1 唯一隐藏世界  2 训练轨迹等价  3 注入歧义  q 退出")
    while (choice := input("> ").strip().lower()) != "q":
        if choice == "1":
            show("唯一隐藏世界", PREFIX, True)
        elif choice == "2":
            show("训练轨迹等价", PREFIX)
        elif choice == "3":
            show("歧义拒绝", DIVERGENT)
        else:
            print("请输入 1、2、3 或 q")


if __name__ == "__main__":
    main()
