import importlib.util
import os
import time
from maze_env import Maze, calc_game_score
from RL_brain import build_agent

# ---------------------可修改区------------------------
# 在这里改你的权重加载路径和一些参数
weights_in = "weights/1202_1945/best_model.json"
headless = True
delay = 0
trail = True
# ----------------------------------------------------


# ----------------！以下区域不可修改！------------------
episodes = 10000
hud = True


def load_reward_fn():
    reward_file = "reward.py"
    if not os.path.exists(reward_file):
        raise FileNotFoundError(
            "没找到reward.py啊？你确定reward.py确实存在并且且定义了reward(env, ctx)函数吗？")
    spec = importlib.util.spec_from_file_location("reward_module", reward_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "reward"):
        raise AttributeError("reward.py中没找到名为reward(env, ctx)的函数，速速补充。")
    print(f"你的奖励函数: {reward_file}加载成功，要开始评估咯~")
    return getattr(mod, "reward")


def run_eval():
    if not os.path.exists(weights_in):
        raise FileNotFoundError(f"没瞅着你的权重文件： {weights_in} ，敢耍我？")
    reward_fn = load_reward_fn()
    render = not headless
    env = Maze(render=render)
    env.set_reward_fn(reward_fn)
    agent = build_agent(env.n_actions)
    agent.load(weights_in)
    agent.set_eval(True)

    hud_id = None
    if render and hud:
        hud_id = env.canvas.create_text(
            8, 8, anchor='nw', fill='black',
            font=('Arial', 12, 'bold'),
            text=''
        )

    def center():
        x1, y1, x2, y2 = env.canvas.coords(env.rect)
        return (x1 + x2) / 2, (y1 + y2) / 2

    def draw_trail(p, q):
        if render and trail:
            env.canvas.create_line(p[0], p[1], q[0], q[1], tags=("trail",))

    scores = []
    successes = 0
    for ep in range(1, episodes + 1):
        s = env.reset()
        if render and trail:
            env.canvas.delete("trail")
        steps = 0
        collected = set()
        prev = center()

        while True:
            if render:
                env.render()
            a = agent.choose_action(s)
            s_, r, done = env.step(a)
            steps += 1
            newc = center()
            draw_trail(prev, newc)
            prev = newc

            info = env.last_info or {}
            if info.get('picked_id') is not None:
                collected.add(info['new_pos'])

            if render and delay > 0:
                time.sleep(delay)

            if done:
                chests = len(collected)
                reached = env.reached_goal
                timeout = env.timeout
                score = calc_game_score(steps, chests, reached, timeout)
                print(
                    f"[EVAL] EP {ep}/{episodes} | steps={steps} "
                    f"| chests={chests} | goal={'Y' if reached else 'N'} "
                    f"| timeout={'Y' if timeout else 'N'} | score={score:.1f}"
                )
                scores.append(score)
                if reached:
                    successes += 1
                break

            s = s_
            if render and hud_id is not None:
                dist = env.manhattan_to_goal()
                env.canvas.itemconfig(
                    hud_id,
                    text=f"[EVAL] EP {ep}/{episodes} | step {steps} "
                         f"| chests {len(collected)} | dist {dist}"
                )

    print("\n下面是你的评测结果：")
    avg = sum(scores) / len(scores) if scores else 0.0
    success_rate = successes / episodes if episodes > 0 else 0.0
    print("scores,", scores)
    print("--------------总评如下--------------")
    print("episodes:", episodes)
    print("avg_score:", avg)
    print("success_rate:", success_rate)


if __name__ == "__main__":
    run_eval()
